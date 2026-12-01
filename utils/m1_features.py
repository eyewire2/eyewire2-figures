"""Per-cell features of the M1 figure (``plot_M1_mosaics.ipynb``), taken from the figure dataframe where possible.

``m1_feature_table`` builds one row per M1 cell of the label sheet (see ``m1_features_alignment.md``):

- cells in the dataframe: all features from the dataframe (``PARQUET_FEATURES``). The dendrite length is
  ``total_length - axon_total_length`` (MorphoPyStat includes the axon in this export, see
  ``axon_in_morphopy_stats.md``); it agrees with the skeleton's dendrite cable to ~1%.
- cells not in the dataframe (export 2026-09-16): soma position, hull, centroid and dendrite length from the skeleton
  (``skeleton_features``, same definitions; soma (root node), hull and centroid agree with the dataframe to ~1 um). The soma radius
  is left missing: the skeleton's soma sphere is 0.5-1.8 um smaller than the dataframe's ``soma_rad_um``.
- waviness for all cells from the skeleton (not in this export).
- z-profile: ``polar_dens_z`` of the dataframe; for the missing cells the dendrite cable per z bin of the skeleton
  (``skeleton_z_profile``, same bins; r = 0.99 with ``polar_dens_z`` for the cells in the dataframe).

Minimal copies of the eyewire2-datajoint feature definitions:

- convex hull of the dendrites: ``datajoint/tables/convex_hull.py`` + ``utils/skel.py``
  (``compute_convex_hull_features``)
- waviness ``excess_mean``: ``datajoint/tables/dendrite_waviness.py`` (only the parts needed for
  ``excess_mean``, same default parameters)
"""
import os
from collections import deque

import numpy as np
import pandas as pd
import skeliner as sk
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import ConvexHull

from mosaics import polygon_centroid

DENDRITE_NTYPES = (3,)
# Dataframe columns used by m1_feature_table (load them with data_io.load_df_all_neurons).
PARQUET_FEATURES = ['Index', 'celltype_final', 'soma_x_um', 'soma_y_um', 'soma_rad_um', 'hull_area', 'hull_diameter', 'hull_points',
                    'hull_center_x', 'hull_center_y', 'total_length', 'axon_total_length', 'polar_dens_z']
# z bins of polar_dens_z (eyewire2-datajoint morph_schema config): 80 bins of 0.5 um from -15.25 um.
Z_EDGES = np.arange(-15.25, 25.001, 0.5)


# ---------------------------------------------------------------- convex hull (convex_hull.py)
def convex_hull_features(points):
    hull = ConvexHull(points)
    area = hull.volume  # in 2D, 'volume' is the area
    return dict(hull_points=points[hull.vertices, :2], hull_area=area,
                hull_diameter=np.sqrt(4 * area / np.pi))


# ---------------------------------------------------------------- waviness (dendrite_waviness.py)
def _long_paths(nodes, edges, ntype, root=0, dendrite_ntypes=DENDRITE_NTYPES):
    """Long paths through the tree (continue into the child with most downstream cable)."""
    n = len(nodes)
    adj = [[] for _ in range(n)]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)

    parent = np.full(n, -1)
    order = []
    seen = np.zeros(n, bool)
    seen[root] = True
    q = deque([root])
    while q:
        u = q.popleft()
        order.append(u)
        for v in adj[u]:
            if not seen[v]:
                seen[v] = True
                parent[v] = u
                q.append(v)

    cable = np.zeros(n)
    for v in reversed(order):
        p = parent[v]
        if p >= 0:
            cable[p] += cable[v] + np.linalg.norm(nodes[v] - nodes[p])
    children = [[] for _ in range(n)]
    for v in order[1:]:
        children[parent[v]].append(v)
    heavy = np.full(n, -1)
    for u in range(n):
        if children[u]:
            heavy[u] = max(children[u], key=lambda c: cable[c])

    is_dendrite = np.isin(ntype, dendrite_ntypes)
    paths = []
    starts = list(children[root])
    while starts:
        s = starts.pop()
        p = [] if parent[s] == root else [parent[s]]
        v = s
        while v >= 0:
            p.append(v)
            starts.extend(c for c in children[v] if c != heavy[v])
            v = heavy[v]
        p = np.array(p)
        idx = np.flatnonzero(np.diff(np.r_[0, is_dendrite[p].astype(int), 0]))
        for a, b in zip(idx[::2], idx[1::2]):
            if b - a >= 3:
                paths.append(p[a:b])
    return paths


def _arclen(P):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]


def _resample(P, step):
    s = _arclen(P)
    if s[-1] < 2 * step:
        return None
    t = np.arange(0, s[-1] + 1e-9, step)
    return np.column_stack([np.interp(t, s, P[:, k]) for k in range(P.shape[1])])


def _smooth_curve_reparam(P, sigma, step, n_iter=2):
    t = _arclen(P)
    if t[-1] < 4 * step:
        return None
    for _ in range(n_iter):
        u = np.arange(0, t[-1] + 1e-9, step)
        R = np.column_stack([np.interp(u, t, P[:, k]) for k in range(P.shape[1])])
        S = gaussian_filter1d(R, sigma / step, axis=0, mode='nearest')
        t = np.interp(t, u, _arclen(S))
    return _resample(S, step)


def _window_excess(C, window, step, trim):
    a = int(round(trim / step))
    C = C[a:len(C) - a]
    n = int(round(window / step))
    if len(C) <= n:
        return np.array([])
    j = np.arange(0, len(C) - n, max(1, n // 2))
    chord = np.linalg.norm(C[j + n] - C[j], axis=1)
    return window / np.maximum(chord, 1e-6) - 1


def waviness_excess_mean(nodes, edges, ntype, step_um=0.25, smooth_sigma_um=1.0, trim_um=2.0,
                         min_path_len_um=12.0, excess_window_um=10.0):
    """Mean extra path length (arc / chord - 1) of the smoothed dendrite paths in 10 um windows."""
    excess = []
    for path in _long_paths(nodes, edges, ntype):
        P = nodes[path]
        if _arclen(P)[-1] < min_path_len_um:
            continue
        C = _smooth_curve_reparam(P, smooth_sigma_um, step_um)
        if C is not None:
            excess.append(_window_excess(C, excess_window_um, step_um, trim_um))
    excess = np.concatenate(excess) if excess else np.array([])
    return float(np.mean(excess)) if len(excess) else np.nan


# ---------------------------------------------------------------- per cell
def dendrite_length(nodes, edges, ntype):
    """Cable length (um) of edges between two dendrite nodes."""
    is_d = np.isin(ntype, DENDRITE_NTYPES)
    e = edges[is_d[edges[:, 0]] & is_d[edges[:, 1]]]
    return float(np.linalg.norm(nodes[e[:, 0]] - nodes[e[:, 1]], axis=1).sum())


def load_skeleton(skel_dir, cell_id):
    return sk.io.load_skeleton_swc(os.path.join(skel_dir, f'{cell_id}.swc'))


def skeleton_features(skel):
    """Soma position (root node), dendritic hull, its centroid and the dendrite length (no axon) of one skeleton, in um.

    For cells that are not in the dataframe; same definitions as the dataframe columns.
    """
    nodes, edges, ntype = skel.nodes, np.asarray(skel.edges), skel.ntype
    hull = convex_hull_features(nodes[np.isin(ntype, DENDRITE_NTYPES), :2])
    return dict(
        soma_x_um=float(nodes[0, 0]), soma_y_um=float(nodes[0, 1]),
        **dict(zip(('hull_center_x', 'hull_center_y'), polygon_centroid(hull['hull_points']))),
        **hull,
        dendrite_length=dendrite_length(nodes, edges, ntype),
    )


def skeleton_z_profile(skel, z_edges=Z_EDGES):
    """Dendrite cable (um) per z bin, edges binned by their midpoint (as ``polar_dens_z``)."""
    nodes, edges, ntype = skel.nodes, np.asarray(skel.edges), skel.ntype
    is_d = np.isin(ntype, DENDRITE_NTYPES)
    e = edges[is_d[edges[:, 0]] & is_d[edges[:, 1]]]
    length = np.linalg.norm(nodes[e[:, 0]] - nodes[e[:, 1]], axis=1)
    z_mid = (nodes[e[:, 0], 2] + nodes[e[:, 1], 2]) / 2
    return np.histogram(z_mid, z_edges, weights=length)[0]


def skeleton_waviness(skel):
    return waviness_excess_mean(skel.nodes, np.asarray(skel.edges), skel.ntype)


def _match_sheet_to_parquet(sheet, df):
    """Dataframe index of each sheet row: by Index, else by segment ID (as rgc_labels does); NaN if not in it."""
    by_index = pd.Series(df.index, index=df['Index']).dropna()
    by_index = by_index[~by_index.index.duplicated(keep=False)]
    matched = []
    for _, row in sheet.iterrows():
        seg_ids = {int(row[c]) for c in ('Latest SegID', 'Proofread SegID') if pd.notna(row[c])}
        if row['Index'] in by_index.index:
            matched.append(by_index[row['Index']])
        else:
            hits = [s for s in seg_ids if s in df.index]
            matched.append(hits[0] if len(hits) == 1 else np.nan)
    return matched


def m1_feature_table(df, sheet, skel_dir, celltype='M1'):
    """One row per cell of ``celltype`` in the label sheet, indexed by its skeleton ID (Latest SegID).

    Args:
        df: ``data_io.load_df_all_neurons`` with at least ``PARQUET_FEATURES``.
        sheet: the label sheets (``rgc_labels.load_label_sheets``).
        skel_dir: folder with ``<Latest SegID>.swc`` of every cell (for the waviness and the missing cells).

    Columns: ``Index``, ``parquet_id`` (dataframe index, <NA> if not in the dataframe), ``source`` ('parquet' / 'skeleton'),
    ``soma_x_um``, ``soma_y_um``, ``soma_rad_um``, the hull (``hull_points``, ``hull_area``, ``hull_diameter``, ``hull_center_x/y``),
    ``dendrite_length`` (um, without the axon), ``dendrite_density`` (um per 1000 um^2 of hull), ``waviness`` and
    ``z_profile`` (dendrite density per bin of ``Z_EDGES``).
    """
    sheet = sheet[sheet['Cell Type'] == celltype]
    parquet_ids = _match_sheet_to_parquet(sheet, df)
    labelled = set(df.index[df.celltype_final == celltype])
    assert {p for p in parquet_ids if pd.notna(p)} == labelled, 'sheet and dataframe disagree on the cells'

    rows = []
    for (_, row), pid in zip(sheet.iterrows(), parquet_ids):
        cell_id = int(row['Latest SegID'])
        skel = load_skeleton(skel_dir, cell_id)
        if pd.notna(pid):
            p = df.loc[pid]
            feats = dict(
                source='parquet', soma_x_um=p.soma_x_um, soma_y_um=p.soma_y_um, soma_rad_um=p.soma_rad_um, hull_points=np.stack(p.hull_points),
                **{c: p[c] for c in ('hull_area', 'hull_diameter', 'hull_center_x', 'hull_center_y')},
                dendrite_length=p.total_length - (0 if pd.isna(p.axon_total_length) else p.axon_total_length),
                z_profile=np.asarray(p.polar_dens_z, dtype=float),
            )
        else:
            feats = dict(source='skeleton', soma_rad_um=np.nan, **skeleton_features(skel),
                         z_profile=skeleton_z_profile(skel))
        rows.append(dict(id=cell_id, Index=row['Index'], **feats, waviness=skeleton_waviness(skel)))
    m1 = pd.DataFrame(rows).set_index('id')
    # Segment IDs do not fit a float: build the nullable column directly.
    m1.insert(1, 'parquet_id', pd.array([int(p) if pd.notna(p) else None for p in parquet_ids], dtype='Int64'))
    m1['dendrite_density'] = m1.dendrite_length / m1.hull_area * 1000
    return m1
