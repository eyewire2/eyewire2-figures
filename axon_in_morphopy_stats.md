# Axon included in the MorphoPy statistics

Status 2026-11-27: fixed in eyewire2-datajoint `4e49c09` (branch `morph-schema-v2`, not pushed).
The affected tables still need to be repopulated.

## Problem

`MorphoPyStatTemplate` and `MorphoPyStatXYZTemplate` (`eyewire2_datajoint/datajoint/tables/morphopy_stats.py`)
loaded the full skeleton (`load_skel` defaults to `drop_axon=False`) and built the MorphoPy tree with
`kind='all'`. For every cell with a detected axon, all statistics in these tables therefore include the axon.

The bug has been there since at least 2026-07 and is present at the submission-2 commit `b788014`. It affects
the submission-2 export `df_all_neurons_2026-09-16-15h.parquet`.

Example from that export (M1 cell 720575940548266425):

| column | value (µm) | source |
|---|---|---|
| `total_length` | 1814 | MorphoPyStat, with the axon |
| `axon_total_length` | 545 | MorphoPyStatAxon |
| `polar_dens_total` | 1247 | DensityPolarMarginals, without the axon |
| dendrite cable length from the skeleton | 1257 | `utils/m1_features.py` |

## Affected

Tables: `MorphoPyStat`, `MorphoPyStatPruned` (`pruned_*` columns) and `MorphoPyStatXYZ`.

NOTE JO: [2026-11-27 13:20:04] Delete committed for all affected tables.

Affected columns in the export: `tips`, `branch_points`, `stems`, `width`/`height`/`depth`, `total_length`,
`total_surface`, `total_volume`, `max_branch_order`, `tree_asymmetry`, the segment path lengths,
`tortuosity_*`, `radius_*`, `branch_angle_*`, `path_angle_*`, `xy_`/`z_` angles and excess paths,
`max_path_dist_to_soma` and `mean_soma_exit_angle`, plus their `log_*` and `*emb*` derivatives.

Used downstream:

- **RGC/AC cell-type classifier** (`3_celltype_classifier/rgc_ac_classifier_config.yaml`): `tips`, `pruned_tips`,
  `branch_points`, segment path lengths, `tortuosity_median`, `radius_*`, `branch_angle_*`, `path_angle_*`,
  `xy_`/`z_path_angle_median`.
- **Class t-SNE** (`tsne_d0/1`, `plot_cellclass_embedding.ipynb`): 23 of the 56 `ALLemb_norm-*` features (tips,
  branch points, segment path lengths, tortuosity, radius, branch and path angles). The feature panel
  `class-tnse-features.svg` also shows `log_tips` and `log_radius_median`.
- Any other figure or analysis that uses these columns directly.

## Not affected

- **Total length used in the analyses.** The classifiers use `total_length_1` and the embedding uses
  `log_polar_dens_total`. Both come from `DensityPolarMarginals`, which drops the axon. `total_length` from
  MorphoPyStat is in the parquet but is not used.
- Convex and tight hulls, the density profiles (z, xy, xyz, polar) and the z percentiles.
- Waviness, dendrite asymmetry, Sholl, `MorphoPyDists`, the edge hits (dendrite tips only) and contact area.
- `MorphoPyStatCalibratedRadii` (exported as `cal_radius_*`, which drops the axon).
- `MorphoPyStatAxon`, which uses only the axon, as intended.

## Size of the effect

Cells in the class t-SNE of the 2026-09-16 export:

| class | cells | with axon | median axon share of `total_length` (cells with an axon) |
|---|---|---|---|
| RGC | 3,691 | 3,515 | 12% |
| AC | 17,442 | 32 | ~0% |
| BC | 3,000 | 0 | – |

The problem therefore affects RGCs almost exclusively. Hull size and the density profiles, which carry most of
the RGC typing, are unaffected. The effect on the RGC classifier and on the t-SNE is probably small but has not
been measured.

## Manuscript (submission 2)

The Methods paragraph "Features" lists tips, branch points, tortuosity, branch and path angles, neurite radii and
segment path lengths without saying anything about the axon. It only states that the axon was excluded for the
density profiles. So the text is not wrong for submission 2, only incomplete. After the fix and a new export, no
text change is needed. If the old export is kept, add "including the axon for RGCs" to those features.

## To do

1. Push `4e49c09`. Delete and repopulate `MorphoPyStat`, `MorphoPyStatPruned` and `MorphoPyStatXYZ` (morph_schema_v2) on the server.
2. New export. Retrain the classifiers and recompute the embedding.
3. Rerun the figures that use the affected columns (at least `plot_cellclass_embedding.ipynb`) and check that the RGC labels and t-SNE are stable.
