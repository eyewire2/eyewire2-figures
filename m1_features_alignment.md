# M1 features: current state and alignment with the main dataframe

Notebook: `notebooks/plot_M1_mosaics.ipynb` (figure `figures/RGC/v2026-09-16-15h/M1_mosaic_spectrum.*`,
Supplement 2 to the cell-classes figure).

## Status 2026-11-30 (notebook changed)

- **Cells and labels (step 6 done):** the notebook selects `Cell Type == 'M1'` from the RGC types sheet, no
  hard-coded ID list. The sheet had 3 M1 cells that are not in the curated list (C389, G162, H3859); they are now
  overrides (class RGC, no type) in `sheet_resource_paper.py` (eyewire2-morphological-clustering), and the sheet
  `... RGC types resource paper 2026-11-25.csv` was regenerated in place: 29 M1 cells = the curated list.
- Matched by main-sheet `Index`, 24 of the 29 cells are in the parquet (2 under an older segment ID). Missing: D181,
  E947, H53, H1699, H2665.
- `utils/m1_features.m1_feature_table`: for the 24 cells all features come from the parquet; dendrite length =
  `total_length - axon_total_length` (agrees with the skeleton's dendrite cable to ~1%; `polar_dens_total` is up to
  8% lower). For the 5 missing cells hull, centroid and dendrite length come from the skeleton, soma radius is
  missing (the skeleton soma sphere is 0.5-1.8 um smaller than `soma_rad_um`, a varying offset, not the mean).
  Waviness is still computed from the skeletons for all cells.
- Clipping is unchanged (`border` tier IDs + 20 um hull margin).
- Results: mosaic statistics and examples unchanged; soma radius vs field size rho 0.73 (n = 12 unclipped, was 0.71
  with n = 14 from skeleton somata).
- Remaining: steps 1, 2 (new export with the 5 cells and `wavy_excess_mean`), then the skeleton fallback and the
  waviness copy can go. The Methods sentence "Features of the M1 RGCs were computed from the skeletons" no longer
  matches.

## State before 2026-11-30

The figure uses a manually curated list of 30 M1 cells (`M1_IDS`, 2026-11-13). Their skeletons are stored in
`<data root>/swc-m1/`. All per-cell features are computed in the notebook from these skeletons, with minimal
copies of the eyewire2-datajoint definitions (`utils/m1_features.py`).

The main reason for this separate path is that only 23 of the 30 cells are in
`df_all_neurons_2026-09-16-15h.parquet`. Missing:

```
720575940548339331  720575940551271136  720575940555453298  720575940559177956
720575940562345102  720575940570468690  720575940582220414
```

In the parquet, the 23 cells present are labelled M1 (10), OFF sustained EW1no (2) or unlabelled (11). The
curated list is therefore also the source of the M1 labels.

| feature (notebook) | notebook source | parquet column | agrees? |
|---|---|---|---|
| field size | convex hull of dendrite nodes, circle-equivalent diameter | `hull_diameter` (`hull_area`, `hull_points`) | yes (e.g. 150.35 vs 150.33 µm) |
| hull centroid (mosaic) | centroid of the hull polygon | `hull_center_x/y` | yes (~1 µm) |
| dendrite length | sum of dendrite–dendrite edges | `polar_dens_total` (DensityPolarMarginals, axon dropped) | ~1–4% lower (only cable inside the polar bounding box) |
| dendrite density | dendrite length / hull area | – (`polar_dens_total / hull_area`) | derived |
| soma radius | arithmetic mean of the soma semi-axes of the `swc-m1` skeleton | `soma_rad_um` (SkelFinal.Soma, geometric mean of the semi-axes) | no: parquet ~1 µm larger (e.g. 5.45 vs 4.60 µm) |
| waviness | `excess_mean`, copy of `dendrite_waviness.py` | – (not in this export) | – |
| clipped | hull within 20 µm of the volume's xy edge, or `border` tier of RGC round 14 | `n_hits_edge` (dendrite tips at the volume boundary) | different criterion |

Notes:
- Do **not** use `total_length` for the dendrite length: it comes from MorphoPyStat and includes the axon (see
  `axon_in_morphopy_stats.md`).
- The ~1 µm soma-radius offset is probably due to the different mean (arithmetic vs. geometric) and possibly to a
  different skeleton version in `swc-m1/`. This has not been checked.

## Alignment with minimal new computation

Goal: take every M1 feature from the main dataframe. The notebook should only select the cells and plot.

1. **Get the 7 missing cells into the next export.** Check why they are missing (not in the main spreadsheet at
   export time, not proofread, or no final skeleton). Add them to the spreadsheet or the cell list if needed.
   After that, no new computation is needed for the hull, centroid, soma or density features.
2. **Waviness:** already in the pipeline. `DendriteWaviness` exists in morph_schema_v2 (added 2026-10-26), and the
   export config has `dendrite_waviness: true`, so the next export contains `wavy_excess_mean`. The notebook
   copy in `utils/m1_features.py` uses the same definition and default parameters and can then be dropped.
3. **Dendrite length and density:** use `polar_dens_total` and `polar_dens_total / hull_area`. This needs no new
   table. Alternatively, after the axon fix (eyewire2-datajoint `4e49c09`) and repopulating, MorphoPyStat
   `total_length` is the full dendritic length.
4. **Soma radius:** use `soma_rad_um` from the parquet, as for all other figures. This shifts the soma-radius axis
   by ~1 µm, while the correlation with field size should hardly change.
5. **Clipping:** use the RGC clipping criterion of the type finalization (the `border` tier is already reused)
   or `n_hits_edge`. Then drop the extra 20 µm hull margin, or keep it as a figure-only rule and say so in the
   Methods.
6. **Labels:** add the curated M1 list to the RGC types sheet. `rgc_labels.py` already applies that sheet over
   the parquet, so the notebook can select cells with `celltype_final == 'M1'` instead of a hard-coded ID list.

Until then (submission state): keep the skeleton-based features for all 30 cells. The Methods text added on
2026-11-27 ("Features of the M1 RGCs were computed from the skeletons") matches this.

After steps 1–6, the notebook needs the parquet only, `utils/m1_features.py` and `swc-m1/` can be removed (except
for plotting the example skeletons), and the "M1 RGC morphology" Methods paragraph can be shortened to refer to
the general feature definitions.
