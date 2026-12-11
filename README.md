# Eyewire II - Figures

Code to reproduce the figures from the Eyewire II resource paper.
For more information about the Eyewire II dataset, see [eyewire.ai](https://eyewire.ai/).

**Preprint:** https://www.biorxiv.org/content/10.64898/2026.05.28.727403v1

**Citation:**
```
Stroeh, S., Ebert, S., Fadjukov, J., Lause, J., Oesterle, J., Franke, K., ... & Eyewire II Consortium. (2026).
Eyewire II-A connectomic resource for resolving cell types and circuits of the mouse retina. bioRxiv, 2026-05.
```

**License:** [MIT](LICENSE)

## Setup

Clone this repository, then follow the steps below.
The code has been tested on Ubuntu 24.04.3 LTS and Windows 11 Pro.

### Python

Requires Python (e.g. 3.13). If you have [uv](https://docs.astral.sh/uv/getting-started/installation/) installed, run:

```bash
uv sync
```

Alternatively, set up the environment from [requirements.txt](requirements.txt).

With uv, the install time is only a few seconds.

### Data

This repo does not keep its own copy of the data — it reads from a single shared `eyewire2-data` folder that is also used by [eyewire2-functional-analysis](https://github.com/eyewire2/eyewire2-functional-analysis), so both repos stay in sync with one download.

1. Download the data from [huggingface.co/datasets/eulerlab/eyewire2-data](https://huggingface.co/datasets/eulerlab/eyewire2-data/tree/main).
2. Place it in a folder named `eyewire2-data`. By default, [data_config.yaml](data_config.yaml) expects it at `../huggingface/eyewire2-data` relative to this repo's root — i.e. inside a `huggingface/` folder that sits next to this repo (and next to `eyewire2-functional-analysis`), laid out like:

    ```text
    <parent>/
    ├── eyewire2-figures/            <- this repo
    ├── eyewire2-functional-analysis/
    └── huggingface/
        └── eyewire2-data/
            ├── data-2p/
            ├── images/
            ├── spreadsheets/
            ├── swc/
            └── ...
    ```

3. Unpack `track_proofreading.zip` to `eyewire2-data/track_proofreading/`.
4. Unpack `swc-examples.zip` and copy all `.swc` files to `eyewire2-data/swc/`. This archive contains all skeletons shown in the figures.
5. *(Optional)* Unpack `swc.zip` to get the skeletons for all cells used in the paper. This is not required to reproduce the figures.

If your `eyewire2-data` folder lives somewhere else, update the paths in [data_config.yaml](data_config.yaml) (at the repo root) to match — every notebook loads its data paths from there via `data_io.get_data_config()`.

## Notebooks

The notebooks in [notebooks/](notebooks/) reproduce the figure panels from the paper. Start Jupyter with:

```bash
uv run --with jupyter jupyter lab
```

| Notebook | Figure |
|---|---|
| [plot_examples.ipynb](notebooks/plot_examples.ipynb) | Figure 1: Example cell morphologies |
| [plot_pipeline_example.ipynb](notebooks/plot_pipeline_example.ipynb) | Figure 1A: Pipeline example cell (skeleton, flat skeleton, features) |
| [plot_proofreading-stats.ipynb](notebooks/plot_proofreading-stats.ipynb) | Figure 2: Proofreading statistics |
| [plot_cell_counts.ipynb](notebooks/plot_cell_counts.ipynb) | Figure 2: Cell type counts and statistics |
| [plot_cellclass_embedding.ipynb](notebooks/plot_cellclass_embedding.ipynb) | Figure 3: Examples and embedding of all neurons |
| [plot_M1_mosaics.ipynb](notebooks/plot_M1_mosaics.ipynb) | Supplement to Figure 3: M1 RGC mosaic and size spectrum (`M1_mosaic_spectrum.svg`) |
| [plot_BCs.ipynb](notebooks/plot_BCs.ipynb) | Figure 4: Bipolar cell types: examples, embeddings and mosaics |
| [plot_RGCs.ipynb](notebooks/plot_RGCs.ipynb) | Figure 5: Retinal ganglion cell types: examples and mosaics |
| [plot_RGC_mosaics.ipynb](notebooks/plot_RGC_mosaics.ipynb) | Supplement: examples and mosaics of all 31 RGC types, in the style of the BC figure (`rgc-mosaics-all.svg`) |
| [plot_RGC_mapping.ipynb](notebooks/plot_RGC_mapping.ipynb) | Figure 6 panel A-G: Mapping from EM to 2p of example RGC, plus its mouse-cam receptive field (`example-RGC-rf.svg`, new panel). Field panels (`field-projections.svg`) load `data-2p/em_2p_field_overlays/` (incl. `GCL*_retina.npz`) and the example cell's mesh from `meshes/` |
| [plot_em_2p_mapping.ipynb](notebooks/plot_em_2p_mapping.ipynb) | 2p <-> EM mapping of all five GCL fields: 2p, EM at the focal plane with the matched cells and ROI match classes, overlay and zoom (`em-2p-mapping-fields.svg`, in `figures/calcium_data/`); loads precomputed images from `data-2p/em_2p_field_overlays/` |
| [plot_RGC_rfs.ipynb](notebooks/plot_RGC_rfs.ipynb) | Figure 6 panel next to G: mouse-cam RF (green / UV sRF with colorbar, tRF) of the example cell ROI 52 (`fig6G_roi52_rf.svg`); Figure 6 panels K, L: RFs of three sON alpha RGCs on their skeletons, and RF center size and position vs. the dendritic hull (`fig6KL_3cells.svg`). Output in `figures/calcium_data/` |
| [plot_RGC_examples.ipynb](notebooks/plot_RGC_examples.ipynb) | Figure 6 panel H, I: Retinal ganglion cell example type responses |
| [plot_response_overview.ipynb](notebooks/plot_response_overview.ipynb) | Figure 6 panel J: Overview of all functional responses |
| [plot_RGC_light_adaptation.ipynb](notebooks/plot_RGC_light_adaptation.ipynb) | Supplement: light adaptation of example RGC types and ON SACs (`figures/calcium_data/RGC_light_adaptation/`) |
| [plot_SACs.ipynb](notebooks/plot_SACs.ipynb) | Figure 7 A, B: Starburst amacrine cells: examples and mosaics |
| [plot_stim_history.ipynb](notebooks/plot_stim_history.ipynb) | Figure 7 C-F: Light exposure analysis for all calcium imaged fields |
| [plot_fig8_rbccircuit_panelE.ipynb](notebooks/plot_fig8_rbccircuit_panelE.ipynb) | Figure 8 panel E: Rod bipolar cell circuit cell examples |
| [plot_fig8_rbcciruit_panelD.ipynb](notebooks/plot_fig8_rbcciruit_panelD.ipynb) | Figure 8 panel D: Rod bipolar cell circuit analysis |
| [plot_fig8_ribbons_panelF.ipynb](notebooks/plot_fig8_ribbons_panelF.ipynb) | Figure 8 panel F: ribbons per BC type; Supplementary Figures 7, 8: ribbon count/size distributions and pairwise statistics |
| [plot_fig8_ribbons_panelG.ipynb](notebooks/plot_fig8_ribbons_panelG.ipynb) | Figure 8 panel G: ribbons in the IPL |
| [plot_sfig10_OPL_autosegments.ipynb](notebooks/plot_sfig10_OPL_autosegments.ipynb) | Supplementary Figure 10: OPL segments, proofread vs predicted photoreceptor type |
| [plot_sfig2_A17_inputs.ipynb](notebooks/plot_sfig2_A17_inputs.ipynb) | Supplementary Figure 2: A17 inputs from bipolar cells |
| [plot_A17_mosaics.ipynb](notebooks/plot_A17_mosaics.ipynb) | Supplement: A17 mosaic analysis |
| [plot_responses_GCL3.ipynb](notebooks/plot_responses_GCL3.ipynb) | Supplement: morphology and responses of all mapped ROIs in field GCL3 |

For all deeper analyses of functional responses, refer to the notebooks in [this folder](https://github.com/eyewire2/eyewire2-functional-analysis/tree/main/notebooks/analysis/) in our separate repository for functional data.
