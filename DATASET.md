# SlidePair data preparation

Download the original datasets from their authors. Follow their access and reuse terms, and cite the dataset papers separately from SlidePair. Neither ZIP includes source images, annotation rasters or pixel validity maps. The supplied split lists describe this study's partitions.

| Source | Train | Development | Test | Grouping |
|---|---:|---:|---:|---|
| [GVLM](https://github.com/zxk688/GVLM) · [paper](https://doi.org/10.1016/j.isprsjprs.2023.01.018) | 4831 | 1590 | 1175 | 11 / 3 / 3 events |
| [HHDL](https://github.com/yixin28/HHDL-Dataset) · [paper](https://doi.org/10.1016/j.isprsjprs.2026.08.007) | 1551 | 465 | 1024 | regions 1–3 / 4 / 5–6 |

Counts refer to tile pairs. HHDL covers six spatial regions of one earthquake. Both test sets were inspected during development.

## GVLM

Use the 17-event RGB change-detection release (GVLM_CD). For each event read im1.png as pre-event RGB, im2.png as post-event RGB and ref.png as a single-channel 0/255 mask. Keep the original registered pixel grid. Set valid to one over the original extent and convert the label to uint8 by testing for values above zero. Preserve event spelling, spaces and case. Use the supplied splits, including Los Lagos_Chile, Shimen_China and Jiuzhaigou_China for testing. Write each tile as data/GVLM/{event}/{top}_{left}.npz.

## HHDL

For each region i from 1 to 6, read A/{i}.png, B/{i}.png and label/{i}.png. Keep the first three image channels. If a label is RGB, verify that all three channels agree and use one. Map positive values to one. Initialize valid to one and exclude transparent pixels in either image. Exclude the bottom 100 rows within the leftmost 200 columns and the following spatial buffers. Coordinates are zero-based, half-open rectangles (left, top, right, bottom) on the original 8192 by 4322 grid. Overlapping exclusions are applied as a union.

| Region | Exclusions |
|---|---|
| 1 | (7936,4066,8192,4322) |
| 2 | (0,4066,8192,4322) |
| 3 | (7936,0,8192,4322), (0,4066,8192,4322) |
| 4 | (0,0,8192,256), (0,0,256,4322), (0,4066,8192,4322) |
| 5 | (0,0,8192,256) |
| 6 | (0,0,256,256), (0,0,8192,256) |

Write data/HHDL/tiles/r{i}_y{top}_x{left}.npz. The test regions must remain separate when averaging IoU.

## Shared tiling and file checks

From the top left, advance 256 pixels horizontally then vertically without overlap. Zero-pad incomplete tiles on the right and bottom, including valid. Skip only tiles without valid pixels. Keep valid background-only tiles. Match the relative file names and row order in splits/{dataset}_{train,dev,test}.json. Stable entropy sorting depends on this order.

Use numpy.savez_compressed with four uint8 arrays per file.

| Key | Shape | Meaning |
|---|---|---|
| A | 256 × 256 × 3 | Pre-event RGB, 0–255 |
| B | 256 × 256 × 3 | Post-event RGB, 0–255 |
| label | 256 × 256 | Background 0, landslide 1 |
| valid | 256 × 256 | Excluded 0, included 1 |

Keep RGB values unnormalized on disk. The loader divides by 255, subtracts (0.485, 0.456, 0.406), divides by (0.229, 0.224, 0.225) and masks invalid pixels.

Run from the SlidePair directory after creating the NPZ tiles.

```sh
python prepare.py
python infer.py splits/GVLM_test.json data/GVLM --screener weights/GVLM_18_screener.pt --expert weights/GVLM_18_expert.pt --output masks.npz
```

prepare.py writes manifest wrappers and checks that files and groups do not overlap across splits. It does not download images, generate tiles or validate their contents. Check counts and file existence before training. For replay without source imagery, run python test_replay.py and python replay.py.
