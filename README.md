# SlidePair — inference and result replay

The complete Zenodo package includes training and inference for assignment C (SlidePair), six screener and six expert state dictionaries, ordered splits, A–D replay and timing records. The smaller code-only ZIP excludes weights. Neither includes raw imagery, valid masks, third-party baseline implementations or training for the A/B/D controls. The original training checkpoints were verified against checkpoint_sha256.json before exporting only the inference tensors. The control hashes there are for provenance only. SHA256SUMS lists the distributed files.

## Rights, citation and data

All rights reserved. See LICENSE before using code or weights. See CITATION.cff for software attribution and DATASET.md for data access and preprocessing. The instructions below assume authorized use.

## Reproduce the reported tables without a GPU

Use Python 3.11 and NumPy. From this directory run

    python test_replay.py
    python replay.py

The first command checks stable ties and Table II. The second prints all 48 seed-level scores in Table S3, rate curves, and recorded timing summaries for Table S7. These are replays of saved statistics. They do not rerun model training or inference.

Each cache stores event IDs and four matrices with columns TP, FP, FN and mean entropy. Only screening entropy enters the ranking. A and B duplicate post-event input during screening. C and D use paired inputs. A and C use a post-event expert. B and D use a paired expert. SlidePair is C. In each event, take floor(N/5) reviews at 20%. Under equal forward cost the paired expert receives floor(floor(N/5) × 39114190336 / 71060315136) reviews. Replace entire tile counts and compute IoU after pooling pixels within each event or region. Average groups equally. The two HHDL regions belong to one earthquake. Test results were inspected during development.

Timing records contain elapsed seconds, allocated MiB, reserved MiB, changed pixels and changed selections relative to warm-up. RAM uses cached inputs. NPZ reads files serially. Once4 loads each tile once using four threads. Timing and accuracy caches are separate runs.

## Run the networks

Install compatible torch and torchvision builds alongside NumPy. Original timing used PyTorch 2.8.0 with CUDA 12.8, BF16, batch 16 and RTX 6000D. CPU smoke testing uses random weights and synthetic inputs.

    python smoke.py
    python infer.py splits/GVLM_test.json /path/to/tiles --screener weights/GVLM_18_screener.pt --expert weights/GVLM_18_expert.pt --output masks.npz

Each split file lists relative paths and groups in original order. Each tile is a registered NPZ with A and B (pre/post uint8 RGB, 256 by 256 by 3) and valid (binary 256 by 256). Supply matching state dictionaries or checkpoints with a model key. Only load trusted files. The expert loader removes inactive temporal layers from the original stored model. This explains why the standalone inference branch has 52.96 M parameters versus 53.96 M stored. No training or fitting is needed for the router.

Add --device cpu for FP32 or --benchmark for synchronized CUDA timing with all three input modes. Use --mode Screener or --mode Expert for a single branch. The portable timing path covers these two branches and SlidePair. BIT and TinyCD timing is available as archived measurements only. The live CUDA path was not rebenchmarked for this release.

## Training

Run from SlidePair/ on a BF16-capable CUDA GPU. Use Python 3.11, torch 2.8 and torchvision 0.23 with NumPy. Prepare registered 256-pixel NPZ tiles under data/GVLM and data/HHDL following the paths in splits/. Include binary 2-D label and valid arrays and the RGB inputs described above. The loader caches train and development tiles in host memory. Place the torchvision Swin-S ImageNet initialization file swin_s-5e29d889.pth beside train.py for expert training only.

    python prepare.py
    python train.py --config configs/GVLM_18_screener.json
    python train.py --config configs/GVLM_18_expert.json

Repeat with the other configs as needed. --probe runs a synthetic CUDA check. Use --resume only with trusted interrupted runs. Each network trains independently with AdamW, effective batch 16 and up to 6000 updates. The screener uses 0.0003 and the expert 0.0001. Select runs/<name>/best.pt by development macro IoU. The training scripts are portable adaptations of the experiment scripts. Full retraining was not repeated during packaging. The two networks do not share a checkpoint. Use the same dataset and seed for both branches. A test manifest is checked for group overlap without reading test labels.
