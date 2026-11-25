# VADMamba: Exploring State Space Models for Fast Video Anomaly Detection

![VADMamba](https://github.com/user-attachments/assets/04ba4616-c5bf-4e23-a796-b759e0fb3645)

Overview of VADMamba: (a) training and inference; (b) the VQ-MaU network; (c) the Non-negative
Vision State Space (NVSS) block (the dashed line marks the addition used in the second loop);
(d) the Vision State-Space block with SS2D.

This repository restructures the authors' release ([jLooo/VADMamba](https://github.com/jLooo/VADMamba),
ICME 2025, [arXiv 2503.21169](https://arxiv.org/abs/2503.21169)) into the layout of the BiSP project:
configuration-driven, modular, tested, and set up with `uv`. The networks are numerically the released
ones; see [PROJECT_STRUCTURE_GUIDE.md](PROJECT_STRUCTURE_GUIDE.md) for the verification and the
short list of paper-motivated differences.

## Method in brief

* **Frame prediction (FP).** A VQ-MaU network (a Mamba U-Net with a vector-quantised bottleneck) takes
  `t = 16` frames and predicts the next one. Loss: `L_p + L_vq + L_gd`.
* **Flow reconstruction (FR).** A second VQ-MaU reconstructs the FlowNet2-SD optical flow of the
  predicted frame. Loss: `L_r + L_vq + L_sim + 0.01 L_md`.
* **Training order.** FP is trained first. FR is then trained with the best FP model.
* **Inference.** Each stream gives a PSNR score per frame, min-max normalised and Gaussian-smoothed per
  clip. Clip-level fusion keeps, per clip, the stream with the higher AUC.

## Setup

```bash
uv sync          # Python 3.14 virtual environment with PyTorch 2.15 + CUDA 13.2 wheels (see pyproject.toml)
```

* **Selective-scan kernel.** `model/selective_scan.py` uses the fused CUDA kernel from
  [`mamba-ssm`](https://github.com/state-spaces/mamba) when it is installed. That needs a CUDA toolkit,
  so in practice Linux: `uv pip install mamba-ssm --no-build-isolation`.
  * Without it, a chunked PyTorch implementation of the same recurrence runs on any GPU or CPU.
    It fits a 4 GB GPU at 256x256, but it is far slower than the fused kernel: an RTX 3050 Laptop GPU
    takes about 4 s per FP training step at 256x256.
* **FlowNet2-SD weights.** These are required for the FR stream. Download `FlowNet2-SD.pth` and save it
  as `model/flownet2/FlowNet2-SD.pth`: a dictionary with `state_dict`. Sources:
  * [Google Drive](https://drive.google.com/open?id=1gwBdKeaJjJomU68x2dNl9Vdy9i9EKiaI), as linked by
    [Anomaly_Prediction](https://github.com/feiyuhuahuo/Anomaly_Prediction), whose FlowNet2-SD code
    VADMamba uses;
  * a [Baidu mirror](https://pan.baidu.com/s/1dfxVX_QX1JUUc6y3f6IDYw) (code `v7qr`).
  * NVIDIA's own link for `FlowNet2-SD_checkpoint.pth.tar` currently returns 404.
  * With `flownet_weights: null` a random FlowNet is used. That only exercises the pipeline.
* **Pretrained VADMamba weights.** These are released on
  [Google Drive](https://drive.google.com/drive/folders/14GMpQkXNm4WQg5LlNY05eR5idzWspEUj?usp=sharing)
  as whole pickled models. Load them with `--allow_pickle true`, and only from trusted sources.

## Data

Profiles live in `configs/dataset_configs.json`. That file is git-ignored; the tracked `.template` is
used when it is missing.

No data is stored in this branch. The datasets, labels and archives live once in the parent folder
(`VADmamba/dataset/`, branch `main`), shared by every worktree. The `dataset/...` paths below are
read from the checkout when present, else from that shared folder (`tools/core/data_root.py`).
Set `VAD_DATA_ROOT` to use another data folder, such as a cluster scratch disk.

| Profile | Frames | Ground truth |
| :-- | :-- | :-- |
| `ped1`, `ped2`, `avenue`, `shanghaitech` | `dataset/benchmark/<name>/{training,testing}/frames/<video>/` | `dataset/frame_labels_<name>.npy` |
| `fall_detect` | `dataset/fall_detect/frames/{train,test}/<video>/` | `dataset/fall_detect/fd_gt/Fall_gt/<video>.npy` |
| `harbour` | `dataset/harbour/frames/{train,test}/<video>/` | `dataset/harbour/test_gt/<video>.npy` |
| `tvad` | `dataset/tvad/frames/{train,test}/<video>/` | `dataset/tvad/gt_framelevel/<video>.npy` |
| `tvad_smoke` | tiny subset of `tvad` (`tools/data/make_subset.py`) | `dataset/tvad_smoke/gt/` |

The benchmark downloads are not plain frame folders, so build `dataset/benchmark/` from the
official archives with the preparation tool:
* UCSD: TIFF frames, pixel masks, and MATLAB ground truth with macOS metadata files mixed in.
* Avenue: AVI videos.
* ShanghaiTech: a split `tar.gz` inside a zip, with training data as AVI videos.

The tool decodes the videos and writes per-video labels. It checks every split against the dataset
descriptions and `dataset/frame_labels_<name>.npy`, and records the result in `PREPARED.json`.

```bash
uv run python -m tools.data.prepare_benchmarks --ucsd UCSD_Anomaly_Dataset.tar.gz \
    --avenue Avenue_Dataset.zip --shanghaitech Shanghai_Tech.zip --out dataset/benchmark
uv run python -m tools.inspection.inspect_datasets ped1 ped2 avenue shanghaitech fall_detect harbour tvad
```

## Training and evaluation

```bash
uv run python Train.py --dataset_type ped2                       # FP then FR (paper settings)
uv run python Train.py --dataset_type ped2 --stages pred         # FP only
uv run python Train.py --dataset_type ped2 --stages recon --pretrained_pred experiments/ped2/models/pred_best.pth
uv run python Train.py --dataset_type ped2 --resume true         # continue from <stage>_last.pth
uv run python Train.py --dataset_type ped2 --amp true --vram_cache true

uv run python Evaluate.py --dataset_type ped2                    # experiments/ped2/models/{pred,recon}_best.pth
uv run python Evaluate.py --dataset_type ped2 --pred_ckpt ped2_FP.pth --recon_ckpt ped2_FR.pth --allow_pickle true
```

Outputs go to `experiments/<dataset>/`:
* `models/{pred,recon}_{best,last}.pth`
* `logs/{train,eval}_log.txt`
* `results/scores_*.npz`, with per-clip scores and labels

**Smoke test on tiny real data.** This uses 2 training and 3 test videos of 40 frames at 64x64, and takes
about 2 minutes on an RTX 3050:

```bash
uv run python -m tools.data.make_subset --source dataset/tvad --gt-subdir gt_framelevel --out dataset/tvad_smoke
uv run python Train.py --dataset_type tvad_smoke
uv run python Evaluate.py --dataset_type tvad_smoke
```

## TCG-Mamba extension (grey input)

`TrainTCG.py` / `EvaluateTCG.py` train and score the grey-input extension: a temporal selective-scan
stem on skip-sampled grey frames, a straight-through VQ bottleneck with per-region codebooks, crop
training with absolute positions, a training-only backward head, and calibrated, label-free scoring
(location-whitened top-k patches, moving regions, latent distance, equal-weight fusion with an
admissibility gate). Model selection uses pseudo-anomalies built from held-out normal frames; test
labels only produce the reported AUC. Every component has a config switch for ablations; see
[PROJECT_STRUCTURE_GUIDE.md](PROJECT_STRUCTURE_GUIDE.md) section 8.

```bash
uv run python TrainTCG.py --dataset_type ped2 --report_test true
uv run python EvaluateTCG.py --dataset_type ped2
```

## Tests

```bash
uv run python testing/test_pipeline.py                        # whole suite (BiSP-style master runner)
uv run python -m unittest discover -s testing -t . -v         # same, via discovery
```

The suite covers:
* configuration inheritance and the paper settings;
* clip sampling and label alignment;
* the VRAM cache;
* the scan, SSIM and losses, against reference implementations;
* the parameter counts of paper Table III;
* checkpoint safety;
* clip-level fusion;
* an end-to-end train, evaluate and resume run on synthetic videos.

CUDA-only cases are skipped on machines without a GPU.

## Citation

```
@inproceedings{lyu2025vadmamba,
	author={Lyu, Jiahao and Zhao, Minghua and Hu, Jing and Huang, Xuewen and Chen, Yifei and Du, Shuangli},
	booktitle={2025 IEEE International Conference on Multimedia and Expo (ICME)},
	title={VADMamba: Exploring State Space Models for Fast Video Anomaly Detection},
	year={2025},
	pages={1-6},
}
```

Parts of the network code are adapted from [VM-UNet](https://github.com/JCruan519/VM-UNet), and the
flow network from [flownet2-pytorch](https://github.com/NVIDIA/flownet2-pytorch).
