# VADMamba Project Structure Guide

Engineering reference for the VADMamba code base. The layout and conventions follow the BiSP
project (`D:\Code\Computer_Vision_SOP\BiSP`). The method follows the ICME 2025 paper
(arXiv 2503.21169) and the authors' release (`jLooo/VADMamba`). Every network module produces
the same parameters, outputs and gradients as the release (see section 5).

---

## 1. Directory hierarchy

Data is not part of this branch. It lives once in the parent folder (branch `main`), next to the
worktrees, and `tools/core/data_root.py` finds it (override with `VAD_DATA_ROOT`):

```text
VADmamba/                          # parent folder, branch "main" (data only, never code)
├── template/  extension/           # worktrees of the code branches (this tree is one of them)
├── configs/  (inside each worktree)
│   ├── dataset_configs.json.template  # profiles with inheritance (base -> ped2 / avenue / ... / tvad -> tvad_smoke)
│   └── dataset_configs.json           # local copy (ignored); falls back to the template when absent
├── dataset/                         # [SHARED DATA] in the parent folder, never tracked
│   ├── frame_labels_{ped1,ped2,avenue,shanghaitech}.npy   # global frame labels of the benchmarks
│   ├── benchmark/                     # built by tools/data/prepare_benchmarks.py from the official archives
│   │   └── {ped1,ped2,avenue,shanghaitech}/
│   │       ├── training/frames/<video>/       testing/frames/<video>/
│   │       ├── testing/frame_gt/<video>.npy   (UCSD .m lists, ShanghaiTech frame masks)
│   │       ├── testing/pixel_gt/              (UCSD masks)
│   │       └── PREPARED.json                  (counts + verification against the label files)
│   ├── fall_detect/  frames/{train,test}/<video>/   fd_gt/Fall_gt/<video>.npy
│   ├── harbour/      frames/{train,test}/<video>/   test_gt/<video>.npy
│   ├── tvad/         frames/{train,test}/<video>/   gt_framelevel/<video>.npy
│   └── tvad_smoke/   tiny subset made by tools/data/make_subset.py
│
├── preprocess/                      # [DATA PIPELINE]
│   ├── config_loader.py             # DatasetConfig, load_dataset_config (inherit chains, deep merge, CLI overrides)
│   ├── resolver.py                  # resolve_dataset_paths: frames root, train/test split, ground-truth presence
│   ├── dataset.py                   # VideoClipDataset: clips of t_length + 1 frames, BGR, [-1, 1]
│   └── sharding.py                  # VRAMShardedDataset + VRAMBatchLoader: uint8 frame cache on the GPU
│
├── gpu_accelerator/                 # [HARDWARE]
│   ├── device.py                    # setup_device, enable_hardware_acceleration (cuDNN, optional TF32), VRAM stats
│   └── ops.py                       # per_sample_mse, psnr_tensor, ssim_tensor (differentiable, release constants)
│
├── model/                           # [NETWORKS] imports nothing from data / train / evaluate
│   ├── selective_scan.py            # S6 recurrence: mamba_ssm kernel if installed, else chunked PyTorch scan
│   ├── ss2d.py                      # SS2D: 2-D selective scan over 4 traversal paths (Fig. 2d)
│   ├── blocks.py                    # patch embed/merge/expand, NE module (RC), NVSS block (VSSBlock), stages
│   ├── quantizer.py                 # VectorQuantizer (Eq. 1-2)
│   ├── vq_mau.py                    # VSSM = VQ-MaU network (Fig. 2b) + VQMaU wrapper
│   ├── vadmamba.py                  # VADMamba stream, build_pred_model / build_recon_model
│   ├── loss_func.py                 # L_FP = L_p + L_vq + L_gd ; L_FR = L_r + L_vq + L_sim + 0.01 L_md
│   ├── flow.py                      # consecutive_flows: O_{t-1}, O_t from FlowNet2-SD
│   ├── checkpoint.py                # atomic save, safe load, legacy (released) checkpoint mapping, FlowNet2-SD
│   └── flownet2/                    # vendored NVIDIA FlowNet2-SD (unchanged)
│
├── train/
│   ├── optim.py                     # build_optimizer / build_scheduler from config (AdamW + cosine by default)
│   └── trainer.py                   # Trainer: FP stage -> reload best FP -> FR stage; AMP, resume, early stop
│
├── evaluate/
│   ├── labels.py                    # load_clip_labels: global or per-video ground truth aligned to clips
│   ├── metrics.py                   # PSNR, Eq. 8 normalisation, Gaussian smoothing, AUC, clip-level fusion (Eq. 9)
│   └── evaluator.py                 # Evaluator + EvaluationResult (per-clip scores, AUCs, .npz export)
│
├── logger/logger.py                 # DualLogger (tee stdout to file) + run header (host, versions, git state)
├── logger/feature_ledger.py         # per-feature ledger: features read from the config, metrics per run, one-feature effects
│
├── tools/
│   ├── core/                        # paths, sorting, parsing, seeding, environment, memory, checks
│   ├── data/prepare_benchmarks.py   # unpack + verify UCSD Ped1/Ped2, Avenue, ShanghaiTech archives
│   ├── data/make_subset.py          # tiny smoke-test subsets with class-balanced test clips
│   └── inspection/inspect_datasets.py  # frames vs labels report for any profile
│
├── testing/                         # unittest suite; test_pipeline.py runs everything
│   ├── test_config.py   test_data.py   test_metrics.py   test_numerical.py
│   ├── test_model.py    test_tools.py  test_benchmarks.py  test_pipeline.py  helpers.py
│
├── experiments/  (ignored)          # <exp_dir>/<dataset>/{models,logs,results}
├── reports/      (ignored)
├── Train.py                         # training CLI
├── Evaluate.py                      # evaluation CLI
├── pyproject.toml, uv.lock          # uv project (Python 3.14, PyTorch CUDA 13.2 wheels)
└── README.md, PROJECT_STRUCTURE_GUIDE.md
```

**Dependency direction.** Imports flow one way:
`Train.py / Evaluate.py -> train -> evaluate -> preprocess, model -> gpu_accelerator -> tools.core`.
`model` never imports data, training or evaluation code, and `tools.core` imports no other project package.

---

## 2. Configuration (`configs/dataset_configs.json`)

Profiles name a parent with `"inherit"`. Values are merged from the root down; nested dictionaries such
as `optimizer` are merged key by key, and command-line flags override last (`None` means "not given").

| Key | Default (`base`) | Meaning |
| :-- | :-- | :-- |
| `h`, `w`, `c` | 256, 256, 3 | frame size (multiples of 64 for FlowNet2-SD) and channels |
| `t_length` | 16 | input frames *t* of the FP stream (paper Sec. III-A) |
| `stages` | `["pred", "recon"]` | stages to train, in order (FP must precede FR) |
| `depths`, `depths_decoder` | `[1,1,1,1]`, `null` (= depths) | NVSS blocks per stage; Avenue uses `[2,2,2,2]` |
| `pred_embeddings`, `recon_embeddings` | 50, 10 | VQ codebook sizes of FP / FR |
| `drop_path_rate`, `motion_weight` | 0.2, 0.01 | stochastic depth; weight of L_md |
| `batch_size`, `test_batch_size` | 1, 1 | as released |
| `epochs`, `eval_every` | 60, 1 | per stage; evaluation cadence in epochs |
| `optimizer` | AdamW lr 2e-4, betas (0.9, 0.999), eps 1e-8, wd 1e-2 | any `torch.optim` class + kwargs |
| `scheduler` | CosineAnnealingLR T_max 30, eta_min 1e-5 | any `torch.optim.lr_scheduler` class, or `null` |
| `amp`, `tf32` | false, false | float16 autocast; TF32 tensor cores (off = full float32) |
| `vram_cache` | false | cache training frames on the GPU (falls back to disk if they do not fit) |
| `seed`, `early_stop`, `patience`, `resume` | 1111, false, 10, false | |
| `flownet_weights` | `model/flownet2/FlowNet2-SD.pth` | `null` = random FlowNet (pipeline tests only) |
| `pretrained_pred`, `pretrained_recon` | null | streams trained in an earlier run |
| `allow_pickle` | false | permit fully pickled checkpoints (the released weights); trusted files only |
| `dataset_path` | per profile | folder holding `train|test` or `training|testing[/frames]` |
| `labels_path` / `gt_dir` | per profile | global label file, or one `<video>.npy` per test video |
| `gt_mismatch` | `error` | `truncate` tolerates per-video label files longer than the video (fall_detect) |

---

## 3. Data and scoring conventions

* **Clips.** A video of `L` frames yields `L - t_length` clips of `t_length + 1` frames. The first
  `t_length` frames of every test video are never scored. Frames are read with OpenCV (BGR), resized,
  and mapped to `x / 127.5 - 1`.
* **Labels.** 1 = anomalous. Scores are normality scores (high PSNR = normal), so AUC uses `1 - label`.
* **Scores.** Per clip: PSNR per frame, then min-max normalisation (Eq. 8), then Gaussian smoothing
  (sigma 10, along time). FP and FR are fused per clip by AUC (Eq. 9). The released rule for clips with
  a single class is kept: they keep FP scores, or FR scores on Avenue.
* **Flow.** `O_{t-1}` = FlowNet2-SD(frame t-1 -> t), and the target `O_t` = FlowNet2-SD(frame t -> t+1),
  where t+1 is the frame FP predicts. Frames are passed as `x * 255`, and flows come back scaled by 1/255.

---

## 4. Training procedure (`train/trainer.py`)

1. **FP stage.** Trains with `L_FP`. Each evaluation selects by FP AUC and saves `pred_best.pth`.
2. **Reload.** The best FP weights are reloaded, as the paper says FR "is trained using the
   best-performing FP model".
3. **FR stage.** Trains with `L_FR`. Selection uses the clip-level fused AUC (or FR AUC when no FP model
   is available) and saves `recon_best.pth`.
4. **Every epoch.** `<stage>_last.pth` is written atomically with optimiser, scheduler and AMP-scaler
   state. `--resume true` continues from it.
5. **Non-finite losses.** These batches are skipped with a warning.
6. **Optional early stopping.** It stops a stage after `patience` evaluations without improvement.

---

## 5. Fidelity to the release, and deliberate differences

Verified against the released code (`b17ecaa`, run with a reference selective scan):

* Identical parameter names (268 tensors for `{1,1,1,1}`), identical initial weights for a given seed,
  identical outputs, VQ loss and gradients.
* Parameter counts match paper Table III: FP / FR are 14.84M / 14.77M for `{1,1,1,1}`, and
  28.21M / 28.14M for `{2,2,2,2}`.
* The released whole-model checkpoints load, with `allow_pickle`, and reproduce the release's outputs.

Differences, all of which follow the paper or fix bugs without changing the method:

| Area | Release | Here | Why |
| :-- | :-- | :-- | :-- |
| FP model selection in a full run | fused AUC with an untrained FR model | FP AUC | paper: best-performing FP |
| FR training input model | last-epoch FP | best FP reloaded | paper Sec. II |
| `L_sim` | SSIM on detached NumPy copies (no gradient) | differentiable SSIM, same value | Eq. 6 is a loss term |
| Avenue NVSS depths | hard-coded `{1,1,1,1}` | `{2,2,2,2}` | paper Sec. III-A |
| Evaluation batch > 1 | one MSE over the whole batch | per-sample MSE | correctness |
| Frame / video order | lexicographic, `/`-split paths | natural order, `os.path` | correct on Windows and for `frame_10` |
| Temporal smoothing | `cv2.GaussianBlur` on a bare 1-D array | explicit `N x 1` column | OpenCV 5 changed 1-D handling |
| Selective scan without `mamba_ssm` | crashes (`NameError`) | chunked PyTorch scan, equal up to float32 rounding | runs on any machine |
| Checkpoints | whole pickled model | state dicts + training state, `weights_only` loading | safety, resumability |

Kept exactly as released: the VQ bottleneck has no straight-through estimator, the optimiser and
scheduler settings, `drop_rate 0.1` before VQ, SSIM constants for a 255 data range, and BGR input order.

---

## 6. Benchmarks

The official archives are unpacked with `tools/data/prepare_benchmarks.py`. It reads the archives
directly, so the same command rebuilds the layout on the cluster:

| Archive | Content | Unpacked as |
| :-- | :-- | :-- |
| `UCSD_Anomaly_Dataset.tar.gz` | Ped1 (34/36) and Ped2 (16/12) train/test clips of TIFF frames; `TestXXX_gt` BMP masks; `UCSDpedN.m` frame ground truth; macOS `._*` / `.DS_Store` | original TIFFs; masks in `pixel_gt/`; `.m` lists to `frame_gt/*.npy`; junk skipped |
| `Avenue_Dataset.zip` | 16 training / 21 test AVI videos (640x360) + MATLAB volumes | frames decoded to JPEG (quality 95); volumes not needed |
| `Shanghai_Tech.zip` | `splits/shanghaitech.tar.gz.aa..ag` (one tar.gz in 7 parts): 330 training AVIs, 107 test clips as JPEG frames, frame and pixel masks | parts streamed in order (no merged copy); training AVIs decoded; test frames copied; frame masks to `frame_gt/`; pixel masks (16 GB) only with `--pixel-masks` |

Verification on the local archives:
* every train/test video count matches the dataset descriptions;
* the test-frame totals equal the label files (Ped1 7,200, Ped2 2,010, Avenue 15,324, ShanghaiTech 40,791);
* the per-video ground truth from the `.m` lists and masks equals `dataset/frame_labels_<name>.npy`.

---

## 7. Running

```bash
uv sync                                                   # creates .venv (Python 3.14, torch cu132)
uv run python Train.py --dataset_type ped2                # full model: FP then FR
uv run python Evaluate.py --dataset_type ped2             # uses experiments/ped2/models/*_best.pth
uv run python -m unittest discover -s testing -t . -v     # or: uv run python testing/test_pipeline.py
```

**Smoke test on tiny real data.** Use `tvad_smoke`: 2 training videos and 3 test videos of 40 frames,
at 64x64, for 2 epochs:

```bash
uv run python -m tools.data.make_subset --source dataset/tvad --gt-subdir gt_framelevel --out dataset/tvad_smoke
uv run python Train.py --dataset_type tvad_smoke
uv run python Evaluate.py --dataset_type tvad_smoke
```

---

## 8. TCG-Mamba extension (grey-input successor; `TrainTCG.py` / `EvaluateTCG.py`)

The extension lives beside the baseline and does not change it: `Train.py` / `Evaluate.py` and every
baseline test behave as before. Theory, evidence and the reasoning behind each choice are in
`paper.tex` and the project's evidence ledger; the IDs below (A4, B4, ...) refer to that ledger.

### 8.1 Files

```text
model/temporal_stem.py        ChannelStackStem (baseline), TemporalScanStem (B4, B2, B5), PositionEncoding (D1)
model/quantizer.py            + straight-through, dead-code reset, per-region codebooks, token distances (C4, C13, E2)
model/tcg_mamba.py            TCGMamba network + build_tcg_model
model/tcg_loss.py             TCGLoss: L_p + L_gd + L_vq + backward head (A7) + VGG (D3) + FlowNet2 teacher (D9) + box weights (D9)
preprocess/tcg_dataset.py     TCGClipDataset (grey/RGB, crops, jitter, training pseudo-anomalies), PseudoSelectionDataset, split_train_val
preprocess/pseudo_anomaly.py  training family (moving foreign patch) and selection family (skip-frame target, inverted region) (D5)
preprocess/tcg_data.py        training / calibration / selection / test splits (P5)
evaluate/calibrated_scoring.py  error maps, location whitening (E5), top-k (E4), regions (E6), latent (E2), joint AE (E7),
                                equal-z fusion with the admissibility gate (E8, E9), micro / macro / causal AUC (E11)
evaluate/tcg_evaluator.py     TCGRunner: collect maps, fit the calibration label-free, score the test split; sliding inference
train/tcg_trainer.py          training loop, label-free selection, early stopping on normal-validation error
tools/data/extract_motion_vectors.py  H.264 motion vectors, luma only, fixed causal settings (B3); needs `uv sync --extra motion`
tools/data/detect_objects.py  COCO detector boxes of the training frames, training-only loss weighting (D9)
tools/selection/select_codebook.py    codebook size by the rate-distortion rule (D10)
TrainTCG.py, EvaluateTCG.py, tcg_cli.py   entry points; `--set key=value` overrides any `tcg` option
testing/test_tcg.py           unit tests + a CPU end-to-end train/evaluate run
```

### 8.2 Feature map: ledger ID -> config switch (`tcg` block of `dataset_configs.json`)

| ID | Feature | Default | Switch |
| :-- | :-- | :-- | :-- |
| A4 | grey input, RGB target | grey -> RGB (Ped1/Ped2: grey -> grey) | `input_mode`, `target_mode` (`grey`/`rgb`) |
| A5 | luma / chroma scored separately, chroma gated | on; chroma dropped when targets carry none | `scoring.components`, `scoring.chroma_min_var` |
| A7 | backward head (training only) | weight 0.5 | `backward_weight` (0 = off) |
| A8 | skip-frame sampling | stride 2 inside a 16-frame context | `stem_strides`, `context` |
| B2 | frame differences into the stem | on | `stem_use_diff` |
| B3 | codec motion vectors | off (needs extraction) | `motion_vector_dir`, `motion_vector_input` |
| B4 | temporal selective-scan stem | on | `stem` (`tss` / `stack` = baseline) |
| B5 | multi-stride stem | off (ablation) | `stem_strides: [1, 2, 4]` |
| C4 | straight-through VQ + dead-code reset | on | `vq_straight_through`, `vq_dead_code_reset` |
| C13 | per-region codebooks | 2 x 2 regions | `vq_regions` (1 = global) |
| D1 | random crops + absolute position | 128 px crops, full-frame inference | `crop_size`, `position_encoding`, `inference` (`full`/`sliding`) |
| D3 | VGG perceptual loss (training only) | off (ablation; check `val_mse_cv`) | `perceptual_weight` |
| D5 | pseudo-anomalies | selection always; training off | `pseudo_train_prob` |
| D6 / D7 | photometric jitter; no flips or time reversal | on | `photometric_jitter` (`null` = off) |
| D9 | FlowNet2 teacher; detector box weighting (training only) | off | `flow_teacher_weight`, `object_weight`, `object_boxes_dir` |
| D10 | codebook size by rate-distortion | 50 | `codebook_size` + `tools/selection/select_codebook.py` |
| E2 | latent (VQ distance) score | on | `scoring.use_latent`, `scoring.latent_k_options` |
| E4 / E5 | top-k of location-whitened patch errors | on, k chosen on pseudo-anomalies | `scoring.use_topk`, `scoring.topk_options`, `scoring.grid` |
| E6 | moving-region scoring | on | `scoring.use_regions`, `region_quantile`, `region_margin` |
| E7 | joint appearance-motion score | off (needs motion vectors) | `scoring.use_joint` |
| E8 / E9 | equal z-weights, admissibility gate | on | `scoring.admissibility` |
| P5 | normal validation + label-free selection | 10% tail (videos for UCSD / ShanghaiTech) | `val_mode`, `val_fraction`, `select_split`, `patience` |

Dropped by decision: Legendre initialisation of the scan (B6), BiSS2D (C5), transformers (C6).

### 8.3 What uses labels

* Normal-validation windows (held-out training frames) fit every statistic.
* Selection-family pseudo-anomalies choose `k`, the admitted components and the best checkpoint.
* Test labels only produce the reported AUC (`--report_test` during training, and `EvaluateTCG.py`).
* The baseline evaluator now also reports a label-free mean fusion next to Eq. 9's per-clip choice,
  which picks each clip's stream by that clip's test AUC.

### 8.4 Running

```bash
uv sync --extra motion                                         # PyAV for motion vectors (optional)
uv run python -m tools.data.extract_motion_vectors --dataset_type avenue --out dataset/benchmark/avenue/motion_vectors
uv run python TrainTCG.py --dataset_type avenue --report_test true
uv run python TrainTCG.py --dataset_type avenue --run_name multistride --set "stem_strides=[1,2,4]"
uv run python EvaluateTCG.py --dataset_type avenue              # experiments/avenue/tcg/models/tcg_best.pth + calibration
```

## Feature ledger

`TrainTCG.py` and `EvaluateTCG.py` append records to `experiments/<dataset>/feature_ledger.jsonl`. A run's features are
read from its config (every result-relevant key, nested keys flattened), so new or renamed options are tracked without
code changes. Seeds of identical feature sets are pooled; any two feature sets that differ in exactly one key give a
measured effect of that key. Print the table with
`uv run python -m tools.inspection.feature_report --dataset_type <name> [--kind train|test]`.
Test AUC in the ledger is reporting only; it never drives a choice.
