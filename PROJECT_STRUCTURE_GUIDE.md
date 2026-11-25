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
├── logger/
│   ├── logger.py                    # DualLogger (tee stdout to file) + run header (host, versions, git, Slurm job)
│   └── task_log.py                  # TaskLog: one log file per invocation + config snapshot + task index entry
│
├── tools/
│   ├── core/                        # paths, sorting, parsing, seeding, environment, memory, checks
│   ├── data/prepare_benchmarks.py   # unpack + verify UCSD Ped1/Ped2, Avenue, ShanghaiTech archives
│   ├── data/make_subset.py          # tiny smoke-test subsets with class-balanced test clips
│   ├── inspection/inspect_datasets.py  # frames vs labels report for any profile
│   └── reporting/collect_runs.py    # table/CSV of every task of every run, from experiments/index.jsonl
│
├── cluster/                         # Slurm: submit.sh, monitor.sh, slurm/{train,eval}.slurm, remote/ (SSH)
├── kaggle_sync/sync.py              # upload a run's best checkpoints + logs to a private Kaggle dataset
│
├── testing/                         # unittest suite; test_pipeline.py runs everything
│   ├── test_config.py   test_data.py   test_metrics.py   test_numerical.py
│   ├── test_model.py    test_tools.py  test_benchmarks.py  test_pipeline.py  helpers.py
│
├── experiments/  (ignored)          # index.jsonl + <dataset>/<run_name>/{models,logs,results,jobs} (section 7)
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

## 7. Where outputs and logs go

Every output of an experiment lives in its **run folder**, and every invocation of an entry point is a **task**
recorded in one index. Relative `exp_dir` values are taken from the code checkout, not the current folder.

```
experiments/
├── index.jsonl                         # one "start" and one "end" line per task, all datasets and runs
└── <dataset>/<run_name>/               # --run_name, default "default"; one folder per experiment variant
    ├── models/   {pred,recon}_{best,last}.pth
    ├── logs/     <task>_<YYYYmmdd_HHMMSS>[_job<id>].log  + .config.json (resolved config of that task)
    ├── results/  scores_<timestamp>.npz
    └── jobs/     Slurm stdout/stderr (cluster/submit.sh)
```

| Rule | Why (what went wrong in the BiSP layout) |
| :-- | :-- |
| One log file per task invocation | BiSP appended every run and resume to one `log.txt`, mixing runs |
| Slurm output inside the run's `jobs/` | BiSP wrote `train_bisp_<id>.out` loose in `experiments/`, unrelated to any run |
| One checkpoint location (`<run>/models/`) | BiSP had both `experiments/<ds>/model.pth` and `experiments/models/<ds>/` |
| Index line written at start *and* end | a job killed by Slurm still leaves a `running` entry pointing at its log and job id |
| Exports, submissions, archives never at the repo root | BiSP kept `*_submission/` folders and 260 MB zips beside the code |
| Cluster scripts tracked; credentials never in the repo | BiSP ignored `cluster/` and looked for `kaggle.json` inside the project |

`uv run python -m tools.reporting.collect_runs [--dataset ped2] [--task eval] [--csv experiments/summary.csv]`
prints every task with its status, commit, job id and metrics.

**Cluster.** `bash cluster/submit.sh {train|eval} --dataset_type ped2 --run_name base [--follow]`; see
`cluster/README.md`. **Kaggle.** `uv run --with kaggle python -m kaggle_sync.sync --dataset_type ped2
--run_name base --once` (credentials from `~/.kaggle/kaggle.json` or `KAGGLE_USERNAME`/`KAGGLE_KEY` only).
