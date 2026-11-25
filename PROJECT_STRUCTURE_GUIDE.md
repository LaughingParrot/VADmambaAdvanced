# VADMamba Project Structure Guide

Layout and conventions follow the BiSP project. The model code (VQ-MaU, FlowNet2 wrapper, losses) is the
upstream implementation (jLooo/VADMamba); the training, evaluation and data pipeline around it is restructured.

## 1. Directory hierarchy

```text
VADmamba/
├── dataset/                    # [DATA + CONFIG] images are git-ignored; labels and template are tracked
│   ├── dataset_configs.json.template   # tracked; copy to dataset_configs.json (ignored) to customise
│   ├── frame_labels_{ped1,ped2,avenue,shanghaitech}.npy   # global label arrays
│   ├── fall_detect/  frames/{train,test}/<video>/   fd_gt/Fall_gt/<video>.npy
│   ├── harbour/      frames/{train,test}/<video>/   test_gt/<video>.npy
│   └── tvad/         frames/{train,test}/<video>/   gt_framelevel/<video>.npy
├── preprocess/                 # [DATA PIPELINE]
│   ├── config_loader.py        # profile loading with `inherit` chains and CLI overrides
│   ├── resolver.py             # finds train/test folders (train|training[/frames], test|testing[/frames])
│   └── dataset.py              # VideoClipDataset: sliding windows of t_length+1 frames
├── model/                      # [ARCHITECTURE] no dependency on data, training or evaluation
│   ├── vadm2.py, VQMaUnet/     # VADMamba network (VQ-MaU built on VMamba)
│   ├── flownet2/               # FlowNet2-SD used for the optical-flow stream
│   ├── flow.py                 # flow targets from the last three frames of a clip
│   ├── loss_func.py            # SSIM, difference and gradient losses
│   └── builder.py              # model construction and checkpoint I/O
├── train/
│   ├── trainer.py              # Trainer: stage selection, epoch loop, evaluation, checkpointing
│   └── optim.py                # optimiser / scheduler settings (upstream setting_config)
├── evaluate/
│   ├── evaluator.py            # Evaluator: window errors -> per-video scores -> frame AUC
│   ├── metrics.py              # PSNR, min-max normalisation, temporal smoothing, AUC
│   └── labels.py               # ground-truth loading aligned to evaluation windows
├── logger/logger.py            # DualLogger: tee stdout to console and log file
├── tools/                      # seeding, GPU/device selection, frame discovery and natural sorting
├── testing/                    # CPU-only pytest suite (no CUDA / Mamba kernels required)
├── experiments/  (ignored)     # <dataset>/<t_length>/{models,log.txt}
├── reports/      (ignored)
├── Train.py                    # CLI entry point: python Train.py --dataset ped2
├── Evaluate.py                 # CLI entry point: python Evaluate.py --dataset ped2 --pred_ckpt ... --recon_ckpt ...
├── pyproject.toml, pytest.ini, .gitignore
└── README.md, PROJECT_STRUCTURE_GUIDE.md
```

Dependencies point one way: `Train.py/Evaluate.py -> train -> evaluate -> preprocess, model -> tools`.
`model` imports nothing else from the project.

## 2. Configuration

All run settings live in `dataset/dataset_configs.json` (profiles inherit from `base`); any key can be overridden on
the command line. Key settings: `t_length` (input frames), `task` (training stages), `epochs`, `batch_size`,
`dataset_path`, `labels_path` (global `.npy`) or `gt_dir` (one `.npy` per video), `gt_mismatch`
(`error` | `truncate`), `flownet_weights`, `pretrained_pred` / `pretrained_recon`.

`task`: 0 prediction only, 1 reconstruction only, 2 prediction then reconstruction (full model),
3 reconstruction on a pretrained prediction model, 4 prediction on a pretrained reconstruction model.

## 3. Data conventions

* A video of length L yields `L - t_length` windows; the first `t_length` frames of every video have no label.
* Labels: 1 = anomalous. Scores are PSNR (high = normal), so AUC is computed against `1 - label`.
* Local images: `fall_detect`, `harbour`, `tvad`. For `ped2`, `avenue`, `shanghaitech` only the label arrays are
  present; the frames must be supplied under `dataset/<name>/`.

## 4. Running

```bash
uv sync                       # plus a CUDA build of mamba-ssm for the Mamba kernels
python Train.py --dataset ped2
python Evaluate.py --dataset ped2 --pred_ckpt experiments/ped2/16/models/best_pred.pth \
                   --recon_ckpt experiments/ped2/16/models/best_recon.pth
python -m pytest              # CPU tests
```

FlowNet2-SD weights (`model/flownet2/FlowNet2-SD.pth`) are not in the repository.

## 5. Known behaviours kept from the reference implementation

* The optimiser comes from `train/optim.py` (AdamW, lr 2e-4, cosine `T_max=30`); the config `epochs` sets the loop
  length, so with 60 epochs the cosine schedule completes one full cycle and restarts.
* The SSIM term of the reconstruction loss is computed on detached NumPy copies and carries no gradient.
* During the prediction stage of a full run the evaluation mixes in the still-untrained reconstruction model.
