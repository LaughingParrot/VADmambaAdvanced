# VADMamba Project Structure Guide

Layout mirrors the BiSP project. Upstream code (jLooo/VADMamba) is kept unmodified.

```text
VADmamba/
├── dataset/                     # [DATA] images ignored by git; labels + config template tracked
│   ├── dataset_configs.json.template
│   ├── frame_labels_{ped2,avenue,shanghaitech}.npy
│   ├── fall_detect/  frames/{train,test}/<video>/  fd_gt/Fall_gt/
│   ├── harbour/      frames/{train,test}/<video>/  test_gt/*.npy
│   └── tvad/         frames/{train,test}/<video>/  gt_framelevel/*.npy
├── configs/                     # upstream optimiser / scheduler settings
├── model/                       # VQ-MaU (VQMaUnet), FlowNet2, losses, memory utils
├── data/                        # upstream copy of frame labels (used by Evaluate_frame_flow.py)
├── Train_frame_flow.py          # upstream training entry point
├── Evaluate_frame_flow.py       # upstream evaluation entry point
├── utils.py
├── experiments/ (ignored)       # checkpoints and logs
└── reports/ (ignored)
```

Note: upstream expects `<dataset_path>/<type>/training|testing/frames`, whereas the copied
datasets use `frames/train|test`. Reconciling this needs a code or path change (not yet done).
Only fall_detect, harbour and tvad images exist locally; ped2/avenue/shanghaitech have labels only.
