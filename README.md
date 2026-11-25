# VADmamba workspace (branch `main`)

This folder holds data shared by every code branch. It contains no code.

```
VADmamba/                      branch "main" (tracks only .gitignore and README.md)
  .git/                        git directory of the whole repository
  dataset/                     shared data, never tracked
    benchmark/{ped1,ped2,avenue,shanghaitech}/   prepared benchmarks
    fall_detect/ harbour/ tvad/ tvad_smoke/      other datasets
    frame_labels_*.npy                            frame labels
  Avenue_Dataset.zip  Shanghai_Tech.zip  UCSD_Anomaly_Dataset.tar.gz   raw archives
  paper.pdf
  template/                    worktree of branch "template" (VADMamba baseline)
  extension/                   worktree of branch "extension" (TCG-Mamba)
```

The code branches find the data on their own. A relative path in a config, such as
`dataset/benchmark/ped2`, is read from the checkout if it exists there, and otherwise from this
folder (`tools/core/data_root.py`). Set `VAD_DATA_ROOT` to use a different data folder.
