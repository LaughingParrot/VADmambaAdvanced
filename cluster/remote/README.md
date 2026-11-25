# Remote session reliability

The goal is that an SSH or VS Code disconnect never stops an experiment.

## Where to run training

| How you launch | Survives an SSH / VS Code drop? | Use for |
|---|---|---|
| `bash cluster/submit.sh train ...` | Yes. Slurm owns the process on a compute node | All real training |
| `python Train.py` inside `tmux` on the login node | Yes | Short CPU debugging only (login-node GPUs are restricted) |
| `python Train.py` in a VS Code / SSH terminal | **No.** It dies when the session hangs up | Never for long runs |

Resume after any interruption, in the same run folder:

```bash
bash cluster/submit.sh train --dataset_type ped2 --run_name base --resume true   # <run>/models/<stage>_last.pth
```

`<stage>_last.pth` is written every epoch with model, optimizer, scheduler, AMP scaler, epoch, best AUC and
patience counter; `<stage>_best.pth` only when the evaluation AUC improves.

tmux basics: `tmux new -s train`, detach with `Ctrl+B D`, reattach with `tmux attach -t train`.

## Scripts

| Script | Where | Changes anything? |
|---|---|---|
| `diagnose_server.sh` | server | No (read-only) |
| `diagnose_client.ps1 -Server <host>` | Windows client | No (read-only) |
| `configure_client_ssh.ps1 -Target <host>` | Windows client | Adds keep-alives for that one host. Makes a backup, validates with `ssh -G`, restores the backup if validation fails |
| `configure_server_sshd.sh` | server, **admin/root only** | Adds `ClientAliveInterval 60` / `CountMax 5`. Makes a backup, validates with `sshd -t`, reloads, restores on failure |

## What usually causes the drops

A session that ends 2h11m–2h14m after the last traffic was killed by the kernel TCP keepalive
(7200 s + 9 × 75 s): the client vanished silently (laptop sleep, Wi-Fi or VPN address change, NAT timeout),
and the server noticed only two hours later. SSH-level keep-alives (`configure_client_ssh.ps1`) keep idle
sessions alive through NAT; nothing can keep a session alive across an IP change, which is why long runs
belong in Slurm.
