#!/bin/bash
# Read-only diagnostics for SSH / remote-IDE / training stability on the remote server.
# Modifies nothing, reads no secrets, sends nothing over the network.
# Usage: bash cluster/remote/diagnose_server.sh [> report.txt]

section() { printf '\n===== %s =====\n' "$1"; }

section "Host / OS / kernel"
hostname; grep -E '^(NAME|VERSION)=' /etc/os-release; uname -r; uptime

section "OpenSSH"
ssh -V 2>&1
echo "sshd service: $(systemctl is-active sshd 2>&1)"
# sshd -T needs root; fall back to a note instead of guessing
if sshd -T >/dev/null 2>&1; then
    sshd -T 2>/dev/null | grep -Ei '^(clientalive|tcpkeepalive|maxsessions|maxstartups)'
else
    echo "sshd effective config not readable as $USER (needs root) -- ask admin for: sshd -T | grep -i alive"
fi
echo "kernel TCP keepalive: time=$(cat /proc/sys/net/ipv4/tcp_keepalive_time)s intvl=$(cat /proc/sys/net/ipv4/tcp_keepalive_intvl)s probes=$(cat /proc/sys/net/ipv4/tcp_keepalive_probes)"

section "Current connection"
echo "SSH_CONNECTION=${SSH_CONNECTION:-<not an ssh shell>}"

section "Recent sessions for $USER (source IP, duration)"
# Durations clustering at ~2h11m-2h14m mean the client vanished silently and the kernel
# keepalive (7200s + 9x75s) reaped the session -- the drop happened earlier on the client side.
last -i -F "$USER" 2>/dev/null | head -25

section "Established SSH sockets on :22, all users (keepalive timers; last field = unanswered probes)"
ss -tno state established '( sport = :22 )' 2>/dev/null | head -30

section "User-level ~/.ssh/config keep-alive lines (outbound ssh from this host)"
grep -niE 'host |alive' ~/.ssh/config 2>/dev/null || echo "(none)"
stat -c '%A %n' ~/.ssh ~/.ssh/known_hosts ~/.ssh/authorized_keys 2>/dev/null

section "Resources"
nproc; free -h; df -h "$HOME" / 2>/dev/null; df -i "$HOME" 2>/dev/null | tail -1
echo "ulimit -n=$(ulimit -n) -u=$(ulimit -u)"
echo "my process count: $(ps -u "$USER" --no-headers | wc -l)"

section "OOM / NIC errors (kernel log, if readable)"
dmesg -T 2>/dev/null | grep -iE 'out of memory|killed process' | tail -5 || echo "dmesg not readable"
ip -s link 2>/dev/null | grep -A5 -E '^[0-9]+: e' | grep -E '^[0-9]|errors' -A1 | head -20

section "Slurm jobs (training should run here, not in an SSH shell)"
squeue -u "$USER" 2>/dev/null || echo "squeue unavailable"

section "tmux sessions"
tmux ls 2>/dev/null || echo "(no tmux server)"

section "VS Code server: how recent sessions ended"
LOGDIR="$HOME/.vscode-server/data/logs"
for d in $(ls -t "$LOGDIR" 2>/dev/null | head -4); do
    echo "-- $d"
    grep -hE 'disconnected|SIGPIPE|exited with|shutting down|Unknown reconnection' "$LOGDIR/$d/remoteagent.log" 2>/dev/null | tail -4
done
