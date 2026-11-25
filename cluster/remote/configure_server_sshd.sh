#!/bin/bash
# FOR THE CLUSTER ADMIN (needs root). Optional server-side companion to the client fix:
# reap SSH sessions whose client vanished after ~5 min instead of the kernel default ~2h11m.
# - no-op if ClientAliveInterval is already set
# - timestamped backup, inserted before the first Match block (so it stays global),
#   validated with `sshd -t`, reloaded (existing sessions are not dropped), auto-restored on failure
# Usage: sudo bash cluster/remote/configure_server_sshd.sh [interval=60] [countmax=5]
# Undo:  sudo cp <printed backup> /etc/ssh/sshd_config && sudo sshd -t && sudo systemctl reload sshd

set -euo pipefail
INTERVAL="${1:-60}"
COUNTMAX="${2:-5}"
CFG=/etc/ssh/sshd_config

[ "$(id -u)" -eq 0 ] || { echo "must run as root"; exit 1; }

if grep -qiE '^\s*ClientAliveInterval\s' "$CFG"; then
    echo "ClientAliveInterval already set; nothing changed:"
    grep -niE '^\s*ClientAlive' "$CFG"
    exit 0
fi

BACKUP="$CFG.bak-$(date +%Y%m%d-%H%M%S)"
cp -p "$CFG" "$BACKUP"
echo "Backup: $BACKUP"

restore() {
    echo "FAILED -- restoring $BACKUP"
    cp -p "$BACKUP" "$CFG"
    sshd -t && systemctl reload sshd || true
    exit 1
}

BLOCK=$(printf '# ssh-keepalive-fix: detect vanished clients\nClientAliveInterval %s\nClientAliveCountMax %s\n' "$INTERVAL" "$COUNTMAX")
TMP=$(mktemp)
# Options after a Match line only apply to that Match, so insert before the first one
awk -v block="$BLOCK" '!done && /^[[:space:]]*Match[[:space:]]/ { print block; done=1 } { print } END { if (!done) print block }' "$CFG" > "$TMP"
cat "$TMP" > "$CFG"; rm -f "$TMP"

sshd -t || restore
systemctl reload sshd || restore
sleep 1
systemctl is-active --quiet sshd || restore

echo "Changed $CFG:"
diff "$BACKUP" "$CFG" || true
sshd -T | grep -Ei '^clientalive'
