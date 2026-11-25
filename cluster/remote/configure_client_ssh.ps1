# Add SSH client keep-alives for the cluster login node ONLY (not Host *), safely.
# - does nothing if keep-alives are already effective for the target
# - timestamped backup, idempotent marked block, validation via `ssh -G`, auto-restore on failure
# Usage (PowerShell, on the Windows client):
#   powershell -ExecutionPolicy Bypass -File ops\remote\configure_client_ssh.ps1 -Target <alias-or-ip-you-ssh-to>
# Undo: restore the printed backup, or delete the lines between the ssh-keepalive-fix markers.

param(
    [Parameter(Mandatory = $true)][string]$Target,   # exactly what you type after `ssh` / pick in VS Code
    [int]$Interval = 30,                              # seconds between encrypted keep-alive probes
    [int]$CountMax = 6                                # dead link detected after Interval*CountMax (~3 min)
)

# Native ssh stderr must not become a terminating error (Windows PowerShell 5.1), so only file ops use -ErrorAction Stop
$sshDir = Join-Path $env:USERPROFILE ".ssh"
$cfg = Join-Path $sshDir "config"
$begin = "# >>> ssh-keepalive-fix >>>"
$end = "# <<< ssh-keepalive-fix <<<"

function Get-Effective([string]$key) {
    $line = & ssh -G $Target 2>$null | Where-Object { $_ -match "^$key " }
    if ($line) { return ($line -split ' ', 2)[1] } else { return $null }
}

if (-not (Test-Path $sshDir)) { New-Item -ItemType Directory -Path $sshDir | Out-Null }
if (-not (Test-Path $cfg)) { New-Item -ItemType File -Path $cfg | Out-Null }
$original = [IO.File]::ReadAllText($cfg)
$hasBlock = $original.Contains($begin)

$current = Get-Effective "serveraliveinterval"
Write-Host "Current effective ServerAliveInterval for '$Target': $current"
if (-not $hasBlock -and $current -and $current -ne "0") {
    Write-Host "Keep-alives already configured by your existing config; nothing changed."
    exit 0
}

$backup = "$cfg.bak-" + (Get-Date -Format "yyyyMMdd-HHmmss")
Copy-Item $cfg $backup -ErrorAction Stop
Write-Host "Backup: $backup"

# Drop any previous copy of our block, then append a fresh one
$text = [regex]::Replace($original, "(?s)\r?\n?" + [regex]::Escape($begin) + ".*?" + [regex]::Escape($end) + "\r?\n?", "`r`n")
$block = @"
$begin
Host $Target
    ServerAliveInterval $Interval
    ServerAliveCountMax $CountMax
$end
"@
$new = $text.TrimEnd() + "`r`n`r`n" + $block + "`r`n"
# Windows OpenSSH expects UTF-8 without BOM
[IO.File]::WriteAllText($cfg, $new, (New-Object System.Text.UTF8Encoding($false)))

& ssh -G $Target *> $null
$ok = ($LASTEXITCODE -eq 0) -and ((Get-Effective "serveraliveinterval") -eq "$Interval")
if (-not $ok) {
    Copy-Item $backup $cfg -Force
    Write-Host "Validation FAILED (ssh -G did not parse or an earlier block overrides it). Restored backup; nothing changed."
    exit 1
}

Write-Host "Added to $cfg :"
Write-Host $block
Write-Host "Effective now: ServerAliveInterval=$(Get-Effective 'serveraliveinterval') ServerAliveCountMax=$(Get-Effective 'serveralivecountmax')"
Write-Host "Reconnect VS Code (Remote-SSH: Kill VS Code Server is NOT needed) for it to take effect."
