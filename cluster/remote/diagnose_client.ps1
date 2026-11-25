# Read-only diagnostics for the Windows client used to reach the cluster.
# Modifies nothing, prints no keys. Usage (PowerShell):
#   powershell -ExecutionPolicy Bypass -File ops\remote\diagnose_client.ps1 -Server <cluster-host>

param([Parameter(Mandatory = $true)][string]$Server)

function Section($t) { Write-Host "`n===== $t =====" }

Section "OS / OpenSSH"
(Get-CimInstance Win32_OperatingSystem).Caption
& ssh -V 2>&1
(Get-Command ssh).Source

Section "~/.ssh/config (Host + keep-alive lines only)"
$cfg = Join-Path $env:USERPROFILE ".ssh\config"
if (Test-Path $cfg) { Select-String -Path $cfg -Pattern '^\s*(Host|HostName|ServerAlive|TCPKeepAlive|ConnectTimeout)' | ForEach-Object { $_.Line } }
else { "(no ssh config)" }

Section "Effective settings for $Server"
& ssh -G $Server 2>$null | Select-String -Pattern '^(serveraliveinterval|serveralivecountmax|tcpkeepalive|connecttimeout) '

Section "Active network adapters / IP (does this change between sessions?)"
Get-NetAdapter | Where-Object Status -eq 'Up' | Format-Table Name, InterfaceDescription, LinkSpeed -AutoSize
Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.IPAddress -notlike '127.*' -and $_.IPAddress -notlike '169.254*' } | Format-Table InterfaceAlias, IPAddress, PrefixOrigin -AutoSize
netsh wlan show interfaces | Select-String -Pattern '^\s*(SSID|BSSID|Signal|Radio type|State)'

Section "VPN adapters"
Get-NetAdapter | Where-Object { $_.InterfaceDescription -match 'VPN|TAP|WireGuard|Cisco|Fortinet|GlobalProtect' } | Format-Table Name, Status -AutoSize

Section "Reachability of ${Server}:22"
Test-NetConnection -ComputerName $Server -Port 22 | Format-List ComputerName, RemoteAddress, TcpTestSucceeded, InterfaceAlias, SourceAddress
& ping -n 20 $Server | Select-Object -Last 4

Section "Sleep / network drops in the last 3 days (System log)"
Get-WinEvent -FilterHashtable @{LogName='System'; StartTime=(Get-Date).AddDays(-3); Id=42,107,1,27,4201,4202,10400,8003} -ErrorAction SilentlyContinue |
    Select-Object -First 30 TimeCreated, Id, ProviderName, @{n='Msg';e={($_.Message -split "`n")[0]}} | Format-Table -AutoSize -Wrap

Section "Wi-Fi adapter power saving"
Get-NetAdapterPowerManagement -ErrorAction SilentlyContinue | Format-Table Name, AllowComputerToTurnOffDevice -AutoSize
powercfg /a
