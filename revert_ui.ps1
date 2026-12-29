# Restore Sidekick's pre-Raycast UI snapshot cleanly.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$bak = Join-Path $root ".ui_backups\pre_raycast_v1"

if (-not (Test-Path $bak)) {
    Write-Error "Backup folder not found at $bak"
    exit 1
}

Copy-Item (Join-Path $bak "ui\sidebar.py") (Join-Path $root "ui\sidebar.py") -Force
Copy-Item (Join-Path $bak "ui\cards.py") (Join-Path $root "ui\cards.py") -Force
Copy-Item (Join-Path $bak "ui\icons.py") (Join-Path $root "ui\icons.py") -Force
Copy-Item (Join-Path $bak "config.json") (Join-Path $root "config.json") -Force

Write-Host "Restored previous Sidekick UI from $bak" -ForegroundColor Green
