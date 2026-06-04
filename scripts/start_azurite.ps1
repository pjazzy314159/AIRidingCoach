# Start Azurite blob emulator for local Azure Storage development.
# Requires: npm install -g azurite
#
# Usage (from repo root):
#   .\scripts\start_azurite.ps1

$ErrorActionPreference = "Stop"
$azuriteDir = Join-Path $PSScriptRoot ".." ".azurite"
New-Item -ItemType Directory -Force -Path $azuriteDir | Out-Null

Write-Host "Starting Azurite (blob only) on port 10000..."
Write-Host "Set in .env: USE_AZURITE=true"
Write-Host "Upload test files with: python scripts/upload_to_azurite.py"

azurite --silent --location $azuriteDir --blobPort 10000 --queuePort 10001 --tablePort 10002
