# Copy the three verified datasets (about 30 MB) to the GPU server with scp -O.
param(
  [string]$HostName = "chipnexus-eda-srv1",
  [string]$Remote = "/home/amousavi/sota-embedding-bench/datasets"   # ASSUMPTION: adjust for your server layout
)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
ssh $HostName "mkdir -p '$Remote'"
foreach ($d in "hdl-instantiation", "cosqa-dedup", "csn-python") {
  scp -O -r "datasets/$d" "${HostName}:$Remote/"
  if ($LASTEXITCODE -ne 0) { throw "scp failed for $d" }
}
Write-Host "Pushed. Verify on the server: docker compose run --rm bench verify-datasets"
