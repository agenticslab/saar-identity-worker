<#
============================================================
 Build + push the Saar Identity (PuLID-Flux) worker image.
============================================================
 Usage:
   .\build_and_push.ps1 -Image "<registry>/<repo>:<tag>"
   .\build_and_push.ps1 -Registry "docker.io/youruser"      # tag defaults to :latest

 Examples:
   .\build_and_push.ps1 -Image "docker.io/maheshjoshi/saar-identity-worker:latest"
   .\build_and_push.ps1 -Registry "ghcr.io/yourorg"

 After "PUSH OK", go to RunPod -> Serverless -> New Endpoint, use the pushed image,
 attach NO network volume, set the R2_* env vars, then copy the endpoint id into
 RUNPOD_IDENTITY_ENDPOINT_ID in the backend .env.
#>
param(
    [string]$Image,
    [string]$Registry
)
$ErrorActionPreference = "Stop"

if (-not $Image -and $Registry) {
    $Image = ($Registry.TrimEnd('/')) + "/saar-identity-worker:latest"
}
if (-not $Image) {
    Write-Error "Pass -Image '<registry>/saar-identity-worker:latest' or -Registry '<registry>'"
    exit 1
}

# Build context = this script's directory (where the Dockerfile lives).
Set-Location -Path $PSScriptRoot

Write-Host "=========================================="
Write-Host "  Building Saar Identity Worker"
Write-Host "  image:   $Image"
Write-Host "  context: $PSScriptRoot"
Write-Host "=========================================="

docker build -t $Image .
if ($LASTEXITCODE -ne 0) { Write-Error "docker build failed"; exit 1 }
Write-Host "[OK] build complete"

docker push $Image
if ($LASTEXITCODE -ne 0) { Write-Error "docker push failed"; exit 1 }

Write-Host "=========================================="
Write-Host "PUSH OK -> $Image"
Write-Host "Next: RunPod -> Serverless -> New Endpoint -> use this image"
Write-Host "      No network volume - set R2_* env vars - GPU 24GB+"
Write-Host "      Then: RUNPOD_IDENTITY_ENDPOINT_ID=<endpoint id>"
Write-Host "=========================================="
