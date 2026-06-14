#!/usr/bin/env bash
# ============================================================
# Build + push the Saar Identity (PuLID-Flux) worker image.
# ============================================================
# Usage:
#   ./build_and_push.sh <registry>/<repo>[:tag]
#   REGISTRY=docker.io/youruser ./build_and_push.sh        # tag defaults to :latest
#
# Examples:
#   ./build_and_push.sh docker.io/maheshjoshi/saar-identity-worker:latest
#   ./build_and_push.sh ghcr.io/yourorg/saar-identity-worker:v1
#
# After it prints "PUSH OK", go to RunPod → Serverless → New Endpoint, use the
# pushed image, attach NO network volume, set the R2_* env vars, then copy the
# endpoint id into RUNPOD_IDENTITY_ENDPOINT_ID in the backend .env.
set -euo pipefail

IMAGE="${1:-}"
if [[ -z "$IMAGE" && -n "${REGISTRY:-}" ]]; then
  IMAGE="${REGISTRY%/}/saar-identity-worker:latest"
fi
if [[ -z "$IMAGE" ]]; then
  echo "ERROR: pass an image ref, e.g. ./build_and_push.sh docker.io/youruser/saar-identity-worker:latest" >&2
  exit 1
fi

# Run from this script's own directory (the build context with the Dockerfile).
cd "$(dirname "$0")"

echo "=========================================="
echo "  Building Saar Identity Worker"
echo "  image: $IMAGE"
echo "  context: $(pwd)"
echo "=========================================="

docker build -t "$IMAGE" .
echo "[OK] build complete"

docker push "$IMAGE"
echo "=========================================="
echo "PUSH OK → $IMAGE"
echo "Next: RunPod → Serverless → New Endpoint → use this image"
echo "      No network volume · set R2_* env vars · GPU 24GB+"
echo "      Then: RUNPOD_IDENTITY_ENDPOINT_ID=<endpoint id>"
echo "=========================================="
