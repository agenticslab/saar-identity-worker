#!/bin/bash
set -e

echo "=========================================="
echo "  Saar Identity Worker — PuLID-Flux"
echo "=========================================="

# Models are baked into the image under /comfyui/models (no network volume).
echo "[INFO] checkpoints: $(ls /comfyui/models/checkpoints/ 2>/dev/null | wc -l) | pulid: $(ls /comfyui/models/pulid/ 2>/dev/null | wc -l) | insightface: $(ls /comfyui/models/insightface/models/ 2>/dev/null | wc -l)"

# ---- Start ComfyUI in background (headless) ----
echo "[INFO] Starting ComfyUI server on 127.0.0.1:8188 ..."
cd /comfyui
python main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch &

COMFY_PID=$!
echo "[INFO] ComfyUI PID: ${COMFY_PID}"

# ---- Start the RunPod handler ----
echo "[INFO] Starting RunPod handler (will wait for ComfyUI) ..."
exec python /handler.py
