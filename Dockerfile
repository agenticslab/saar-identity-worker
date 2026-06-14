# ============================================================
# Saar Identity Worker — PuLID-Flux RunPod Serverless
# ============================================================
# Base: CUDA 12.8.1 + PyTorch 2.8.0
# Inference: ComfyUI (headless) + PuLID-Flux custom nodes
# Identity: InsightFace (antelopev2) + EVA-CLIP
# Models: BAKED INTO THE IMAGE (no network volume — FlashBoot serverless)
# ============================================================

FROM runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404

ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_PREFER_BINARY=1
ENV PYTHONUNBUFFERED=1
ENV COMFYUI_PATH=/comfyui
# Cache EVA-CLIP / HF downloads inside the image so cold starts don't re-download.
ENV HF_HOME=/comfyui/.cache/huggingface

# ---- System dependencies ----
RUN apt-get update && apt-get install -y \
    git wget curl ffmpeg unzip \
    libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# ---- Clone ComfyUI ----
RUN git clone https://github.com/comfyanonymous/ComfyUI.git ${COMFYUI_PATH}

WORKDIR ${COMFYUI_PATH}
RUN sed -i '/^torch/d' requirements.txt && \
    pip install -r requirements.txt

# ---- PuLID-Flux custom nodes (lldacing fork — current ComfyUI compatible) ----
RUN cd ${COMFYUI_PATH}/custom_nodes && \
    git clone https://github.com/lldacing/ComfyUI_PuLID_Flux_ll.git && \
    cd ComfyUI_PuLID_Flux_ll && \
    (pip install -r requirements.txt 2>/dev/null || true)

# ---- Identity / verification + download deps ----
RUN pip install \
    runpod boto3 requests pillow numpy \
    "huggingface_hub[cli]" \
    insightface==0.7.3 \
    onnxruntime-gpu \
    facexlib timm einops ftfy

# ============================================================
# BAKE MODELS INTO THE IMAGE (no network volume)
# ============================================================
# 1. Flux all-in-one fp8 checkpoint (~12 GB). wget is more reliable than huggingface-cli for large files.
RUN mkdir -p ${COMFYUI_PATH}/models/checkpoints && \
    wget -q --show-progress --tries=3 --timeout=600 \
        -O ${COMFYUI_PATH}/models/checkpoints/flux1-dev-fp8.safetensors \
        "https://huggingface.co/Comfy-Org/flux1-dev/resolve/main/flux1-dev-fp8.safetensors"

# 2. PuLID-Flux weights.
RUN mkdir -p ${COMFYUI_PATH}/models/pulid && \
    wget -q --show-progress --tries=3 --timeout=300 \
        -O ${COMFYUI_PATH}/models/pulid/pulid_flux_v0.9.1.safetensors \
        "https://huggingface.co/guozinan/PuLID/resolve/main/pulid_flux_v0.9.1.safetensors"

# 3. InsightFace antelopev2 pack (used by PuLID node AND ArcFace verify).
RUN mkdir -p ${COMFYUI_PATH}/models/insightface/models && \
    cd /tmp && \
    wget -q https://github.com/deepinsight/insightface/releases/download/v0.7/antelopev2.zip && \
    unzip -q antelopev2.zip -d ${COMFYUI_PATH}/models/insightface/models/ && \
    rm antelopev2.zip

# NOTE: EVA-CLIP (EVA02-CLIP-L-14-336) is fetched by the PuLID node on first run
# and cached under HF_HOME (baked above). To fully pre-bake it, add a warm step here.

# ---- Worker files ----
COPY src/handler.py /handler.py
COPY src/start.sh  /start.sh

RUN chmod +x /start.sh
RUN mkdir -p ${COMFYUI_PATH}/output ${COMFYUI_PATH}/input

# ---- Verify CUDA ----
RUN python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA {torch.version.cuda}')"

CMD ["/start.sh"]
