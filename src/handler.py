"""
Saar Identity Worker — PuLID-Flux RunPod Serverless Handler
===========================================================
Purpose
-------
Image-to-image **identity-preserving** generation. Given a reference photo of a
person (or couple) plus a prompt describing a new scene, this worker generates a
brand-new image where:

  * the FACE / identity is preserved (PuLID-Flux injects the InsightFace embedding)
  * the SCENE, outfit, pose, lighting and background are fully transformed by the prompt

This is the correct mechanism for "same person, new scene" — unlike Flux Redux
(a style adapter) the identity here comes from the face embedding, NOT from an
img2img init latent, so the scene can change completely while the face stays.

Input (job["input"])
---------------------
    {
        "prompt":              "couple celebrating on a FIFA World Cup 2026 pitch, confetti, floodlights",
        "negative_prompt":     "blurry, deformed, extra fingers, watermark",
        "reference_image_url":  "https://.../couple.jpg",   # OR
        "reference_image_b64":  "<base64 png/jpg>",
        "identity_weight":      0.9,        # PuLID weight (0-1). Higher = stronger face lock.
        "start_at":             0.0,        # PuLID applied from this fraction of steps
        "end_at":               1.0,        # ...to this fraction (lower end_at = looser late detail)
        "strength":             0.0,        # 0 = txt2img+ID (recommended). >0 = img2img init denoise.
        "steps":                28,
        "guidance_scale":       3.5,        # Flux guidance
        "aspect_ratio":         "9:16",     # or pass width/height directly
        "width":                896,
        "height":               1152,
        "seed":                 12345,      # <0 = random
        "verify":               true,       # run ArcFace similarity check
        "verify_threshold":     0.85,       # rerun if below this
        "max_retries":          2,          # max extra attempts to beat the threshold
        "return_base64":        false       # also return inline base64 (small images only)
    }

Output
------
    {
        "image_url":            "https://.../keyframes/uuid.png",
        "image_base64":         "<optional>",
        "identity_similarity":  0.91,
        "seed_used":            12345,
        "retries":              1,
        "verified":             true,
        "mode":                 "txt2img_id",
        "status":               "success"
    }
"""

from __future__ import annotations

import base64
import glob
import logging
import os
import random
import time
import uuid
from io import BytesIO

import boto3
import numpy as np
import requests
import runpod

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
COMFY_API = "http://127.0.0.1:8188"
COMFY_INPUT_DIR = "/comfyui/input"
OUTPUT_DIR = "/comfyui/output"

# Model filenames (baked into the image — see Dockerfile). No network volume.
# All-in-one fp8 checkpoint (UNet + CLIP-L + T5 + VAE) loaded via CheckpointLoaderSimple,
# matching the existing Saar Flux worker.
FLUX_CKPT = os.environ.get("IDENTITY_FLUX_CKPT", "flux1-dev-fp8.safetensors")
PULID_FILE = os.environ.get("IDENTITY_PULID_FILE", "pulid_flux_v0.9.1.safetensors")
INSIGHTFACE_PROVIDER = os.environ.get("IDENTITY_INSIGHTFACE_PROVIDER", "CUDA")

logger = logging.getLogger("identity_handler")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# Lazily-initialised InsightFace app for verification (separate from the ComfyUI nodes).
_FACE_APP = None


# ---------------------------------------------------------------------------
# ComfyUI lifecycle
# ---------------------------------------------------------------------------
def wait_for_comfyui(timeout: int = 600) -> None:
    logger.info("Waiting for ComfyUI to become ready …")
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = requests.get(f"{COMFY_API}/system_stats", timeout=5)
            if r.status_code == 200:
                logger.info("ComfyUI is ready ✓")
                return
        except requests.exceptions.ConnectionError:
            pass
        time.sleep(2)
    raise RuntimeError(f"ComfyUI did not start within {timeout}s")


# ---------------------------------------------------------------------------
# Reference image handling
# ---------------------------------------------------------------------------
def _decode_data_uri_or_b64(data: str) -> bytes:
    if data.startswith("data:"):
        _, _, b64 = data.partition(",")
        return base64.b64decode(b64)
    return base64.b64decode(data)


def fetch_reference_bytes(inp: dict) -> bytes:
    """Resolve the reference image bytes from a URL or base64 payload."""
    url = (inp.get("reference_image_url") or "").strip()
    if url:
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        return resp.content
    b64 = inp.get("reference_image_b64") or ""
    if b64:
        return _decode_data_uri_or_b64(b64)
    raise ValueError("No reference_image_url or reference_image_b64 provided")


def save_reference_to_comfy_input(raw: bytes) -> str:
    """Write the reference image into ComfyUI's input dir so LoadImage can read it."""
    os.makedirs(COMFY_INPUT_DIR, exist_ok=True)
    filename = f"saar_ref_{uuid.uuid4().hex}.png"
    # Normalise to PNG via PIL so ComfyUI always reads a clean file.
    from PIL import Image

    img = Image.open(BytesIO(raw)).convert("RGB")
    img.save(os.path.join(COMFY_INPUT_DIR, filename), format="PNG")
    return filename


# ---------------------------------------------------------------------------
# Aspect ratio → dimensions
# ---------------------------------------------------------------------------
def resolve_dimensions(inp: dict) -> tuple[int, int]:
    if inp.get("width") and inp.get("height"):
        return int(inp["width"]), int(inp["height"])
    ar = str(inp.get("aspect_ratio", "1:1")).strip()
    table = {
        "9:16": (896, 1152),
        "16:9": (1152, 896),
        "1:1": (1024, 1024),
        "4:5": (896, 1120),
        "3:4": (896, 1152),
    }
    return table.get(ar, (1024, 1024))


# ---------------------------------------------------------------------------
# PuLID-Flux workflow builder
# ---------------------------------------------------------------------------
def build_pulid_flux_workflow(
    *,
    prompt: str,
    negative_prompt: str,
    reference_filename: str,
    width: int,
    height: int,
    steps: int,
    guidance: float,
    seed: int,
    identity_weight: float,
    start_at: float,
    end_at: float,
    strength: float,
) -> dict:
    """
    Build a ComfyUI API-format graph for PuLID-Flux identity generation.

    Node packs required on the image (see Dockerfile / README):
      * ComfyUI core (CheckpointLoaderSimple, FluxGuidance, KSampler…)
      * ComfyUI_PuLID_Flux_ll  →  PulidFluxModelLoader, PulidFluxEvaClipLoader,
                                   PulidFluxInsightFaceLoader, ApplyPulidFlux

    Strategy:
      identity comes from ApplyPulidFlux (face embedding patched into the Flux model).
      * strength == 0  →  EmptyLatentImage + denoise 1.0  (txt2img + ID — full scene change)
      * strength  > 0  →  VAEEncode(reference) + denoise=strength (img2img + ID — keeps comp)

    The all-in-one fp8 checkpoint exposes MODEL=[1,0], CLIP=[1,1], VAE=[1,2].
    """
    use_img2img = strength and strength > 0.0
    denoise = float(strength) if use_img2img else 1.0

    wf: dict = {
        # ── Flux base model (all-in-one fp8: UNet + CLIP + T5 + VAE) ──
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": FLUX_CKPT},
            "_meta": {"title": "Flux fp8 checkpoint"},
        },
        # ── PuLID loaders ──
        "4": {
            "class_type": "PulidFluxModelLoader",
            "inputs": {"pulid_file": PULID_FILE},
            "_meta": {"title": "PuLID-Flux weights"},
        },
        "5": {
            "class_type": "PulidFluxEvaClipLoader",
            "inputs": {},
            "_meta": {"title": "EVA-CLIP"},
        },
        "6": {
            "class_type": "PulidFluxInsightFaceLoader",
            "inputs": {"provider": INSIGHTFACE_PROVIDER},
            "_meta": {"title": "InsightFace (antelopev2)"},
        },
        # ── Reference image ──
        "7": {
            "class_type": "LoadImage",
            "inputs": {"image": reference_filename},
            "_meta": {"title": "Reference photo"},
        },
        # ── Apply PuLID identity to the Flux model ──
        "8": {
            "class_type": "ApplyPulidFlux",
            "inputs": {
                "model": ["1", 0],
                "pulid_flux": ["4", 0],
                "eva_clip": ["5", 0],
                "face_analysis": ["6", 0],
                "image": ["7", 0],
                "weight": float(identity_weight),
                "start_at": float(start_at),
                "end_at": float(end_at),
            },
            "_meta": {"title": "Apply PuLID-Flux"},
        },
        # ── Prompt encode + Flux guidance ──
        "9": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": prompt, "clip": ["1", 1]},
            "_meta": {"title": "Positive"},
        },
        "10": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": negative_prompt, "clip": ["1", 1]},
            "_meta": {"title": "Negative"},
        },
        "11": {
            "class_type": "FluxGuidance",
            "inputs": {"conditioning": ["9", 0], "guidance": float(guidance)},
            "_meta": {"title": "Flux Guidance"},
        },
        # ── Sampler ──
        "13": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["8", 0],
                "positive": ["11", 0],
                "negative": ["10", 0],
                "latent_image": ["12", 0],
                "seed": seed,
                "steps": steps,
                "cfg": 1.0,  # Flux uses FluxGuidance, not CFG
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": denoise,
            },
            "_meta": {"title": "KSampler"},
        },
        # ── Decode + save ──
        "14": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["13", 0], "vae": ["1", 2]},
            "_meta": {"title": "VAE Decode"},
        },
        "15": {
            "class_type": "SaveImage",
            "inputs": {"images": ["14", 0], "filename_prefix": "saar_identity"},
            "_meta": {"title": "Save"},
        },
    }

    if use_img2img:
        # Scale the reference to target size, VAE-encode it as the init latent.
        wf["16"] = {
            "class_type": "ImageScale",
            "inputs": {
                "image": ["7", 0],
                "upscale_method": "lanczos",
                "width": width,
                "height": height,
                "crop": "center",
            },
            "_meta": {"title": "Scale reference"},
        }
        wf["12"] = {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["16", 0], "vae": ["1", 2]},
            "_meta": {"title": "Encode reference → latent"},
        }
    else:
        wf["12"] = {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": width, "height": height, "batch_size": 1},
            "_meta": {"title": "Empty latent"},
        }

    return wf


# ---------------------------------------------------------------------------
# Submit / poll ComfyUI
# ---------------------------------------------------------------------------
def submit_workflow(workflow: dict, timeout: int = 300) -> dict:
    client_id = str(uuid.uuid4())
    resp = requests.post(
        f"{COMFY_API}/prompt",
        json={"prompt": workflow, "client_id": client_id},
        timeout=30,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"ComfyUI rejected workflow (HTTP {resp.status_code}): {resp.text[:600]}")
    prompt_id = resp.json()["prompt_id"]
    logger.info("Workflow submitted — prompt_id=%s", prompt_id)

    deadline = time.time() + timeout
    while time.time() < deadline:
        time.sleep(2)
        try:
            hist = requests.get(f"{COMFY_API}/history/{prompt_id}", timeout=10).json()
        except Exception:
            continue
        if prompt_id not in hist:
            continue
        entry = hist[prompt_id]
        status = entry.get("status", {})
        if status.get("status_str") == "error":
            raise RuntimeError(f"ComfyUI workflow error: {status.get('messages', [])}")
        if status.get("completed", False):
            logger.info("Workflow completed ✓")
            return entry.get("outputs", {})
    raise TimeoutError(f"Workflow {prompt_id} timed out after {timeout}s")


def find_output_image(outputs: dict) -> str | None:
    for _node_id, output in outputs.items():
        for item in output.get("images", []):
            filename = item.get("filename", "")
            if filename.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                subfolder = item.get("subfolder", "")
                path = os.path.join(OUTPUT_DIR, subfolder, filename)
                if os.path.isfile(path):
                    return path
    pngs = sorted(
        glob.glob(os.path.join(OUTPUT_DIR, "**/*.png"), recursive=True),
        key=os.path.getmtime,
        reverse=True,
    )
    return pngs[0] if pngs else None


# ---------------------------------------------------------------------------
# ArcFace identity verification (InsightFace)
# ---------------------------------------------------------------------------
def _get_face_app():
    global _FACE_APP
    if _FACE_APP is None:
        from insightface.app import FaceAnalysis

        name = os.environ.get("IDENTITY_VERIFY_MODEL", "antelopev2")
        # Reuse the same antelopev2 pack the PuLID node uses (baked into the image),
        # so we don't download a second copy at cold-start. FaceAnalysis looks in
        # <root>/models/<name>.
        root = os.environ.get("IDENTITY_INSIGHTFACE_ROOT", "/comfyui/models/insightface")
        app = FaceAnalysis(
            name=name,
            root=root,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        app.prepare(ctx_id=0, det_size=(640, 640))
        _FACE_APP = app
    return _FACE_APP


def _largest_face_embedding(image_bytes: bytes):
    from PIL import Image

    app = _get_face_app()
    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    arr = np.array(img)[:, :, ::-1]  # RGB → BGR for InsightFace
    faces = app.get(arr)
    if not faces:
        return None
    faces.sort(key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
    emb = faces[0].normed_embedding
    return emb


def cosine_similarity(a, b) -> float:
    if a is None or b is None:
        return -1.0
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1.0
    return float(np.dot(a, b) / denom)


# ---------------------------------------------------------------------------
# R2 upload
# ---------------------------------------------------------------------------
def upload_to_r2(filepath: str) -> str:
    endpoint_url = os.environ.get("R2_ENDPOINT_URL")
    access_key = os.environ.get("R2_ACCESS_KEY_ID")
    secret_key = os.environ.get("R2_SECRET_ACCESS_KEY")
    bucket = os.environ.get("R2_BUCKET_NAME", "saar-media")
    public_url = os.environ.get("R2_PUBLIC_URL", "").rstrip("/")

    if not all([endpoint_url, access_key, secret_key]):
        raise RuntimeError(
            "R2 credentials not configured. Set R2_ENDPOINT_URL, R2_ACCESS_KEY_ID, "
            "R2_SECRET_ACCESS_KEY, R2_PUBLIC_URL on the RunPod endpoint."
        )

    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="auto",
    )
    object_key = f"keyframes/{uuid.uuid4()}.png"
    s3.upload_file(filepath, bucket, object_key, ExtraArgs={"ContentType": "image/png"})
    url = f"{public_url}/{object_key}"
    logger.info("Uploaded to R2: %s", url)
    return url


# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------
def handler(job: dict) -> dict:
    inp = job["input"]

    prompt = inp.get("prompt", "a photo of the person")
    negative_prompt = inp.get(
        "negative_prompt",
        "blurry, low quality, deformed face, distorted, extra limbs, extra fingers, watermark, text",
    )
    identity_weight = float(inp.get("identity_weight", 0.9))
    start_at = float(inp.get("start_at", 0.0))
    end_at = float(inp.get("end_at", 1.0))
    strength = float(inp.get("strength", 0.0))
    steps = int(inp.get("steps", 28))
    guidance = float(inp.get("guidance_scale", 3.5))
    verify = bool(inp.get("verify", True))
    verify_threshold = float(inp.get("verify_threshold", 0.85))
    max_retries = int(inp.get("max_retries", 2))
    return_base64 = bool(inp.get("return_base64", False))

    seed = int(inp.get("seed", -1))
    if seed < 0:
        seed = random.randint(0, 2**32 - 1)

    width, height = resolve_dimensions(inp)
    mode = "img2img_id" if strength > 0 else "txt2img_id"

    logger.info(
        "Identity job — mode=%s size=%dx%d steps=%d guidance=%.1f id_weight=%.2f "
        "verify=%s threshold=%.2f prompt='%s…'",
        mode, width, height, steps, guidance, identity_weight,
        verify, verify_threshold, prompt[:70],
    )

    # 1. Resolve + stage the reference image.
    ref_bytes = fetch_reference_bytes(inp)
    reference_filename = save_reference_to_comfy_input(ref_bytes)

    ref_embedding = None
    if verify:
        try:
            ref_embedding = _largest_face_embedding(ref_bytes)
            if ref_embedding is None:
                logger.warning("No face detected in reference — verification disabled for this job")
                verify = False
        except Exception as exc:
            logger.warning("Reference embedding failed (%s) — verification disabled", exc)
            verify = False

    # 2. Generate, verify, retry on identity drift.
    best = {"similarity": -1.0, "path": None, "seed": seed}
    attempts = 1 + max(0, max_retries)
    last_image_path = None

    for attempt in range(attempts):
        attempt_seed = seed if attempt == 0 else random.randint(0, 2**32 - 1)
        workflow = build_pulid_flux_workflow(
            prompt=prompt,
            negative_prompt=negative_prompt,
            reference_filename=reference_filename,
            width=width,
            height=height,
            steps=steps,
            guidance=guidance,
            seed=attempt_seed,
            identity_weight=identity_weight,
            start_at=start_at,
            end_at=end_at,
            strength=strength,
        )
        outputs = submit_workflow(workflow, timeout=int(inp.get("timeout", 300)))
        image_path = find_output_image(outputs)
        if not image_path:
            raise RuntimeError("ComfyUI completed but produced no image")
        last_image_path = image_path

        if not verify:
            best = {"similarity": -1.0, "path": image_path, "seed": attempt_seed}
            break

        with open(image_path, "rb") as f:
            gen_bytes = f.read()
        try:
            gen_emb = _largest_face_embedding(gen_bytes)
            sim = cosine_similarity(ref_embedding, gen_emb)
        except Exception as exc:
            logger.warning("Verification embedding failed (%s) — accepting attempt", exc)
            sim = -1.0

        logger.info("Attempt %d/%d similarity=%.4f (seed=%d)", attempt + 1, attempts, sim, attempt_seed)
        if sim > best["similarity"]:
            best = {"similarity": sim, "path": image_path, "seed": attempt_seed}
        if sim >= verify_threshold:
            break

    final_path = best["path"] or last_image_path
    if not final_path:
        raise RuntimeError("No image produced after all attempts")

    # 3. Upload + respond.
    image_url = upload_to_r2(final_path)
    result = {
        "image_url": image_url,
        "identity_similarity": round(best["similarity"], 4) if best["similarity"] >= 0 else None,
        "seed_used": best["seed"],
        "retries": attempts - 1,
        "verified": bool(verify and best["similarity"] >= verify_threshold),
        "mode": mode,
        "status": "success",
    }
    if return_base64:
        with open(final_path, "rb") as f:
            result["image_base64"] = base64.b64encode(f.read()).decode("ascii")

    # Cleanup staged files (best-effort).
    for p in (final_path, os.path.join(COMFY_INPUT_DIR, reference_filename)):
        try:
            os.remove(p)
        except OSError:
            pass

    return result


if __name__ == "__main__":
    wait_for_comfyui(timeout=600)
    logger.info("Starting Saar Identity (PuLID-Flux) serverless handler …")
    runpod.serverless.start({"handler": handler})
