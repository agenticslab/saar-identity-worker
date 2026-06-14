# Saar Identity Worker — PuLID-Flux (RunPod Serverless)

Dedicated image-to-image **identity-preserving** endpoint. Used **only** for jobs
that have a reference image (the `ref_identity` pipeline). Text-only jobs keep
using the existing Flux endpoint.

## Why this exists

Flux **Redux** (the old reference path) is a *style* adapter — it cannot preserve
a face while changing the scene. **PuLID-Flux** injects the actual face identity
(InsightFace embedding) into a fresh generation driven by the prompt, so you get:

- **face / identity preserved** (from the embedding, not from img2img)
- **scene, outfit, pose, lighting, background fully transformed** (from the prompt)

Example: café couple photo + "couple celebrating on a FIFA World Cup 2026 pitch"
→ same recognizable couple, brand-new stadium scene.

## Contract

`POST /run` (or `/runsync`) with:

```json
{
  "input": {
    "prompt": "couple celebrating on a FIFA World Cup 2026 pitch, floodlights, confetti, photorealistic",
    "negative_prompt": "blurry, deformed, extra fingers, watermark",
    "reference_image_url": "https://.../couple.jpg",
    "identity_weight": 0.9,
    "strength": 0.0,
    "steps": 28,
    "guidance_scale": 3.5,
    "aspect_ratio": "9:16",
    "seed": -1,
    "verify": true,
    "verify_threshold": 0.85,
    "max_retries": 2
  }
}
```

Returns:

```json
{
  "image_url": "https://.../keyframes/uuid.png",
  "identity_similarity": 0.91,
  "seed_used": 12345,
  "retries": 1,
  "verified": true,
  "mode": "txt2img_id",
  "status": "success"
}
```

- `strength: 0` → **txt2img + ID** (recommended; full scene change, face from embedding).
- `strength: 0.2–0.45` → **img2img + ID** (keeps more of the original composition).
- `verify: true` → after generation, ArcFace compares the output face to the
  reference; if cosine similarity `< verify_threshold` it retries with a new seed
  (up to `max_retries`) and returns the best attempt + its score.

## Models — baked into the image (NO network volume)

This worker is **fully self-contained**: the `Dockerfile` downloads every model at
build time into `/comfyui/models`, so the serverless endpoint needs **no network
volume** (matches the rest of your serverless setup).

| Baked path | File | Source (non-gated) |
|---|---|---|
| `models/checkpoints/` | `flux1-dev-fp8.safetensors` (all-in-one: UNet+CLIP+T5+VAE) | `Comfy-Org/flux1-dev` |
| `models/pulid/` | `pulid_flux_v0.9.1.safetensors` | `guozinan/PuLID` |
| `models/insightface/models/antelopev2/` | `*.onnx` (det + recognition) | deepinsight/insightface v0.7 release |

EVA-CLIP (EVA02-CLIP-L-14-336) is fetched by the PuLID node on first cold start and
cached under `HF_HOME` (baked into the image). Filenames are overridable via env
vars (`IDENTITY_FLUX_CKPT`, `IDENTITY_PULID_FILE`) — see `src/handler.py`.

> Using the **all-in-one fp8 checkpoint** (loaded via `CheckpointLoaderSimple`)
> means one non-gated download and matches your existing Saar Flux worker. No
> Hugging Face token or FLUX.1-dev license gate required.

## Build & deploy (serverless, no volume)

The image is large (~18–20 GB — Flux fp8 + PuLID + InsightFace baked in). That's the
trade-off for not using a network volume; RunPod FlashBoot caches it after the first
pull.

```bash
docker build -t <registry>/saar-identity-worker:latest runpod-identity-worker/
docker push <registry>/saar-identity-worker:latest
```

Or use the helper (runs build + push from the worker dir):

```bash
# bash / Linux / macOS / WSL
./build_and_push.sh docker.io/youruser/saar-identity-worker:latest
```
```powershell
# Windows PowerShell
.\build_and_push.ps1 -Image "docker.io/youruser/saar-identity-worker:latest"
```

On RunPod → Serverless → New Endpoint:
- Container image: `<registry>/saar-identity-worker:latest`
- **No network volume** — models are inside the image
- GPU: 24 GB+ (A5000/4090) for fp8; 48 GB (A6000/A100) for headroom
- Env vars: `R2_ENDPOINT_URL`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`,
  `R2_BUCKET_NAME`, `R2_PUBLIC_URL` (same R2 bucket the rest of Saar uses)

Then set `RUNPOD_IDENTITY_ENDPOINT_ID=<new endpoint id>` in the backend `.env`.
The backend auto-routes `ref_identity` jobs here; if unset, it falls back to the
old Redux path (no breakage).

### Alternative: deploy via RunPod Hub (pre-filled config)

This worker ships a RunPod Hub manifest in [`.runpod/`](.runpod/):
- `hub.json` — endpoint config: GPU set (24–80 GB), container disk, and all env
  vars (R2_* + optional model-filename overrides) as prompted inputs.
- `tests.json` — a smoke test RunPod runs on build to validate the image.

Steps:
1. Push the **contents of `runpod-identity-worker/` as the root of a GitHub repo**
   (the `.runpod/` folder and `Dockerfile` must sit at the repo root).
2. RunPod → **Hub** → **Add your repo** (or Serverless → New Endpoint → *Import
   from GitHub*). RunPod reads `.runpod/hub.json` and pre-fills GPU + env config.
3. Fill in the R2 secrets when prompted, deploy, then copy the endpoint id into
   `RUNPOD_IDENTITY_ENDPOINT_ID`.

The GPU options and env inputs you see in the RunPod UI come straight from
`.runpod/hub.json` — edit that file to change them.

## Tuning

| Knob | Effect |
|---|---|
| `identity_weight` ↑ (0.9→1.0) | Stronger face lock, less prompt freedom |
| `identity_weight` ↓ (0.7) | More prompt freedom, looser identity |
| `start_at` / `end_at` | Apply ID over a sub-range of steps; `end_at` < 1 frees late detail |
| `strength` 0 → 0.4 | 0 = new scene; higher = keep original composition |
| `guidance_scale` | Flux prompt adherence (3.0–4.0 typical) |
| `verify_threshold` | Min ArcFace cosine to accept (0.85 default) |
