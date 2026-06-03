# svg-generator

FastAPI service that generates SVG icons from text prompts using Stable Diffusion and converts raster output to clean, optimized SVG.

## Requirements

- Linux (Ubuntu 22.04+ recommended)
- NVIDIA GPU — RTX 3050 8 GB VRAM or better
- CUDA 11.8+
- Python 3.10+
- Node.js 18+

## Install

```bash
# 1. System packages (Ubuntu/Debian)
sudo apt-get install -y libcairo2-dev libpango1.0-dev libgdk-pixbuf2.0-dev libffi-dev

# 2. Python deps
pip install -r requirements.txt

# 3. Node deps (SVGO)
npm install

# 4. Prefetch model (one time, ~4GB, no HF login needed)
python scripts/download_model.py

# 5. Create output directories
mkdir -p outputs/svg outputs/png outputs/metadata

# 6. Start the service
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## Endpoints

### GET /health

Check that the service and model are ready.

```bash
curl http://127.0.0.1:8000/health
```

### GET /profiles

List all available style profiles.

```bash
curl http://127.0.0.1:8000/profiles
```

### POST /generate-svg

Generate a single icon (flat style, 1 color).

```bash
curl -X POST http://127.0.0.1:8000/generate-svg \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "shopping cart",
    "style": "flat",
    "num_colors": 1
  }'
```

### POST /batch-generate-svg

Generate multiple icons in one request.

```bash
curl -X POST http://127.0.0.1:8000/batch-generate-svg \
  -H "Content-Type: application/json" \
  -d '{
    "icons": [
      {"prompt": "home", "style": "flat", "num_colors": 1},
      {"prompt": "settings gear", "style": "flat", "num_colors": 1},
      {"prompt": "envelope", "style": "flat", "num_colors": 1}
    ]
  }'
```

## Run Tests

```bash
python -m pytest tests/ -v
```

## Smoke Test

The service must be running before executing this script.

```bash
python scripts/test_generate.py
```

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `ICONGEN_SD_MODEL_ID` | `stable-diffusion-v1-5/stable-diffusion-v1-5` | HF model ID used to load the Stable Diffusion pipeline |
| `ICONGEN_SD_LOCAL_PATH` | _(empty)_ | Path to a local `.safetensors` file; when set, skips the HF download |
| `ICONGEN_ALLOWED_OUTPUT_ROOT` | `./outputs` | Sandbox root — all file writes are restricted to this directory |
| `ICONGEN_PROFILES_DIR` | `./profiles` | Directory containing profile JSON files that define style presets |
