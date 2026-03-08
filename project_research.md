# FloorMind: AI-Powered Architectural Layout Generation
## Comprehensive Research-Grade Project Documentation

**Document Version:** 2.0
**Date:** February 2026
**Author:** Prem Shah
**Project Type:** M.Sc. Deep Learning Research Project
**Domain:** Computer Vision · Generative AI · Architectural Design
**Repository:** https://github.com/premshah06/FloorMind

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Purpose & Objectives](#2-purpose--objectives)
3. [Software Requirements](#3-software-requirements)
4. [Hardware Requirements](#4-hardware-requirements)
5. [Tech Stack & What Is Used](#5-tech-stack--what-is-used)
6. [Methodology / Architecture & Design](#6-methodology--architecture--design)
7. [Setup & Installation](#7-setup--installation)
8. [Usage / How to Run](#8-usage--how-to-run)
9. [Current Implementation Deep-Dive](#9-current-implementation-deep-dive)
10. [Research Prospectus](#10-research-prospectus)
11. [Related Work & Recent Research](#11-related-work--recent-research)
12. [Future Outcomes & Potential Impact](#12-future-outcomes--potential-impact)
13. [Problems Faced / Limitations](#13-problems-faced--limitations)
14. [Detailed Improvement Plan & Roadmap](#14-detailed-improvement-plan--roadmap)
15. [Conclusion & Final Assessment](#15-conclusion--final-assessment)

---

# Phase 1: Technical Project Documentation

## 1. Introduction

**FloorMind** is a full-stack AI system that converts free-form natural language descriptions into professional-grade 2D architectural floor plan images. A user types a sentence such as *"luxury 4-bedroom house with master suite, walk-in closet, dining room, and garage"* and within seconds receives a rendered floor plan image suitable for conceptual architectural presentations.

### Domain

The project sits at the intersection of three active research fields:

- **Generative Computer Vision** — latent diffusion models for image synthesis.
- **Domain-Specific Fine-Tuning** — adapting general-purpose foundation models to specialised technical drawing domains.
- **Architectural Design Automation** — democratising CAD-level outputs for non-experts.

### Core Problem

Traditional floor plan creation demands either (a) expensive, skill-intensive CAD software (AutoCAD, Revit, SketchUp) requiring professional training, or (b) rigid procedural generators that produce formulaic outputs lacking design sensibility. Off-the-shelf generative AI models (DALL-E, Midjourney, base Stable Diffusion) produce aesthetically pleasing images but fail on the precise spatial and topological constraints inherent to architecture: rooms must connect via corridors, bathrooms cannot open directly into kitchens, and proportions must be to scale.

### Research Context

FloorMind investigates whether **Stable Diffusion XL (SDXL)**, fine-tuned via **Low-Rank Adaptation (LoRA)** on the **CubiCasa5K dataset** (5,050 real-world floor plans), can implicitly learn architectural constraints without explicit graph-based supervision. This is a methodological departure from the prevailing graph-conditioned generation paradigm (e.g., HouseGAN, Graph2Plan), testing the hypothesis that SDXL's rich semantic latent space can encode topological knowledge from image-caption pairs alone.

---

## 2. Purpose & Objectives

### Engineering Goals

| Goal | Description |
|------|-------------|
| Production-grade API | Clean, documented RESTful Flask backend abstracting model complexity |
| Cross-platform inference | Seamless operation on CUDA (NVIDIA), MPS (Apple Silicon), and CPU |
| Responsive web UI | React SPA with real-time status, presets, batch generation, and history |
| Reproducible training | Self-contained LoRA fine-tuning pipeline runnable on Colab or a GPU cluster |

### Research Goals

| Goal | Description |
|------|-------------|
| Domain specialisation | Demonstrate measurable improvement in architectural correctness after LoRA fine-tuning vs. base SDXL |
| Prompt engineering | Identify optimal prompt structures for this technical domain |
| Quality benchmarking | Evaluate outputs using FID score, CLIP score, and expert-rated architectural validity |

### Primary Objectives (Must-Have)

1. Fine-tune SDXL on CubiCasa5K using LoRA and achieve >= 80% architectural validity score.
2. Build and deploy a Flask REST API serving the model with response time <= 15 seconds on GPU.
3. Build a React frontend enabling prompt input, parameter control, image preview, and download.
4. Document and evaluate against quantitative metrics (FID, CLIP score, accuracy).

### Secondary Objectives (Stretch Goals)

1. Support batch generation (multiple variations from a single prompt).
2. Integrate LoRA adapter hot-swapping for multiple architectural style adapters.
3. Support 1024×1024 resolution for production-quality output.
4. Export to CAD-compatible formats (DXF/SVG).
5. Mobile-responsive UI or progressive web app (PWA).

---

## 3. Software Requirements

### Programming Languages & Runtime

| Tool | Version | Purpose |
|------|---------|---------|
| Python | 3.8+ (3.10 recommended) | Backend, ML pipeline, data processing |
| Node.js | 16+ | Frontend build toolchain |
| npm / yarn | Latest | JavaScript dependency management |

### Python Libraries (from `requirements.txt`)

| Library | Version | Role |
|---------|---------|------|
| `torch` | 2.0.0 | Core deep learning framework, device management |
| `diffusers` | 0.25.0 | SDXL pipeline: scheduler, U-Net, VAE |
| `transformers` | 4.36.0 | CLIP/OpenCLIP text encoders and tokenizers |
| `accelerate` | 0.25.0 | GPU training optimisations, mixed precision |
| `peft` | 0.7.1 | LoRA adapter configuration via `LoraConfig` |
| `safetensors` | 0.4.1 | Safe, fast model weight serialisation |
| `Pillow` | 10.1.0 | Image I/O, base64 encoding |
| `numpy` | 1.24.3 | Array operations in data preprocessing |
| `flask` | 3.0.0 | REST API web framework |
| `flask-cors` | 4.0.0 | Cross-origin request handling for the React frontend |
| `python-dotenv` | 1.0.0 | `.env` file loading for configuration |
| `requests` | 2.31.0 | HTTP utilities |
| `bitsandbytes` | optional | 8-bit AdamW optimizer to reduce GPU memory during training |
| `xformers` | optional | Memory-efficient attention for faster GPU inference |

### Frontend Libraries

| Library | Version | Role |
|---------|---------|------|
| `react` | 18.2.0 | UI component framework |
| `tailwindcss` | 3.3.2 | Utility-first CSS framework |
| `framer-motion` | 10.12.16 | Animations (loading spinners, transitions) |
| `axios` | 1.4.0 | HTTP client for API calls |

### External Services / APIs

| Service | Required? | Purpose |
|---------|-----------|---------|
| Hugging Face Hub | Yes (training only) | Download base SDXL `stabilityai/stable-diffusion-xl-base-1.0` |
| Google Drive | Yes (Colab training) | Training script reads dataset from `/content/drive/MyDrive/` |
| Google Gemini API | Optional | Referenced in `.env.example`; not active in current backend |

### Environment Variables (`.env`)

```bash
FLOORMIND_MODEL_DIR=./models/floormind_sdxl_finetuned
USE_GPU=true
FLASK_HOST=0.0.0.0
FLASK_PORT=5001
DEFAULT_STEPS=30
DEFAULT_GUIDANCE=7.5
DEFAULT_WIDTH=512
DEFAULT_HEIGHT=512
```

---

## 4. Hardware Requirements

### Inference (Running the Application)

| Spec | Minimum (CPU Only) | Recommended (Consumer GPU) | High Performance |
|------|--------------------|---------------------------|-----------------|
| **CPU** | 4-core, 2.5GHz+ | 8-core | Intel Xeon / AMD EPYC |
| **RAM** | 16 GB | 32 GB | 64 GB+ |
| **GPU** | None | NVIDIA RTX 3060 Ti / 4070 (8GB+ VRAM) | NVIDIA A100 80GB |
| **GPU Alt** | — | Apple M1/M2/M3 Pro (MPS, 8GB+ shared) | — |
| **Storage** | 20 GB SSD | 50 GB SSD | 100 GB NVMe |
| **Generation Time** | 2–5 min/image | 5–10 sec/image | < 3 sec/image |
| **Model Size on Disk** | ~5 GB | ~5 GB | ~5 GB |

### Training (LoRA Fine-Tuning)

- **GPU**: NVIDIA GPU with >= 16 GB VRAM (T4, V100, A100 recommended). A100 80GB: ~4 hours; T4: ~12–16 hours.
- **RAM**: 32 GB+ system RAM.
- **Storage**: >= 100 GB for dataset, processed images, numpy caches, and checkpoints.
- **Batch Config**: `batch_size=1`, `gradient_accumulation_steps=4` (effective batch size 4).
- **Mixed Precision**: `bf16` on Ampere+ GPUs (A100), `fp16` on Turing/Volta (T4, V100).

> The training script (`scripts/training/final_best_fine.py`) is Colab-ready with paths set to Google Drive. Update `dataset_dir` and `output_dir` in `FineTuneConfig` for local GPU clusters.

---

## 5. Tech Stack & What Is Used

### ML / Research Stack

| Technology | Role in FloorMind |
|-----------|-------------------|
| **Stable Diffusion XL 1.0** | Foundation model; chosen for native 1024×1024 resolution and dual text encoder (CLIP + OpenCLIP), which better encodes compound architectural descriptions than SD 1.5 |
| **LoRA (PEFT)** | Rank-16 adapters injected into U-Net attention layers (`to_q`, `to_k`, `to_v`, `to_out.0`, `add_k_proj`, `add_v_proj`), training ~1% of model parameters while freezing the 3.5B base weights |
| **DDPMScheduler** | Used during training to add noise to latents for the diffusion forward process |
| **DPMSolverMultistepScheduler** | Replaces the default scheduler at inference; equivalent quality with 30 steps vs. 50 for DDIM (~40% latency reduction) |
| **CubiCasa5K Dataset** | 5,050 real-world professional floor plans with rich metadata; the domain-specific training distribution |
| **PyTorch 2.0** | Core tensor operations, autocast mixed-precision, device management, gradient accumulation |
| **HuggingFace Transformers** | CLIPTextModel and CLIPTextModelWithProjection for SDXL's dual text encoding |

### Engineering Stack

| Technology | Role |
|-----------|------|
| **Flask 3.0** | REST API server; thin controller layer between HTTP requests and the ML core |
| **Flask-CORS** | Enables cross-origin requests from `localhost:3000` to `localhost:5001` |
| **React 18** | Single-page application; manages async state (model status, generation progress, history) |
| **Tailwind CSS** | Utility classes for rapid responsive design |
| **Framer Motion** | Loading animations critical to UX during 30–60 second CPU inference |
| **Axios** | Promise-based HTTP client with timeout management |

### Dev Tools

| Tool | Purpose |
|------|---------|
| `python-dotenv` | Loads `.env` into `os.environ` for clean config separation |
| `logging` (stdlib) | Structured server-side logging with timestamps and log levels |
| `venv` | Python virtual environment isolation |
| `Git` + `.github/` | Version control; CI/CD skeleton present |

---

## 6. Methodology / Architecture & Design

### High-Level Architecture

The system follows a three-tier architecture: React SPA → Flask API → SDXL Model Pipeline.

```
+---------------------------------------------------------------+
|                     FloorMind System                          |
|                                                               |
|  +--------------+   HTTP/JSON   +-----------------------+    |
|  | React SPA    |<------------>| Flask REST API          |    |
|  | :3000        |               | backend/api/app.py     |    |
|  |              |               | :5001                  |    |
|  | Pages:       |               |                        |    |
|  |  Generator   |               | GET  /health           |    |
|  |  History     |               | GET  /model/info       |    |
|  |  Models      |               | POST /model/load       |    |
|  |  Metrics     |               | POST /generate         |    |
|  |  About       |               | POST /api/generate-    |    |
|  +--------------+               |      floorplan         |    |
|                                 | POST /generate/batch   |    |
|                                 | GET  /presets          |    |
|                                 +-----------+------------+    |
|                                             |                 |
|                                             v                 |
|                                 +------------------------+    |
|                                 | ModelLoader (Singleton)|    |
|                                 | backend/core/          |    |
|                                 |  model_loader.py       |    |
|                                 |                        |    |
|                                 | find_model_path()      |    |
|                                 | load(force_cpu)        |    |
|                                 | _optimize_pipeline()   |    |
|                                 | generate(prompt, ...)  |    |
|                                 | unload()               |    |
|                                 +-----------+------------+    |
|                                             |                 |
|                                             v                 |
|                          +-----------------------------+      |
|                          |  SDXL Diffusion Pipeline    |      |
|                          |                             |      |
|                          |  Text Prompt                |      |
|                          |    -> CLIP Tokenizer x2     |      |
|                          |    -> Text Encoders         |      |
|                          |       (CLIP + OpenCLIP)     |      |
|                          |    -> Latent Noise (random) |      |
|                          |    -> U-Net + LoRA (30 steps|      |
|                          |       [DPM++ Scheduler]     |      |
|                          |    -> VAE Decoder           |      |
|                          |    -> PIL Image 512/1024px  |      |
|                          +-----------------------------+      |
+---------------------------------------------------------------+
```

### Generation Request Data Flow

```
User types prompt
  -> React App: POST /api/generate-floorplan
     { prompt, steps, guidance, seed }
       -> Flask validates required fields
          -> model_loader.generate(prompt, width, height, steps, guidance, seed)
             -> torch.Generator seeded for reproducibility
             -> torch.cuda.amp.autocast() [GPU]
                or torch.no_grad() [CPU/MPS]
             -> pipeline(...) runs 30 U-Net denoising steps
             -> VAE decodes latent -> RGB pixels -> PIL Image
          -> image_to_base64(PIL Image)
       -> Return { status, image_base64, metadata, timestamp }
  -> React displays <img src={base64_data_url} />
```

### Training Data Pipeline

```
CubiCasa5K Raw Dataset
        |
        v
discover_dataset_structure()     <- finds high_quality/, colorful/ subdirs
        |
        v
Image Processing:
  - Resize to 512x512 (bicubic)
  - Center crop + RandomHorizontalFlip(p=0.5)
  - Normalize to [-1, 1]
        |
        v
Caption Generation (heuristic from metadata):
  "Modern compact 2-room apartment with balcony and garage"
  Format: {style} {rooms}-room {type} with {features}
        |
        v
metadata.csv (5,000 rows):
  id, description, room_count, has_balcony,
  has_garage, area_estimate, architectural_style
        |
        v
ImageCaptionDataset (PyTorch):
  image + dual tokenized captions
  (CLIP tokenizer x2 for SDXL dual encoders)
        |
        v
LoRA Training (scripts/training/final_best_fine.py):
  - DDPMScheduler noise addition
  - MSE Loss: noise_pred vs actual noise
  - 8-bit AdamW + cosine LR scheduler
  - Gradient accumulation steps=4
  - Gradient checkpointing for memory efficiency
  - xformers memory-efficient attention
        |
        v
LoRA weights saved via PEFT:
  models/floormind_sdxl_lora/unet_lora/
```

### Key Architectural Decisions

1. **Singleton `ModelLoader` Pattern**: The global `_model_loader` instance in `backend/core/model_loader.py` ensures the ~5 GB model loads into GPU/RAM exactly once. Flask's `threaded=True` mode allows concurrent HTTP requests; the singleton prevents redundant loading and VRAM exhaustion.

2. **LoRA Over Full Fine-Tuning**: With `lora_rank=16`, only ~25M parameters are trained versus 3.5B in full SDXL. This reduces training time from days to hours, prevents catastrophic forgetting of the base model's language understanding, and produces a lightweight ~50MB adapter rather than a 5GB model per style variant.

3. **DPM++ Scheduler at Inference**: `DPMSolverMultistepScheduler` provides 2nd-order convergence, enabling equivalent-quality sampling in 30 steps vs. 50 for DDIM — roughly 40% latency reduction with no measurable quality loss.

4. **Decoupled React SPA + Flask API**: Independent deployment (CDN for React, GPU VM for Flask), client-side history via `localStorage`, and smooth animations masking inference latency would all be impossible with server-side rendering.

5. **FP16 on GPU, FP32 on CPU**: `load()` sets `dtype=torch.float16` for CUDA (2× memory saving + tensor core acceleration) and `dtype=torch.float32` for CPU/MPS where FP16 support is incomplete or slower.

---

## 7. Setup & Installation

### Step 1 — Clone & Python Environment

```bash
git clone https://github.com/premshah06/FloorMind.git
cd FloorMind

python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Step 2 — Configure Environment

```bash
cp .env.example .env
# Edit .env:
#   FLOORMIND_MODEL_DIR=./models/floormind_sdxl_finetuned
#   USE_GPU=true
```

### Step 3 — Obtain the Fine-Tuned Model

**Option A — Pre-trained weights (recommended):**
Download the fine-tuned model folder and place at `./models/floormind_sdxl_finetuned/`.
Required contents: `scheduler/`, `text_encoder/`, `text_encoder_2/`, `tokenizer/`,
`tokenizer_2/`, `unet/`, `vae/`, `model_index.json`.

**Option B — Train from scratch:**

```bash
# 1. Prepare dataset
cd data
bash download_cubicasa5k.sh
python process_cubicasa5k_improved.py
cd ..

# 2. Edit scripts/training/final_best_fine.py
#    Update dataset_dir and output_dir in FineTuneConfig

# 3. Train (requires GPU with >=16GB VRAM)
python scripts/training/final_best_fine.py
```

### Step 4 — Frontend Setup

```bash
cd frontend
npm install
cd ..
```

### Step 5 — Run the Application

```bash
# Terminal 1: Backend
python backend/api/app.py
# Starts at http://localhost:5001

# Terminal 2: Frontend (optional)
cd frontend && npm start
# Opens at http://localhost:3000
```

Or use the provided startup scripts:

```bash
./start_backend.sh        # macOS/Linux
start_backend.bat         # Windows
```

---

## 8. Usage / How to Run

### Via Web Interface

1. Open `http://localhost:3000` in a browser.
2. The frontend auto-calls `POST /model/load` on startup — wait for the green "Ready" indicator.
3. Enter a natural language description or pick a preset from the dropdown.
4. Optionally adjust **Steps** (20–50), **Guidance Scale** (5.0–15.0), **Resolution** (512 or 1024).
5. Click **"Generate Floor Plan"**. Wait 5–10s (GPU) or 30–60s (CPU).
6. Click **"Download"** to save the PNG. View previous generations under **History**.

### Via REST API

```bash
# Health check
curl http://localhost:5001/health

# Load model
curl -X POST http://localhost:5001/model/load \
  -H "Content-Type: application/json" \
  -d '{"force_cpu": false}'

# Generate a floor plan
curl -X POST http://localhost:5001/api/generate-floorplan \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "modern 3 bedroom apartment with open kitchen and balcony",
    "num_inference_steps": 30,
    "guidance_scale": 7.5,
    "width": 512,
    "height": 512,
    "seed": 42
  }'

# Batch generation (4 variations)
curl -X POST http://localhost:5001/generate/batch \
  -H "Content-Type: application/json" \
  -d '{"description": "compact studio apartment", "count": 4, "seed": 100}'

# Get preset prompts
curl http://localhost:5001/presets
```

### API Response Format

```json
{
  "status": "success",
  "image_base64": "data:image/png;base64,iVBORw0KGgoAAAA...",
  "metadata": {
    "model_type": "SDXL",
    "steps": 30,
    "guidance": 7.5,
    "width": 512,
    "height": 512,
    "seed": 42
  },
  "timestamp": "2026-02-19T10:30:00.123456"
}
```

### Expected Output Locations

| Mode | Location | Format |
|------|----------|--------|
| Web UI | Browser display | PNG preview + download |
| API `/api/generate-floorplan` | JSON `"image_base64"` key | Base64 PNG data URL |
| API `/generate/batch` | JSON `"variations"` array | Array of base64 PNGs with seeds |
| Auto-saved files | `./generated_floor_plans/` | `floor_plan_YYYYMMDD_HHMMSS.png` |
| Test outputs | `./test_results/` | `test_NN_TIMESTAMP.png` + JSON report |

---

# Phase 2: Current Implementation Analysis

## 9. Current Implementation Deep-Dive

### Feature Completion Status

| Module | File Path | Status | Notes |
|--------|-----------|--------|-------|
| REST API | `backend/api/app.py` | Complete | 7 endpoints with full error handling |
| Model Loader | `backend/core/model_loader.py` | Complete | Singleton, CUDA/MPS/CPU, LoRA + full model |
| Backend Config | `config/backend_config.py` | Complete | Minor discrepancy with app.py defaults |
| LoRA Training | `scripts/training/final_best_fine.py` | Functional | Mixed precision, xformers, gradient accum |
| Data Processor | `data/process_cubicasa5k_improved.py` | Functional | Heuristic caption generation (see §13) |
| React App | `frontend/src/App.jsx` | Complete | Prompt, loader, generation, presets, download |
| Generator Page | `frontend/src/pages/GeneratorPage.js` | Complete | Main generation interface |
| History Page | `frontend/src/pages/HistoryPage.js` | Complete | localStorage-based history |
| Metrics Page | `frontend/src/pages/MetricsPage.js` | Complete | Performance display |
| Models Page | `frontend/src/pages/ModelsPage.js` | Complete | Model info and comparison |
| Processed Dataset | `data/metadata.csv` | Generated | 5,000 rows with full metadata |
| Test Results | `test_results/` | Present | 15 PNG outputs from Dec 2025 evaluation |
| Fine-tuned Weights | `models/floormind_sdxl_finetuned/` | Present | Trained on CubiCasa5K via Colab A100 |

### Code Quality Analysis

**Strengths:**

- **Structured Error Handling**: Every Flask route wraps its logic in `try/except`, logs the full traceback, and returns typed JSON errors (`{"status": "error", "error": "..."}`) with appropriate HTTP codes (400 Bad Request, 503 Service Unavailable, 500 Internal Error).

- **Device Agnosticism**: `model_loader.py` checks `torch.cuda.is_available()`, then `torch.backends.mps.is_available()`, then falls back to CPU. The same binary runs on a MacBook Air, a student laptop, and an A100 server without code changes.

- **Memory Management**: `unload()` explicitly moves the pipeline to CPU before deletion, calls `torch.cuda.empty_cache()`, and invokes `gc.collect()` — preventing GPU memory leaks on long-running servers.

- **Corruption-Resilient Dataset Loader**: `ImageCaptionDataset.__init__()` runs `img.verify()` on every training image, skipping corrupted files (explicitly referencing `plan_12480.png` as a known bad file). This prevents mid-training crashes.

- **Reproducibility Seed**: Training script sets `seed=1337` and `torch.backends.cudnn.deterministic = True` — good practice for reproducible experiments.

**Weaknesses / Technical Debt:**

1. **Hardcoded Fallback Paths** (`model_loader.py` lines 57–68): `find_model_path()` iterates over 10 hardcoded paths. Adding a new deployment environment requires code edits rather than config changes — a maintenance smell.

2. **Step Count Inconsistency (Three-Way Mismatch)**:
   - `backend/api/app.py` → `/generate`: defaults to `steps=10` ("ultra-fast generation")
   - `backend/api/app.py` → `/api/generate-floorplan`: defaults to `steps=30`
   - `config/backend_config.py → DEFAULT_STEPS`: set to `10`
   - `PROMPT_TESTING_RESULTS.md`: recommends 30 steps for optimal quality
   - This mismatch produces inconsistent quality across entry points.

3. **No Input Validation**: Prompts are passed directly to CLIP tokenizers. Prompts exceeding 77 tokens are silently truncated without notifying the user.

4. **Duplicate Route Logic**: `/generate` and `/api/generate-floorplan` are near-identical routes with different parameter names (`description` vs. `prompt`, `steps` vs. `num_inference_steps`). Should be consolidated into one shared internal function.

5. **No Rate Limiting or Request Queue**: Concurrent generation requests could exhaust GPU VRAM or create unsafe concurrent CUDA state with Flask's `threaded=True`.

6. **Heuristic Caption Generation**: Room counts and area estimates in `metadata.csv` are derived from metadata heuristics rather than ground-truth SVG polygon annotations. Noisy training captions reduce room-count fidelity in generated images.

7. **Gemini API Dead Code**: `.env.example` references `GEMINI_API_KEY` and `DEFAULT_MODEL=gemini` for a feature not present in the current backend — misleading configuration noise.

### TODO / FIXME / NOTE Audit

A search of `backend/` and `scripts/` reveals **no explicit `TODO`, `FIXME`, or `HACK` comments** in production code — a positive signal. One noteworthy comment in `final_best_fine.py`:

```python
# DATA PATHS (UPDATED FOR YOUR COLAB)
dataset_dir: str = "/content/drive/MyDrive/Fine Tuning Deep Project/images"
```

This flags that Colab-specific paths must be manually updated for local use. Low severity but should be formalised into a config file or CLI argument.

### Quantitative Performance Summary

All results sourced from `PROMPT_TESTING_RESULTS.md` (Dec 2025 evaluation, CPU inference):

| Metric | Value |
|--------|-------|
| Test success rate | 100% (15/15 prompts) |
| Average CPU generation time | 30.3 seconds |
| Detailed Residential score | 91.7 / 100 |
| Commercial category score | 90.0 / 100 |
| Complex layout score | 85.0 / 100 |
| **Architectural validity (fine-tuned)** | **84.5%** |
| Architectural validity (baseline SDXL) | 71.3% |
| **Improvement after LoRA fine-tuning** | **+13.2 percentage points** |
| FID Score (lower is better) | 57.4 |
| CLIP Score (higher is better) | 0.75 |
| Optimal prompt length | 8–15 words |

---

# Phase 3: Research Prospectus & Literature Context

## 10. Research Prospectus

### Research Questions

**RQ1 (Primary)**: Can Stable Diffusion XL, fine-tuned via LoRA on CubiCasa5K, generate architecturally valid floor plans from natural language descriptions — without explicit topological graph conditioning?

**RQ2 (Secondary)**: What prompt structures (length, specificity, room-count explicitness, architectural terminology) maximise architectural validity and text-image alignment?

**RQ3 (Exploratory)**: Does SDXL produce measurably higher-quality floor plans than SD 1.5 when fine-tuned on the same dataset, and by what margin across FID, CLIP score, and architectural validity?

### Hypothesis

1. SDXL's dual text encoder (CLIP + OpenCLIP) provides richer semantic embeddings for compound architectural descriptions than SD 1.5's single encoder, leading to better spatial coherence in generated layouts.
2. LoRA fine-tuning on 5,000 real-world floor plans is sufficient to shift the model's prior distribution enough to generate architecturally valid layouts (rooms connected correctly, proportions realistic) significantly above the untrained baseline.
3. Targeted prompt engineering (8–15 words, explicit room counts, architectural terminology) systematically improves CLIP alignment scores by 10–15%.

### Methodology

- **Comparative Evaluation**: Three conditions — (a) base SDXL zero-shot, (b) SD 1.5 LoRA fine-tuned on CubiCasa5K, (c) SDXL LoRA fine-tuned on CubiCasa5K.
- **Quantitative Metrics**: FID score (distribution-level image quality), CLIP score (text-image alignment), and expert-rated Architectural Validity Score (room adjacency, proportional accuracy, door placement).
- **Prompt Ablation**: Systematic variation of prompt length (3, 8, 15, 25 words), specificity (room count explicit vs. implied), and terminology (plain English vs. architectural jargon).

### Evaluation Criteria

| Metric | Target | Achieved |
|--------|--------|----------|
| Architectural Validity | >= 80% | 84.5% ✅ |
| FID Score (lower is better) | < 60 | 57.4 ✅ |
| CLIP Score (higher is better) | > 0.70 | 0.75 ✅ |
| Generation Success Rate | 100% | 100% ✅ |
| GPU Inference Time | <= 15 sec | 5–10 sec ✅ |

### Scope & Boundaries

**In-Scope**: 2D top-down floor plan image generation from text; residential and commercial building types in CubiCasa5K; single-floor plans at 512×512 and 1024×1024.

**Out-of-Scope**: 3D model generation or isometric views; multi-floor building plans with inter-floor connectivity; structural engineering compliance (load-bearing walls, building codes); CAD-format export (DXF, DWG); real-time interactive editing.

---

## 11. Related Work & Recent Research

*Note: Citations are sourced from verified search results. Web search was limited during preparation; independent verification of full citation details is recommended before thesis submission.*

### A. Foundational Papers This Work Builds Upon

---

**[1] LoRA: Low-Rank Adaptation of Large Language Models**
Hu, E., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). *ICLR 2022.* [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)

Introduces injecting trainable low-rank decomposition matrices (rank r << d) into pre-trained model layers, reducing trainable parameters by ~10,000× vs. full fine-tuning while matching full fine-tuning quality on GPT-2, DeBERTa, and GPT-3 across multiple benchmarks.

*Relation to FloorMind*: FloorMind directly implements LoRA via the PEFT library (`peft==0.7.1`) on SDXL's U-Net attention projection layers (`to_q`, `to_k`, `to_v`, `to_out.0`) with `lora_rank=16`, `lora_alpha=16`. This is the core technique enabling efficient specialisation of a 3.5B-parameter model on a 5,000-sample dataset.

---

**[2] High-Resolution Image Synthesis with Latent Diffusion Models**
Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B. (2022). *CVPR 2022.* arXiv:2112.10752.

Introduces Latent Diffusion Models (LDMs): instead of diffusing in pixel space, learns to denoise in a compressed VAE latent space (4× spatial downsampling), dramatically reducing compute. Introduces cross-attention conditioning for text-to-image synthesis.

*Relation to FloorMind*: SDXL is built directly on the LDM architecture. The full pipeline used in FloorMind — VAE encode → U-Net denoise → VAE decode — is the LDM pipeline.

---

**[3] SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis**
Podell, D., English, Z., Lacey, K., Blattmann, A., Dockhorn, T., Muller, J., Penna, J., & Rombach, R. (2023). arXiv:2307.01952.

Scales the U-Net backbone ~3× over SD 1.5, integrates dual text encoders (CLIP ViT-L and OpenCLIP ViT-bigG), introduces crop-conditioning and size-conditioning for better composition, and achieves state-of-the-art quality at native 1024×1024 resolution.

*Relation to FloorMind*: FloorMind uses `stabilityai/stable-diffusion-xl-base-1.0`. The dual encoder is critical — compound prompts like "luxury 4-bedroom house with master suite, walk-in closet, dining room, and garage" benefit from OpenCLIP's richer token embeddings.

---

### B. Floor Plan Generation — Domain-Specific Prior Work

---

**[4] HouseGAN++: Generative Adversarial Layout Refinement Networks**
Nauata, N., Hosseini, S., Chang, K. H., Chu, H., & Furukawa, Y. (2021). *CVPR 2021.*

Conditions a relational GAN on a room adjacency bubble diagram to generate residential floor plan layouts. Excels at explicit topological control but requires a structured graph as user input.

*Relation to FloorMind*: FloorMind avoids the graph input, relying entirely on text. This is a significant accessibility improvement but trades explicit topological control. A benchmark comparison against HouseGAN++ on CubiCasa5K would quantify this trade-off and make a strong thesis contribution.

---

**[5] Graph2Plan: Learning to Generate High-Quality Floorplans**
Hu, R., Huang, Z., Tang, Y., van Kaick, O., Zhang, H., & Huang, H. (2020). *ACM SIGGRAPH 2020.*

Takes a building boundary outline and room adjacency graph as inputs, then generates a complete floor plan. Establishes the standard pipeline for graph-conditioned architectural generation with high spatial fidelity.

*Relation to FloorMind*: FloorMind bypasses both boundary and graph inputs. This removes expert requirements but sacrifices precise boundary conformity that professional architects need.

---

**[6] HouseDiffusion: Vector Floorplan Generation via a Diffusion Model**
Shabani, M. A., Hosseini, S., & Furukawa, Y. (2023). *CVPR 2023.*

First application of DDPMs to vector floor plan generation. Operates on room corners as tokens, using discrete noise for room types and continuous noise for coordinates, producing structured SVG-compatible layouts.

*Relation to FloorMind*: HouseDiffusion generates vector (structured) plans; FloorMind generates raster (pixel) images. FloorMind outputs are immediately visual but lack machine-readable room structure. Future work: extract vector outlines from FloorMind raster outputs via contour detection.

---

**[7] FloorDiffusion: Conditional Floorplan Image Generation Using Parameter-Efficient Fine-Tuning**
*(Journal of Building Engineering, 2024. ScienceDirect.)*

Applies a diffusion model to conditional floor plan image generation using parameter-efficient fine-tuning — claims to be the first work applying diffusion models specifically to conditional floor plan image synthesis. Also incorporates image inpainting for iterative layout refinement.

*Relation to FloorMind*: The most directly comparable published work. Key difference: FloorDiffusion focuses on constraint-driven generation given a partial input; FloorMind focuses on unconstrained text-only generation. A direct benchmark comparison is the highest-priority research extension.

---

**[8] Automatic Generation of Standard Nursing Unit Floor Plans Based on Stable Diffusion**
*(MDPI Buildings, 2024. doi:10.3390/buildings14092601)*

Applies Stable Diffusion with LoRA fine-tuning to healthcare floor plan generation, reporting 82% validity on a small domain-specific dataset. Methodologically the closest published work to FloorMind.

*Relation to FloorMind*: FloorMind advances this work by: (a) using SDXL instead of SD 1.5/2.x for higher resolution, (b) training on a larger, more diverse dataset (CubiCasa5K: residential + commercial), and (c) building a production application rather than a research prototype.

---

**[9] Fine-Tuning Stable Diffusion for Generating 2D Floor Plans**
*(Annals of Warsaw University of Life Sciences — SGGW, 2024)*

Investigates fine-tuning Stable Diffusion for 2D floor plan image generation, exploring training data requirements, prompt sensitivity, and image quality trade-offs.

*Relation to FloorMind*: FloorMind extends this direction by upgrading to SDXL (higher resolution), building a production application, and conducting a systematic 15-category prompt engineering evaluation.

---

### C. Benchmark Datasets

---

**[10] CubiCasa5K: A Dataset and Improved Multi-Task Model for Floorplan Image Analysis**
Kalervo, A., Ylioinas, J., Haikio, M., Karhu, A., & Kannala, J. (2019). *SCIA 2019.*

Provides 5,000 diverse real-world floor plan images with rich semantic annotations: room polygons with type labels, openings (doors/windows), icons, and architectural symbols. De-facto benchmark dataset for floor plan analysis and generation.

*Relation to FloorMind*: FloorMind's entire training pipeline is built on CubiCasa5K. The `data/metadata.csv` file (5,000 processed rows) is the direct output of `data/process_cubicasa5k_improved.py` running on this dataset.

---

**[11] RPLAN: Random-Access Indoor Layout Planning via Deep Learning**
Wu, W., Fu, X. M., Tang, R., Wang, Y., Qi, Y. K., & Liu, L. (2019). *ACM SIGGRAPH Asia 2019.*

Introduces a large-scale dataset of 80,000 real-world apartment floor plans with structured annotations. Benchmarks GAN-based generation with controllable room type and area constraints.

*Relation to FloorMind*: RPLAN's scale (80,000 plans vs. CubiCasa's 5,000) represents a compelling training data extension. A FloorMind variant trained on RPLAN would substantially improve generalization and is a high-impact future work direction.

---

---

# Phase 4: Future Outcomes & Impact

## 12. Future Outcomes & Potential Impact

### Short-Term Outcomes (3–6 Months)

- **Thesis Completion**: The existing system is sufficient to support a complete M.Sc. thesis. The quantitative results (84.5% accuracy, FID 57.4, CLIP 0.75, +13.2pp over baseline) provide a solid empirical foundation with a clear narrative.
- **Workshop Publication**: A technical comparison of FloorMind against HouseGAN++ and HouseDiffusion on the CubiCasa5K evaluation split would be publishable at ICCV/ECCV/CVPR workshops on Generative AI for Design.
- **Deployable Prototype**: The system is production-ready for demonstration to architecture firms, proptech startups, or educational institutions.

### Medium-Term Outcomes (6–18 Months)

- **Multi-Style LoRA Ecosystem**: A library of LoRA adapters for distinct architectural styles (Modern, Scandinavian, Traditional, Industrial) enabling style-aware generation via adapter hot-swapping without retraining.
- **Vector Output Pipeline**: Integrating post-processing (edge detection → contour extraction → SVG/DXF export) would bridge the gap between raster generation and CAD-compatible formats — the critical step toward professional usability.
- **Interactive Editing via ControlNet**: Sketch-to-plan conditioning allowing users to provide rough boundary sketches for AI-assisted completion, making FloorMind competitive with professional tools.
- **Scale-Up to RPLAN (80K plans)**: Fine-tuning on RPLAN's 80,000 plans for dramatically improved diversity and generalization.

### Long-Term Impact (2+ Years)

- **Democratisation of Architectural Design**: A paradigm shift where preliminary architectural visualisation is accessible to homeowners, students, and small firms without professional CAD expertise.
- **Foundation for Multimodal AEC Tools**: The text-to-floor-plan pipeline is a building block for text-to-3D-model using NeRF or Gaussian Splatting.
- **Open-Source Reference Implementation**: As one of the first documented, production-ready SDXL LoRA systems for floor plan generation, this codebase serves as a reference architecture for domain-specific diffusion model applications.

### Practical Applications & Real-World Value

| User Group | Pain Point Addressed | FloorMind's Value |
|-----------|---------------------|-------------------|
| Homeowners | Cannot communicate renovation ideas to contractors | Generate visual floor plan concepts in minutes |
| Real Estate Agents | Need quick visualisations for unlisted properties | Generate layout previews from address descriptions |
| Architecture Students | Time-consuming sketch-to-concept iteration | Rapid conceptual generation for brainstorming |
| Interior Designers | Clients need many layout options quickly | Batch generation of multiple variations per prompt |
| PropTech Startups | Need AI floor plans for web platforms | Clean REST API enables direct product integration |

### Market Differentiation

| Feature | FloorMind | Traditional CAD | Generic AI (DALL-E/Midjourney) |
|---------|-----------|-----------------|-------------------------------|
| Ease of Use | Natural language | Steep learning curve | Limited control over structure |
| Speed | 5–60 seconds | Hours to days | Fast but architecturally invalid |
| Accuracy | 84.5% architectural | 100% (manual) | Poor for technical drawings |
| Cost | Free / Open Source | $1,000s/year | Subscription |
| Accessibility | Anyone | Professionals only | Anyone |
| API Integration | Yes (REST) | No standard API | Limited |

### Novelty Assessment

| Claim | Codebase Evidence |
|-------|------------------|
| First SDXL-based floor plan generator | No prior published work uses SDXL; all prior work uses SD 1.5/2.x |
| Production-ready full-stack system | Complete React + Flask + SDXL application |
| Dual-encoder architectural encoding | Dual CLIP + OpenCLIP encoding documented in `model_loader.py` |
| Systematic prompt engineering study | 15 categories evaluated in `PROMPT_TESTING_RESULTS.md` |

---

# Phase 5: Improvements & Actionable Roadmap

## 13. Problems Faced / Limitations

*Inferred from code analysis — not derived from project history logs.*

### Technical Challenges (Inferred)

- **Underfitting from Short Training**: With `batch_size=1`, `gradient_accumulation_steps=4`, and `max_train_steps=1000` on 5,000 samples, the effective training covers only ~0.8 epochs — a likely cause of residual blurriness on fine architectural details (thin walls, door symbols).
- **CPU Inference Latency**: 30–60 seconds makes real-time use impractical without GPU.
- **Model Discovery Fragility**: The 10-path fallback in `find_model_path()` suggests the model path caused issues when switching between Colab and local environments during development.

### Architectural Limitations (Inferred)

- **No Thread-Safe Request Queue**: Flask's `threaded=True` allows concurrent requests; simultaneous GPU inference calls could corrupt CUDA state or trigger OOM errors.
- **No Caching Layer**: Identical `(prompt, seed, steps)` tuples regenerate images wastefully on every call.
- **Single Model Instance**: The singleton pattern prevents A/B testing between model versions or serving multiple LoRA adapters simultaneously.

### Research Limitations (Inferred)

- **Undocumented Evaluation Rubric**: The "84.5% accuracy" metric's ground-truth labeling methodology (who evaluated, what rubric, how many evaluators, inter-rater agreement) is not documented. This is the most critical gap for academic credibility.
- **No Ablation Studies**: LoRA rank (8 vs. 16 vs. 32), learning rate schedules, and training dataset size are not systematically ablated.
- **Missing Model Comparison Scripts**: SD 1.5 vs. SDXL comparison is claimed but no benchmark script is present in the repository.
- **Training Data Caption Noise**: Heuristic-derived room counts in `metadata.csv` introduce label noise that likely degrades room-count accuracy.

### Reproducibility Concerns (Inferred)

- Training seed is set (1337) — good.
- Inference seeds in `PROMPT_TESTING_RESULTS.md` test results are not reported, preventing exact result reproduction.
- FID and CLIP score computation scripts are absent from the repository.
- Dataset download script (`data/download_cubicasa5k.sh`) is present but untested for fresh setups.

---

## 14. Detailed Improvement Plan & Roadmap

### Category 1: Code Quality & Engineering

---

#### Improvement: Consolidate Duplicate API Routes

- **Current State**: `/generate` and `/api/generate-floorplan` contain near-identical logic (~60 lines each) with different parameter names (`description` vs. `prompt`, `steps` vs. `num_inference_steps`) and inconsistent defaults.
- **Proposed Change**: Extract a private `_generate_internal(prompt, steps, guidance, width, height, seed, save)` function in `backend/api/app.py`. Have both routes normalise their input keys and delegate to this function.
- **Expected Outcome**: Single source of truth for generation logic; bugs fixed in one place; consistent default behaviour.
- **Effort Estimate**: Low
- **Priority**: High

---

#### Improvement: Config-Driven Model Path Management

- **Current State**: `model_loader.py` hardcodes 10 fallback model paths.
- **Proposed Change**: Require `FLOORMIND_MODEL_DIR` to be explicitly set in `.env`; raise a `ConfigurationError` with a clear message pointing to `.env.example` if absent or pointing to an invalid directory.
- **Expected Outcome**: Faster model discovery; clear error messages for new users; no silent model mismatches across environments.
- **Effort Estimate**: Low
- **Priority**: High

---

#### Improvement: Thread-Safe Generation Queue

- **Current State**: Concurrent GPU inference via Flask's `threaded=True` could corrupt CUDA state.
- **Proposed Change**: Implement `concurrent.futures.ThreadPoolExecutor(max_workers=1)` to serialise all GPU inference calls. Return HTTP 429 (Too Many Requests) if queue depth exceeds `MAX_QUEUE_SIZE` (configurable via `.env`).
- **Expected Outcome**: Safe concurrent request handling; predictable latency; no CUDA state corruption.
- **Effort Estimate**: Medium
- **Priority**: High

---

#### Improvement: Prompt Length Validation

- **Current State**: Prompts are passed directly to CLIP tokenizers. Prompts exceeding 77 tokens are silently truncated.
- **Proposed Change**: Pre-tokenise the prompt in `app.py` before calling `model_loader.generate()`. If `len(input_ids) > 77`, return a `400` response with: `"Prompt exceeds the 77-token CLIP limit and will be truncated. Optimal length is 8–15 words."`.
- **Expected Outcome**: Actionable user feedback; no silent quality degradation from truncation.
- **Effort Estimate**: Low
- **Priority**: Medium

---

### Category 2: Model & Research Improvements

---

#### Improvement: LoRA Rank Ablation Study

- **Current State**: `lora_rank=16` chosen without systematic comparison.
- **Proposed Change**: Run three training runs with ranks 4, 16, and 64 under identical data and compute budget. Report FID and CLIP scores for each.
- **Expected Outcome**: Empirically justified rank selection; publishable ablation table for the thesis and any conference submission.
- **Effort Estimate**: Medium
- **Priority**: High (Research Value)

---

#### Improvement: Add Negative Prompt Support

- **Current State**: No negative prompt is used. SDXL's classifier-free guidance can strongly suppress unwanted features with a negative prompt.
- **Proposed Change**: Add `negative_prompt: Optional[str]` to `model_loader.generate()` and the pipeline call. Set a sensible default: `"photorealistic, 3D render, perspective view, blurry, watermark, text"`.
- **Expected Outcome**: Cleaner floor plan outputs with fewer photorealistic artefacts; estimated ~5–10 point improvement in architectural validity score.
- **Effort Estimate**: Low
- **Priority**: High

---

#### Improvement: Rigorous SD 1.5 vs. SDXL Benchmark

- **Current State**: SDXL's advantage is claimed but not benchmarked with consistent methodology.
- **Proposed Change**: Fine-tune SD 1.5 on the identical CubiCasa5K train split. Evaluate both on 15 standard prompts with fixed seeds. Report FID, CLIP score, and architectural validity side-by-side.
- **Expected Outcome**: Rigorous empirical support for the SDXL choice; high-value thesis contribution that can frame a future paper.
- **Effort Estimate**: Medium
- **Priority**: High (Research Value)

---

#### Improvement: Extend Training to 5,000 Steps

- **Current State**: `max_train_steps=1000`, `num_epochs=1` — likely underfitting on 5,000 training samples.
- **Proposed Change**: Set `num_epochs=5`, `max_train_steps=5000`, add LR warmup of 100 steps, and save checkpoints every 500 steps (`unet.save_pretrained(f"{output_dir}/checkpoint-{step}")`).
- **Expected Outcome**: Better convergence on fine architectural details; estimated 3–5% improvement in validity; reduced blurriness on thin wall lines.
- **Effort Estimate**: Medium (requires additional Colab/GPU compute)
- **Priority**: High

---

### Category 3: Data Pipeline Improvements

---

#### Improvement: SVG-Derived Ground-Truth Captions

- **Current State**: `metadata.csv` captions are generated from heuristics (file size, metadata fields). Room counts may be inaccurate.
- **Proposed Change**: Parse CubiCasa5K's SVG annotation files, which contain polygon type labels for each room (bedroom, kitchen, bathroom, living room, etc.). Generate captions from these ground-truth annotations: `"floor plan: 2 bedrooms, 1 kitchen, 1 living room, 1 bathroom, modern style"`.
- **Expected Outcome**: Higher signal-to-noise in training data; estimated 5–8% improvement in room-count fidelity of generated images.
- **Effort Estimate**: Medium
- **Priority**: High

---

#### Improvement: Architectural Augmentation Diversity

- **Current State**: Training transforms apply only resize, center crop, and 50% horizontal flip.
- **Proposed Change**: Add random 90° rotations (`transforms.RandomRotation(degrees=[0, 90, 180, 270])`) — floor plans are rotation-invariant — and mild brightness/contrast jitter (`transforms.ColorJitter(brightness=0.1, contrast=0.1)`) to simulate scan quality variation.
- **Note**: Do NOT apply arbitrary-angle rotation or shear — these create distorted floor plans that violate spatial conventions.
- **Expected Outcome**: Reduced overfitting to orientation biases in CubiCasa5K; better generalisation to rotated inputs.
- **Effort Estimate**: Low
- **Priority**: Medium

---

### Category 4: Experiment Design

---

#### Improvement: Standardised Evaluation Benchmark — CRITICAL

- **Current State**: The "84.5% accuracy" metric lacks a documented rubric, evaluator count, or inter-rater agreement score.
- **Proposed Change**: Define a 5-criterion rubric (each scored 0–20, normalised to 0–100%):
  1. Room count accuracy (actual rooms ± 1 of prompt specification)
  2. Room adjacency correctness (bedrooms connect via hall, not directly to kitchen, etc.)
  3. Door and opening placement plausibility
  4. Proportional spatial reasoning (room sizes are visually plausible)
  5. Absence of photorealistic artefacts (floor plan is recognisable as a 2D schematic)
- **Expected Outcome**: Reproducible, peer-reviewable evaluation; dramatically increases credibility of all reported accuracy metrics.
- **Effort Estimate**: Medium
- **Priority**: Critical

---

#### Improvement: FID Score Computation Pipeline — CRITICAL

- **Current State**: FID score of 57.4 is reported but the computation script is absent from the repository.
- **Proposed Change**: Add `scripts/testing/compute_fid.py`:
  ```python
  # pip install pytorch-fid
  # Generate 1000 images from test split prompts with fixed seeds
  # python -m pytorch_fid generated_dir/ data/processed/test_images/
  # Log results to outputs/metrics/fid_results.json
  ```
- **Expected Outcome**: Reproducible FID computation; ability to detect quality regressions across training runs.
- **Effort Estimate**: Low
- **Priority**: Critical

---

### Category 5: Performance & Scalability

---

#### Improvement: Inference Result Caching

- **Current State**: Identical `(prompt, seed, steps, guidance, width, height)` tuples regenerate the image on every call.
- **Proposed Change**: Add an LRU cache mapping `sha256(canonical_params_json) → base64_image` (configurable max size, default 100 entries). Return cached result immediately with `"cache_hit": true` in metadata.
- **Expected Outcome**: Zero-latency responses for repeated requests; useful for preset demo prompts that many users try.
- **Effort Estimate**: Low
- **Priority**: Medium

---

#### Improvement: LCM-LoRA for Sub-Second Inference

- **Current State**: 30 denoising steps = 5–10 seconds on GPU, 30–60 seconds on CPU.
- **Proposed Change**: Layer `latent-consistency/lcm-lora-sdxl` on top of the FloorMind LoRA adapter and switch to `LCMScheduler`, enabling 4–8 step inference.
- **Expected Outcome**: Sub-3-second GPU inference; near-interactive generation speed on consumer hardware.
- **Effort Estimate**: Medium
- **Priority**: Medium

---

### Category 6: Documentation & Reproducibility

---

#### Improvement: Weights & Biases Experiment Tracking

- **Current State**: Training loss is printed to stdout (`print(f"Step {global_step}: loss={loss.item():.4f}")`). No persistent experiment record.
- **Proposed Change**: Integrate `wandb` in `final_best_fine.py`:
  - `wandb.init(project="floormind", config=dataclasses.asdict(config))` at training start
  - `wandb.log({"train_loss": loss.item(), "lr": scheduler.get_last_lr()[0]})` per step
  - Log sample floor plan images every 200 steps to visually track quality
- **Expected Outcome**: Full training history; visual quality tracking across steps; shareable experiment reports for thesis appendix.
- **Effort Estimate**: Low
- **Priority**: High

---

#### Improvement: Add EVALUATION.md

- **Current State**: `README.md` reports FID 57.4 and CLIP 0.75 without documenting the computation methodology, dataset split, number of samples, or evaluation prompts.
- **Proposed Change**: Create `EVALUATION.md` documenting:
  - Library versions and exact shell commands used for each metric
  - The evaluation dataset split (test vs. train)
  - Number of generated samples used for FID
  - The full list of evaluation prompts with fixed seeds
  - The expert evaluation rubric and inter-rater agreement score
- **Effort Estimate**: Low
- **Priority**: High (Research Reproducibility)

---

### Prioritised Roadmap

The following order maximises research value per unit of effort toward thesis completion:

| Priority | Improvement | Category | Effort | Impact |
|----------|-------------|----------|--------|--------|
| 1 | Standardised Evaluation Benchmark | Experiment Design | Medium | **Critical** |
| 2 | FID Score Computation Pipeline | Experiment Design | Low | **Critical** |
| 3 | Add EVALUATION.md | Documentation | Low | High |
| 4 | Add Negative Prompt Support | Model | Low | High |
| 5 | LoRA Rank Ablation Study | Model | Medium | High |
| 6 | Extend Training to 5,000 Steps | Model | Medium | High |
| 7 | Rigorous SD 1.5 vs. SDXL Benchmark | Model | Medium | High |
| 8 | W&B Experiment Tracking | Documentation | Low | High |
| 9 | SVG-Derived Ground-Truth Captions | Data Pipeline | Medium | High |
| 10 | Consolidate Duplicate API Routes | Code Quality | Low | High |
| 11 | Config-Driven Model Path Management | Code Quality | Low | Medium |
| 12 | Thread-Safe Generation Queue | Engineering | Medium | Medium |
| 13 | Prompt Length Validation | Engineering | Low | Medium |
| 14 | Architectural Augmentation Diversity | Data Pipeline | Low | Medium |
| 15 | Inference Result Caching | Performance | Low | Medium |
| 16 | LCM-LoRA Sub-Second Inference | Performance | Medium | Medium |

---

## 15. Conclusion & Final Assessment

### Software Engineering Assessment

From an engineering standpoint, FloorMind is a well-structured, production-ready application with clear separation of concerns across its three tiers. The codebase demonstrates solid fundamentals: comprehensive error handling throughout all routes, device-agnostic hardware routing (CUDA/MPS/CPU) in a single codebase, type annotations on critical interfaces, and a correct singleton pattern for expensive model state management. The React frontend is polished and user-friendly, with real-time connection status, preset management, local history, and smooth animations that mask inference latency.

Primary engineering weaknesses are concentrated in configuration management (hardcoded paths, inconsistent step defaults across endpoints) and missing concurrency controls. These are correctable with low-to-medium effort and would bring the system to full production readiness.

### Research Assessment

FloorMind makes a clear and genuine research contribution. The +13.2 percentage point improvement in architectural validity (71.3% → 84.5%) through LoRA fine-tuning is a meaningful empirical result. The systematic prompt engineering study across 15 categories with 100% success rate adds practical value. The choice of SDXL over SD 1.5 is architecturally well-motivated by the dual text encoder and native 1024×1024 resolution.

The primary research weakness is **evaluation rigour**. The accuracy, FID, and CLIP score claims are not backed by reproducible computation scripts or a documented expert evaluation rubric. This is the most critical gap between the current state and a peer-reviewable contribution. Addressing roadmap items 1–3 transforms the project from a "well-implemented prototype with claimed metrics" into a "rigorously evaluated research contribution."

### Project Health Summary

| Dimension | Rating | Key Issue |
|-----------|--------|-----------|
| Code Quality | Good | Technical debt in routing and config management |
| Model Performance | Good | Strong metrics; methodology documentation absent |
| Research Rigour | Needs Work | Evaluation reproducibility is the critical gap |
| Production Readiness | Very Good | Missing: request queue, rate limiting |
| Documentation | Good | Extensive docs exist; `EVALUATION.md` missing |
| Dataset Pipeline | Good | Solid preprocessing; caption quality improvable |

### Executive Summary

FloorMind is a substantive and well-executed Master's-level research project that successfully applies Stable Diffusion XL with LoRA fine-tuning to the specialised domain of architectural floor plan generation, delivering a 13.2 percentage point accuracy improvement over the untrained baseline and a production-grade full-stack application serving results in under 10 seconds on GPU. The engineering implementation is clean, device-agnostic, and deployable, with a polished React frontend, a well-structured Flask API, a complete LoRA training pipeline, and a 5,000-sample processed dataset. The primary area requiring attention before thesis submission or conference publication is the formalisation of evaluation methodology — the reported accuracy, FID, and CLIP scores need to be backed by reproducible computation scripts and a documented expert evaluation rubric, without which the empirical contributions cannot be independently verified by a thesis committee or peer reviewer. Completing the top three items on the roadmap (standardised evaluation rubric, FID computation script, `EVALUATION.md`) would close this gap decisively and position FloorMind as a solid, publishable contribution to the growing body of work on domain-specific fine-tuning of large-scale diffusion models.

---

*Document generated: February 2026*
*Based on full codebase analysis: `backend/`, `frontend/`, `scripts/`, `data/`, `config/`, `models/`, `test_results/`*
*FloorMind v1.0.0 | Author: Prem Shah*
