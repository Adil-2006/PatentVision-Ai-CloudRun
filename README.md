# PatentVision AI (v2.1)

Turns photographs of physical products into clean black-and-white, patent-office ready technical drawings and automatically compiles an official 7-page patent representation PDF document.

```
backend/    FastAPI + SQLAlchemy + Alembic + OpenCV + rembg + ReportLab (Python) → Google Cloud Run
frontend/   Next.js 15 + React 19 + TypeScript + Tailwind CSS dashboard → Vercel
Supabase    Managed PostgreSQL database + private object storage bucket
```

> Representations and drawings are technical drafts that assist patent preparation. They do not substitute for formal patent-office legal advice and should be reviewed by an authorized patent professional.

---

## Architecture & Key Features

1. **7 Fixed Upload Slots**: Strict patent-office view representations:
   - 1. **Perspective View** (3D perspective / exploded view)
   - 2. **Front View** (Direct front elevation)
   - 3. **Rear View** (Direct rear elevation)
   - 4. **Right Side View** (Direct right profile)
   - 5. **Left Side View** (Direct left profile)
   - 6. **Top View** (Direct top / plan elevation)
   - 7. **Bottom View** (Direct bottom / underside elevation)
2. **Single-Session Multi-Photo Upload**: Drop all 7 photos at once with smart filename heuristic mapping (`perspective`, `front`, `rear`, `right`, `left`, `top`, `bottom`), plus drag-and-drop replacement on individual slots.
3. **Two-Stage AI Image Pipeline**:
   - **Stage 1 — Automatic Background Removal**: Every uploaded photo is processed via `rembg` (`u2netp` ONNX pre-baked in Docker, or `u2net` when configured) with hysteresis alpha binarization, border-artifact isolation, and classical fallback (`classical`).
   - **Stage 2 — Mask-Isolated Edge Extraction**: Multi-scale CLAHE + bilateral filtering + Canny edge extraction restricted strictly inside the validated foreground mask, branding/logo region suppression (`branding.py`), Chaikin curve smoothing, and supersampled PNG + vector SVG rendering.
4. **Drawing Quality Validation & Review**:
   - Multi-component, border-contact, branding, and aspect-ratio quality checks (`Review required` vs `Completed`).
   - Interactive inspector (`/images/[id]`) with diagnostic stage previews, approval (`Approved`), rejection (`Rejected`), and per-slot reprocessing.
5. **Official 7-Page Patent Representation PDF**:
   - Exact layout and page order (`Perspective`, `Front`, `Rear`, `Right`, `Left`, `Top`, `Bottom`).
   - Locked until all 7 required views are uploaded, processed, and approved.
6. **Cloud Run + Supabase Performance Optimizations**:
   - Pre-baked `u2netp.onnx` weights in the container image and background-thread session warm-up at startup.
   - Fast-path mask selection skipping redundant GrabCut passes when `rembg`/alpha cutouts pass validation.
   - Bounded concurrent batch processing (`PV_MAX_CONCURRENT_JOBS=2`) and parallelized Supabase Storage uploads/downloads for outputs, diagnostics, and 7-page PDF compilation.
   - Batched SQLAlchemy project status aggregation to eliminate N+1 queries.

---

## Quick Start (Local Development)

### 1. Backend (`http://localhost:8000`, Swagger UI at `/docs`)

```bash
cd backend
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements-dev.txt
cp .env.example .env                  # Windows: copy .env.example .env
alembic upgrade head
uvicorn app.main:app --reload
```

### 2. Frontend (`http://localhost:3000`)

```bash
cd frontend
npm install
npm run dev                           # proxies /api/* to http://127.0.0.1:8000
```

> **Windows Troubleshooting (`WinError 10013` on port 8000):**
> If `uvicorn` fails with `[WinError 10013] An attempt was made to access a socket in a way forbidden by its access permissions`, another process (such as a previous `uvicorn` instance) is already bound to port `8000`, or Windows has reserved the port:
> - Check and stop the existing listener in PowerShell:
>   ```powershell
>   netstat -ano | findstr :8000
>   taskkill /PID <PID> /F
>   ```
> - Or run the backend on another port (e.g. `8001`) and point the frontend proxy at it:
>   ```powershell
>   uvicorn app.main:app --reload --port 8001
>   # In frontend/.env.local: API_PROXY_TARGET=http://127.0.0.1:8001
>   ```

---

## Docker Build & Local Container Test

The root [Dockerfile](Dockerfile) builds the production FastAPI + AI backend for Google Cloud Run with `u2netp` weights pre-baked into `/home/user/.rembg` and listens on `${PORT:-8080}`.

```bash
# Build image from project root
docker build -t patentvision-api:local .

# Run locally on port 8080
docker run --rm -p 8080:8080 \
  -e PV_SECRET_KEY="local-test-secret-change-in-prod" \
  -e PV_CORS_ORIGINS='["http://localhost:3000"]' \
  patentvision-api:local

# Verify health endpoint
curl http://localhost:8080/health
```

---

## Render-Only Deployment (Backend + Frontend on Render + Supabase)

You can deploy **both** the FastAPI backend and the Next.js frontend on Render using the root [render.yaml](render.yaml) Blueprint, backed by your Supabase PostgreSQL database and private Supabase Storage bucket.

### 1. Prepare Supabase
1. In your Supabase Dashboard, create a **private** Storage bucket named `patentvision-files` (**Storage → New bucket**, leave **Public bucket** unchecked).
2. Copy your **Project URL** (`https://<project-ref>.supabase.co`) from **Project Settings → Data API**.
3. Copy your **Secret key** (`sb_secret_...`) from **Project Settings → API Keys** (used by the backend as `PV_SUPABASE_SERVICE_KEY`; the `sb_publishable_...` key is not used because all frontend calls go through the FastAPI backend).
4. Copy your **Postgres Connection String** (`postgresql://...`) from **Connect → Connection string** (use the Session Pooler URI if Render connects over IPv4).

### 2. Deploy the Blueprint on Render
1. Push this repository (including [render.yaml](render.yaml)) to GitHub.
2. In the [Render Dashboard](https://dashboard.render.com/), click **New + → Blueprint** and select your repository.
3. Render detects `render.yaml` and creates two Web Services:
   - `patentvision-api` (Docker backend using [Dockerfile](Dockerfile))
   - `patentvision-web` (Node.js Next.js frontend in `frontend/`)
4. When prompted for the `sync: false` environment variables on `patentvision-api`, enter:
   - `PV_DATABASE_URL` — your Supabase PostgreSQL connection URI
   - `PV_SUPABASE_URL` — `https://<project-ref>.supabase.co`
   - `PV_SUPABASE_SERVICE_KEY` — your `sb_secret_...` key
5. Click **Apply** and wait for both services to finish building. `NEXT_PUBLIC_API_URL`, `PV_SECRET_KEY`, and `PV_CORS_ORIGIN_REGEX` (`^https://.*\.onrender\.com$`) are wired automatically by `render.yaml`.
   > **Note on Render Plans:** `render.yaml` defaults to `plan: free` with `PV_MAX_CONCURRENT_JOBS=1` to fit inside 512 MB RAM. Free services spin down after 15 minutes of inactivity (first request takes ~30–60s). For faster inference and 2+ concurrent jobs, upgrade `patentvision-api` to **Standard** (2 GB RAM) and set `PV_MAX_CONCURRENT_JOBS=2`.

---

## Production Deployment (Google Cloud Run + Supabase + Vercel)

### 1. Preserve Existing Supabase Database & Storage
Use your existing Supabase PostgreSQL connection string (`PV_DATABASE_URL`) and private Supabase Storage bucket (`PV_SUPABASE_URL`, `PV_SUPABASE_SERVICE_KEY`, `PV_SUPABASE_BUCKET`). Never commit secrets into the repository; store sensitive values in Google Cloud Secret Manager or Cloud Run secret env vars.

### 2. Deploy Backend to Google Cloud Run
Recommended Cloud Run resources for AI inference + concurrent 7-view processing: **2 vCPU, 2 GiB RAM, timeout 300s, port 8080**.

```bash
# Authenticate and select project
gcloud auth login
gcloud config set project <YOUR_GCP_PROJECT_ID>

# Enable required Google Cloud APIs
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com

# Build and deploy directly from source using the root Dockerfile
gcloud run deploy patentvision-api \
  --source . \
  --region us-central1 \
  --platform managed \
  --allow-unauthenticated \
  --port 8080 \
  --cpu 2 \
  --memory 2Gi \
  --timeout 300 \
  --concurrency 10 \
  --min-instances 0 \
  --max-instances 3 \
  --set-env-vars "PV_STORAGE_BACKEND=supabase,PV_SUPABASE_BUCKET=patentvision-files,PV_REMBG_MODEL=u2netp,PV_MAX_CONCURRENT_JOBS=2,PV_CORS_ORIGIN_REGEX=^https://.*\.vercel\.app$"
```

Attach your secrets securely (recommended via Google Cloud Secret Manager):
- `PV_SECRET_KEY` — 32+ char random JWT signing key
- `PV_DATABASE_URL` — Supabase PostgreSQL connection string (`postgresql://...`)
- `PV_SUPABASE_URL` — `https://<project-ref>.supabase.co`
- `PV_SUPABASE_SERVICE_KEY` — Supabase service-role key
- `PV_CORS_ORIGINS` — JSON list of allowed frontend origins (e.g. `["https://your-app.vercel.app"]`)

### 3. Connect Vercel Frontend to Cloud Run
1. Import the project on [vercel.com/new](https://vercel.com/new) with **Root Directory** set to `frontend`.
2. Set the Vercel environment variable:
   - `NEXT_PUBLIC_API_URL` = `https://<your-cloud-run-service-url>` (no trailing slash)
3. Redeploy the Vercel frontend and verify `PV_CORS_ORIGINS` / `PV_CORS_ORIGIN_REGEX` on Cloud Run permits your Vercel domain.

---

## Running Automated Tests

### Backend Tests (`pytest`)
```bash
cd backend
pytest -v
```

### Frontend Tests (`vitest`, `tsc`, `next build`)
```bash
cd frontend
npm test -- --run
npm run typecheck
npm run build
```

---

## Database Migrations

Managed with Alembic (`backend/alembic/`):
```bash
cd backend
alembic upgrade head
```

---

## API Reference

All protected routes require `Authorization: Bearer <token>`.

### Health & Metadata
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Service status check |
| `GET` | `/health` | Cloud Run readiness/liveness probe (`{"status":"ok"}`) |
| `GET` | `/meta` | Upload size limit, accepted MIME types, and active storage backend |

### 7-View Slot Management
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/projects/{id}/views` | Returns the 7-slot status, readiness, missing, and unapproved views |
| `POST` | `/projects/{id}/views/{view_type}` | Upload or replace a photo in a specific view slot |
| `DELETE` | `/projects/{id}/views/{view_type}` | Remove the photo and drawings from a view slot |

### Drawing Review & AI Processing
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/images/{id}/review` | Submit drawing review action (`approve` or `reject`) with optional notes |
| `POST` | `/ai/process/{id}` | Process an image; generates cutout, mask, outline, drawing PNG, and SVG |
| `POST` | `/ai/process/project/{id}` | Batch process all pending views in a project |
| `GET` | `/ai/process/project/{id}/status` | Poll real-time batch processing progress |
| `POST` | `/ai/reset-stuck/{id}` | Reset stuck `Queued`/`Processing` images |
| `GET` | `/images/{id}/diagnostics` | List available intermediate pipeline diagnostic stages |

### Patent Document & PDF Generation
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/projects/{id}/document-metadata` | Get project document metadata and signature status |
| `PUT` | `/projects/{id}/document-metadata` | Update applicant, title, filing date, novelty statement, disclaimer, and agent info |
| `POST` | `/projects/{id}/document-metadata/signature` | Upload agent/applicant signature image (PNG/JPG) |
| `DELETE` | `/projects/{id}/document-metadata/signature` | Remove uploaded signature image |
| `POST` | `/projects/{id}/documents` | Generate official 7-page patent PDF (requires all 7 views approved) |
| `GET` | `/projects/{id}/documents` | List generated patent PDF documents |
| `GET` | `/documents/{id}/download` | Download generated patent PDF |
| `GET` | `/documents/{id}/preview` | Preview patent PDF inline in browser |

### Projects & Images
| Method | Endpoint | Description |
|---|---|---|
| `POST`, `GET` | `/projects` | Create and list projects |
| `GET`, `PUT`, `DELETE` | `/projects/{id}` | Read, update, or delete project (cascades DB records and storage files) |
| `GET` | `/images/{id}` | Read image status, approval, and result URLs |
| `GET` | `/ai/results/{id}/download?kind=...` | Download `original`, `background_removed`, `mask`, `outline`, `drawing`, or `svg` |
