# ToonVision — Image Stylization Studio

An end-to-end computer vision portfolio project evolving the original Image Cartoonifier. The new service combines OpenCV filtering, Canny edge detection, graphite shading, pigment-inspired color washes and sampled K-means clustering with a browser-based image workspace.

## What works in this release (0.5.0)

- Classic cartoon, comic book, pencil sketch and watercolor transformations.
- Style-aware color clusters, intensity, quality presets, maximum output dimension and output format.
- Responsive upload, side-by-side preview and export workspace.
- PNG, JPEG and WebP input/output; EXIF orientation normalization and alpha compositing.
- Stateless output responses, bounded image sizes and processing concurrency, per-process request rate limiting.
- OpenAPI documentation, health endpoints, automated tests and Docker deployment configuration.

React migration, real-photo evaluation and production load testing are future work. No pretrained weights or deep learning runtimes are required.

## Quick start

From the repository root with Python 3.12:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r backend/requirements-dev.txt
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 (studio) and http://127.0.0.1:8000/docs (API).

```bash
python -m pytest backend/tests -q
python -m compileall -q backend/app
```

Docker:

```bash
docker build -f backend/Dockerfile -t toonvision .
docker run --rm -p 8000:8000 toonvision
```

## API example

```bash
curl -f -X POST http://127.0.0.1:8000/api/v1/process \
  -F 'image=@photo.jpg' -F 'style=cartoon' -F 'colors=8' \
  -F 'intensity=1' -F 'max_side=1024' -F 'output_format=png' -o cartoon.png
```

The response is image bytes, not a permanent public URL. Processing latency and output dimensions are in headers.

## Project structure

```text
backend/app/       FastAPI configuration, validation, processing and API
backend/static/    Browser studio (HTML/CSS/JS)
backend/tests/     Engine and API regression tests
benchmarks/        Original vs sampled K-means experiment
docs/              Product, architecture, API, algorithms and deployment notes
.github/workflows/ CI
render.yaml        Render Docker blueprint
```

## Documentation

- [Product requirements](docs/PRD.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Algorithms](docs/ALGORITHMS.md)
- [API](docs/API.md)
- [Deployment](docs/DEPLOYMENT.md)
- [Development roadmap](docs/DEVELOPMENT_PLAN.md)
- [Benchmark methodology](docs/BENCHMARKS.md)

The original Flask app, templates, static files and dependencies remain untouched during migration. Run only the new FastAPI entrypoint for this release; the legacy service is not hardened. After verifying the new service, archive or remove legacy files and make this document the root README.
