# API v1

- `GET /health/live` and `/health/ready`: classical service status.
- `GET /api/v1/capabilities`: configured maximum output side.
- `GET /api/v1/styles`: style IDs, descriptions and applicable controls.
- `POST /api/v1/process`: multipart form with required `image`, optional `style` (cartoon/comic/sketch/watercolor), `colors` (2–32; default 20), `intensity` (0–1; default 0.85), `max_side` (256–2048; default 1024; server cap applies), optional `quality` (fast/balanced/high; default balanced), and `output_format` (png/jpeg/webp).
- `GET /docs`: Swagger UI. `GET /openapi.json`: schema.

Success: HTTP 200, encoded image body, `Content-Type`, `Cache-Control: no-store`, `X-Processing-Ms`, `X-Image-Width`, `X-Image-Height`, `X-Request-ID`. Error body normally contains `error`: 400 invalid image, 413 oversized upload, 422 invalid settings, 429 rate/capacity, 500 generic processing failure. Infrastructure-level rejections may use other response formats.

No permanent download URL. Browser downloads the returned blob. Legacy `/cartoonify` is not supported by the new service; its frontend is replaced by the new studio.

## Optional neural model

`GET /api/v1/models` reports model ID, status (`disabled`, `unavailable`, `ready`), inference side and provider. `/api/v1/styles` includes `anime` only when ready. `POST /api/v1/process` accepts `style=anime`; `colors` and `quality` do not affect neural inference. Anime responses report `X-Quality: fixed`; classical responses report the selected preset. `X-Engine` and `X-Inference-Side` identify processing engine and native inference resolution. Unavailable neural requests return 503; the classical service remains ready. See [model card](MODEL_CARD.md).
