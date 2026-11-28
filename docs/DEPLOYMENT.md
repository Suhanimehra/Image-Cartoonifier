# Deployment

Use the root as Docker build context, `backend/Dockerfile` as the Dockerfile, and `/health/ready` for health checks. On Render create a new Docker web service (or update the existing service to use Docker), select the repository/feature branch for staging, then switch to main after review. The supplied `render.yaml` is a blueprint for a new free service; it does not automatically migrate an existing Flask service. Confirm current plan availability and resource quotas in the dashboard.

Default settings: `MAX_UPLOAD_BYTES=8388608`, `MAX_IMAGE_PIXELS=12000000`, `MAX_OUTPUT_SIDE=2048` (blueprint restricts to 1024), `PROCESSING_CONCURRENCY=1`, `REQUESTS_PER_MINUTE=20`. The Docker command listens on `$PORT` and uses one worker. UI presets are intentionally limited to 512/1024 and 8 MB. If changing server limits, update UI messaging/options too.

Smoke test health, browser upload, all four styles and download. Test memory usage, concurrency and cold starts on actual host. Free hosting may sleep and is not a production SLA. Do not advertise a public live link until it works. Enable HTTPS at hosting ingress, configure trusted proxy behavior, enforce ingress request/time limits, and monitor errors and memory. Dependency pins are tested with the local installed versions but must be installed and audited in CI and the deployment image.
