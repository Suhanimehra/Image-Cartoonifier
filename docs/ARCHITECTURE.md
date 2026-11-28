# Architecture

Browser studio -> multipart FastAPI request -> body and rate limits -> parameter validation -> bounded worker slot -> Pillow decoding and normalization -> independent OpenCV engine -> output encoder -> image bytes + metadata.

The browser and API share an origin, so cross-origin access is not enabled. Processing uses synchronous endpoints dispatched to worker threads, with a non-blocking semaphore to reject excess CPU work. The deployment uses a single Uvicorn worker and limits connections/concurrent tasks. OpenCV and BLAS thread limits reduce oversubscription.

No database, user accounts or persistent image store are needed. FastAPI's multipart parser may spool temporary uploads to disk; request-scoped files are closed by the framework. This is not a guarantee of exclusively RAM-only handling. The service itself creates no permanent original/output files. The client uses object URLs and revokes them when replaced.

Rate limits and concurrency are per process. Forwarded client IPs must be trusted only from a known proxy. Distributed limits, infrastructure timeouts, stricter ingress controls, production observability and load tests are required before multi-worker/public high-traffic use.
