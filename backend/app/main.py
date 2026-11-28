"""Stateless FastAPI image stylization service."""
import logging
import threading
import time
import uuid
from collections import OrderedDict, deque
from pathlib import Path
from typing import Literal

import cv2
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.exceptions import HTTPException
from starlette.staticfiles import StaticFiles

from .config import Settings
from .engines import STYLES, process
from .images import ImageError, decode_image, encode_image
from .neural import MODEL_ID, V3_ID, SIZE, load_engine

logger = logging.getLogger('toonvision')
STATIC = Path(__file__).resolve().parents[1] / 'static'


class RequestLimit:
    """Cap multipart request bodies even when Content-Length is absent."""
    def __init__(self, app, limit: int):
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        length = dict(scope['headers']).get(b'content-length')
        if length is not None:
            try:
                if int(length) < 0:
                    raise ValueError
                if int(length) > self.limit:
                    return await JSONResponse({'error': 'Request too large.'}, 413)(scope, receive, send)
            except ValueError:
                return await JSONResponse({'error': 'Invalid Content-Length.'}, 400)(scope, receive, send)
        received = 0

        async def capped_receive():
            nonlocal received
            message = await receive()
            if message['type'] == 'http.request':
                received += len(message.get('body', b''))
                if received > self.limit:
                    raise HTTPException(413, 'Request too large.')
            return message

        await self.app(scope, capped_receive, send)


class RateLimiter:
    """Bounded, process-local sliding window; do not trust arbitrary proxy headers."""
    def __init__(self, limit):
        self.limit = limit
        self.clients = OrderedDict()
        self.lock = threading.Lock()

    def allow(self, key):
        now = time.monotonic()
        with self.lock:
            if key not in self.clients and len(self.clients) >= 4096:
                oldest = next(iter(self.clients))
                if self.clients[oldest][-1] > now - 60:
                    return False
                self.clients.popitem(last=False)
            hits = self.clients.setdefault(key, deque())
            while hits and hits[0] <= now - 60:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            hits.append(now)
            self.clients.move_to_end(key)
            return True


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    app = FastAPI(title='ToonVision', version='0.3.3', description='Stateless classical and optional neural image stylization API')
    cv2.setNumThreads(1)
    neural, neural_status = load_engine(settings.neural_enabled, settings.neural_threads, settings.neural_variant)
    selected_model = V3_ID if settings.neural_variant == 'v3' else MODEL_ID
    model_name = 'AnimeGANv3 JP-face' if settings.neural_variant == 'v3' else 'AnimeGANv2'
    neural_slot = threading.BoundedSemaphore(1)
    slots = threading.BoundedSemaphore(settings.concurrency)
    limiter = RateLimiter(settings.requests_per_minute)
    app.add_middleware(RequestLimit, limit=settings.max_upload + 64 * 1024)

    @app.middleware('http')
    async def request_context(request: Request, call_next):
        request_id = uuid.uuid4().hex
        started = time.perf_counter()
        if request.method == 'POST' and request.url.path == '/api/v1/process' and not limiter.allow(request.client.host if request.client else 'unknown'):
            response = JSONResponse({'error': 'Rate limit exceeded. Try again later.'}, 429, headers={'Retry-After': '60'})
        else:
            response = await call_next(request)
        response.headers['X-Request-ID'] = request_id
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Referrer-Policy'] = 'no-referrer'
        response.headers['X-Frame-Options'] = 'DENY'
        logger.info('request id=%s method=%s status=%s duration_ms=%.1f', request_id, request.method, response.status_code, (time.perf_counter()-started)*1000)
        return response

    @app.exception_handler(HTTPException)
    async def http_error(_request, exc):
        return JSONResponse({'error': exc.detail}, exc.status_code, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request, _exc):
        return JSONResponse({'error': 'Invalid or missing processing settings.'}, 422)

    @app.get('/health/live')
    @app.get('/health/ready')
    def health():
        return {'status': 'ok', 'engine': 'classical', 'neural': neural_status}

    @app.get('/api/v1/capabilities')
    def capabilities():
        return {'max_output_side': settings.max_side, 'quality_options': ['fast', 'balanced', 'high']}

    @app.get('/api/v1/styles')
    def styles():
        available = [{'id': key, **value} for key, value in STYLES.items()]
        if neural is not None:
            available.append({
                'id': 'anime',
                'label': f'Anime portrait ({model_name})',
                'description': f'{model_name} portrait generator. Fixed 512 px inference; export size does not add neural detail.',
                'parameters': ['intensity'],
                'defaults': {'colors': 20, 'intensity': 0.85, 'quality': 'balanced'},
                'controls': {'colors': False, 'quality': False},
            })
        return {'styles': available}

    @app.get('/api/v1/models')
    def models():
        return {'models': [{'id': selected_model, 'status': neural_status, 'inference_side': SIZE, 'provider': 'CPUExecutionProvider'}]}

    @app.post('/api/v1/process', responses={200: {'content': {'image/png': {}, 'image/jpeg': {}, 'image/webp': {}}}, 413: {'description': 'Upload too large'}, 429: {'description': 'Rate limited or busy'}})
    def transform(
        image: UploadFile = File(...),
        style: Literal['cartoon','comic','sketch','watercolor','anime'] = Form('cartoon'),
        colors: int = Form(20, ge=2, le=32),
        intensity: float = Form(0.85, ge=0, le=1),
        quality: Literal['fast', 'balanced', 'high'] = Form('balanced'),
        max_side: int = Form(1024, ge=256, le=2048),
        output_format: Literal['png','jpeg','webp'] = Form('png'),
    ):
        if max_side > settings.max_side:
            raise HTTPException(422, 'Requested output resolution exceeds server limit.')
        if style == 'anime' and neural is None:
            raise HTTPException(503, 'Neural model unavailable. Use a classical style or configure the model.')
        if not slots.acquire(blocking=False):
            raise HTTPException(429, 'Processing capacity reached. Try again.', headers={'Retry-After': '2'})
        neural_acquired = False
        started = time.perf_counter()
        try:
            if style == 'anime':
                neural_acquired = neural_slot.acquire(blocking=False)
                if not neural_acquired:
                    raise HTTPException(429, 'Neural engine busy. Try again.', headers={'Retry-After': '2'})
            data = image.file.read(settings.max_upload + 1)
            if len(data) > settings.max_upload:
                raise HTTPException(413, 'Image exceeds upload size limit.')
            decoded = decode_image(data, settings, max_side)
            result = neural.generate(decoded, intensity) if style == 'anime' else process(decoded, style, colors, intensity, quality)
            payload, mime = encode_image(result, output_format)
            extension = 'jpg' if output_format == 'jpeg' else output_format
            return Response(payload, media_type=mime, headers={
                'Cache-Control': 'no-store', 'Content-Disposition': f'inline; filename="toonvision.{extension}"',
                'X-Processing-Ms': f'{(time.perf_counter()-started)*1000:.1f}',
                'X-Engine': neural.engine_name if style == 'anime' else 'classical',
                'X-Inference-Side': str(SIZE) if style == 'anime' else '',
                'X-Quality': 'fixed' if style == 'anime' else quality,
                'X-Image-Width': str(result.shape[1]), 'X-Image-Height': str(result.shape[0]),
            })
        except ImageError as exc:
            raise HTTPException(400, str(exc)) from exc
        except HTTPException:
            raise
        except Exception:
            logger.exception('Image processing failed')
            raise HTTPException(500, 'Image processing failed.') from None
        finally:
            if neural_acquired:
                neural_slot.release()
            slots.release()

    app.mount('/assets', StaticFiles(directory=STATIC), name='assets')

    @app.get('/', include_in_schema=False)
    def index():
        return FileResponse(STATIC / 'index.html', headers={'Cache-Control': 'no-cache'})

    return app


app = create_app()
