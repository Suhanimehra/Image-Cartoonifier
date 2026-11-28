from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.config import Settings
from backend.app.engines import STYLES, process, quantize
from backend.app.main import create_app


def photo(mode='RGB', size=(64, 48), fmt='PNG'):
    buffer = BytesIO()
    Image.new(mode, size, 127).save(buffer, format=fmt)
    return buffer.getvalue()


@pytest.fixture
def client():
    with TestClient(create_app(Settings(requests_per_minute=100))) as c:
        yield c


def upload(client, data=None, **fields):
    return client.post('/api/v1/process', files={'image': ('same.png', photo() if data is None else data, 'image/png')}, data=fields)


@pytest.mark.parametrize('style', STYLES)
def test_styles(client, style):
    response = upload(client, style=style)
    assert response.status_code == 200, response.text
    assert response.headers['cache-control'] == 'no-store'
    assert response.headers['x-image-width'] == '64'
    assert response.headers['x-request-id']
    with Image.open(BytesIO(response.content)) as im:
        assert im.size == (64, 48)
        assert im.format == 'PNG'


@pytest.mark.parametrize('fmt,expected', [('jpeg','JPEG'),('webp','WEBP'),('png','PNG')])
def test_formats(client, fmt, expected):
    response = upload(client, output_format=fmt)
    assert response.status_code == 200
    assert Image.open(BytesIO(response.content)).format == expected


@pytest.mark.parametrize('mode', ['L','RGBA','RGB','P'])
def test_color_modes(client, mode):
    assert upload(client, photo(mode)).status_code == 200


@pytest.mark.parametrize('data', [b'', b'not an image', photo(size=(2,2)), photo(fmt='GIF')])
def test_invalid_images(client, data):
    assert upload(client, data).status_code == 400


@pytest.mark.parametrize('fields', [{'colors':33},{'intensity':1.5},{'style':'unknown'},{'output_format':'gif'},{'max_side':3000},{'quality':'ultra'}])
def test_parameter_validation(client, fields):
    assert upload(client, **fields).status_code == 422


def test_health_and_frontend(client):
    assert client.get('/health/live').json()['status'] == 'ok'
    assert client.get('/health/ready').status_code == 200
    styles = client.get('/api/v1/styles').json()['styles']
    assert len(styles) == 4
    assert all('defaults' in style and 'controls' in style for style in styles)
    assert 'ToonVision' in client.get('/').text
    assert client.get('/assets/studio.js').status_code == 200
    assert client.post('/api/v1/process').status_code == 422
    assert client.get('/cartoonized_images/test.png').status_code == 404


def test_pixel_limit():
    with TestClient(create_app(Settings(max_pixels=1000))) as client:
        assert upload(client).status_code == 400


def test_upload_limit():
    with TestClient(create_app(Settings(max_upload=1024))) as client:
        assert upload(client, b'x' * 1025).status_code == 413
        assert upload(client, b'x' * 100000).status_code == 413


def test_streamed_request_limit():
    with TestClient(create_app(Settings(max_upload=1024))) as client:
        prefix = b'--example\r\nContent-Disposition: form-data; name="image"; filename="x.png"\r\nContent-Type: image/png\r\n\r\n'
        response = client.post('/api/v1/process', content=iter([prefix, b'x' * 40000, b'x' * 40000, b'\r\n--example--\r\n']), headers={'Content-Type':'multipart/form-data; boundary=example'})
        assert response.status_code == 413


def test_rate_limit():
    with TestClient(create_app(Settings(requests_per_minute=1))) as client:
        assert upload(client).status_code == 200
        assert upload(client).status_code == 429


def test_resolution(client):
    response = upload(client, photo(size=(600, 300)), max_side=256)
    assert Image.open(BytesIO(response.content)).size == (256,128)


def test_determinism_and_intensity():
    image = np.random.default_rng(42).integers(0,256,(64,64,3),dtype=np.uint8)
    assert np.array_equal(quantize(image, 8), quantize(image, 8))
    assert np.array_equal(process(image,'cartoon',intensity=0),image)


def test_concurrent_same_filename():
    with TestClient(create_app(Settings(concurrency=2))) as client:
        with ThreadPoolExecutor(2) as executor:
            results = list(executor.map(lambda size: upload(client,photo(size=size)), [(64,48),(80,60)]))
        assert all(r.status_code == 200 for r in results)
        assert [Image.open(BytesIO(r.content)).size for r in results] == [(64,48),(80,60)]


def test_animated_image(client):
    buf = BytesIO()
    Image.new('RGB',(16,16),'red').save(buf,format='WEBP',save_all=True,append_images=[Image.new('RGB',(16,16),'blue')],duration=100,loop=0)
    assert upload(client, buf.getvalue()).status_code == 400


def test_cartoon_retains_tonal_gradient():
    # A smooth gradient should not collapse into just K flat colors.
    gray = np.tile(np.arange(32, 224, dtype=np.uint8), (64, 1))
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    result = process(image, 'cartoon', colors=8, intensity=1)
    assert result.shape == image.shape and result.dtype == np.uint8
    assert len(np.unique(result[32, :, 0])) > 40
    assert result.min() > 0


def test_cartoon_soft_edges_and_determinism():
    image = np.full((64, 64, 3), 180, np.uint8)
    image[:, 32:] = 80
    result = process(image, 'cartoon', colors=8, intensity=1)
    assert np.array_equal(result, process(image, 'cartoon', colors=8, intensity=1))
    assert result.min() > 0  # edge ink is not a black binary mask
    assert result[:, :20].mean() > result[:, 44:].mean()


def test_capabilities():
    with TestClient(create_app(Settings(max_side=1024))) as client:
        assert client.get('/api/v1/capabilities').json() == {'max_output_side': 1024, 'quality_options': ['fast', 'balanced', 'high']}


def test_quality_header_and_capabilities(client):
    response = upload(client, quality='high')
    assert response.status_code == 200
    assert response.headers['x-quality'] == 'high'
    assert client.get('/api/v1/capabilities').json()['quality_options'] == ['fast', 'balanced', 'high']


def test_style_specific_improvements_have_structure():
    gradient = np.tile(np.linspace(40, 220, 80, dtype=np.uint8), (64, 1))
    image = cv2.cvtColor(gradient, cv2.COLOR_GRAY2BGR)
    comic = process(image, 'comic', colors=10, intensity=1)
    sketch = process(image, 'sketch', intensity=1)
    watercolor = process(image, 'watercolor', intensity=1)
    assert comic.std() > 10
    assert 20 < sketch.mean() < 245 and sketch.std() > 12
    assert watercolor.std() > 8


@pytest.mark.parametrize('style', ['sketch', 'watercolor'])
def test_refined_styles_are_deterministic_and_resolution_safe(style):
    image = np.random.default_rng(8).integers(0, 256, (540, 320, 3), dtype=np.uint8)
    fast = process(image, style, intensity=1, quality='fast')
    high = process(image, style, intensity=1, quality='high')
    assert fast.shape == high.shape == image.shape
    assert fast.dtype == high.dtype == np.uint8
    assert not np.array_equal(fast, high)
    assert np.array_equal(high, process(image, style, intensity=1, quality='high'))
    assert np.array_equal(image, process(image, style, intensity=0))
    if style == 'sketch':
        assert np.array_equal(high[:, :, 0], high[:, :, 1])
        assert np.array_equal(high[:, :, 1], high[:, :, 2])


def test_graphite_retains_shadow_tones():
    image = np.full((96, 96, 3), 220, np.uint8)
    image[:, :48] = 35
    result = process(image, 'sketch', intensity=1)
    assert result[:, 64:].mean() - result[:, :32].mean() > 65


@pytest.mark.parametrize('removed_style', ['anime', 'auto'])
def test_removed_styles_are_rejected(client, removed_style):
    assert upload(client, style=removed_style).status_code == 422


def test_classical_only_service(client):
    assert client.get('/api/v1/models').status_code == 404
    assert client.get('/health/ready').json() == {'status': 'ok', 'engine': 'classical'}
    assert {s['id'] for s in client.get('/api/v1/styles').json()['styles']} == {'cartoon', 'comic', 'sketch', 'watercolor'}
    response = upload(client)
    assert response.status_code == 200
    assert response.headers['x-engine'] == 'classical'
    assert 'x-inference-side' not in response.headers
    assert 'x-route' not in response.headers
    assert 'model-status' not in client.get('/').text
