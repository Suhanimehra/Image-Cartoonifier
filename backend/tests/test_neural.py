from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.app import neural
from backend.app.config import Settings
from backend.app.main import create_app


class IdentitySession:
    def get_inputs(self):
        return [SimpleNamespace(name='input', shape=[1, 3, 512, 512], type='tensor(float)')]

    def get_outputs(self):
        return [SimpleNamespace(name='output', shape=[1, 3, 512, 512], type='tensor(float)')]

    def run(self, names, inputs):
        assert names == ['output']
        tensor = inputs['input']
        assert tensor.dtype == np.float32 and tensor.shape == (1, 3, 512, 512)
        assert tensor.flags.c_contiguous and tensor.min() >= -1 and tensor.max() <= 1
        return [tensor]


@pytest.mark.parametrize('shape', [(80, 32, 3), (32, 80, 3), (32, 32, 3), (8, 2048, 3)])
def test_tensor_roundtrip(shape):
    image = np.zeros(shape, dtype=np.uint8)
    image[:] = (10, 100, 240)
    engine = neural.AnimeEngine(IdentitySession())
    result = engine.generate(image, 1.0)
    assert result.shape == image.shape and result.dtype == np.uint8
    assert np.max(np.abs(result.astype(int) - image.astype(int))) <= 1
    assert np.array_equal(engine.generate(image, 0), image)


def test_invalid_model_output():
    with pytest.raises(ValueError):
        neural.postprocess(np.full((1, 3, 512, 512), np.nan, np.float32), (0, 0, 512, 512), (32, 32, 3))


def test_corrupt_weights(tmp_path):
    file = tmp_path / 'model.onnx'
    file.write_bytes(b'not a model')
    with pytest.raises(ValueError, match='checksum'):
        neural.verified_weights(file)


def photo():
    stream = BytesIO()
    Image.new('RGB', (80, 64), 'orange').save(stream, format='PNG')
    return {'image': ('photo.png', stream.getvalue(), 'image/png')}


def test_disabled_neural_keeps_classical():
    with TestClient(create_app(Settings())) as client:
        assert client.get('/api/v1/models').json()['models'][0]['status'] == 'disabled'
        assert client.post('/api/v1/process', files=photo(), data={'style': 'anime'}).status_code == 503
        assert client.post('/api/v1/process', files=photo()).status_code == 200


def test_ready_neural_route(monkeypatch):
    monkeypatch.setattr('backend.app.main.load_engine', lambda *_: (neural.AnimeEngine(IdentitySession()), 'ready'))
    with TestClient(create_app(Settings(neural_enabled=True))) as client:
        anime = next(s for s in client.get('/api/v1/styles').json()['styles'] if s['id'] == 'anime')
        assert anime['controls']['quality'] is False
        assert 'quality' not in anime['parameters']
        response = client.post('/api/v1/process', files=photo(), data={'style': 'anime', 'quality': 'high'})
        assert response.status_code == 200
        assert response.headers['x-quality'] == 'fixed'
        assert response.headers['x-engine'] == 'animeganv2'
        assert response.headers['x-inference-side'] == '512'
        assert Image.open(BytesIO(response.content)).size == (80, 64)


def test_real_checkpoint_if_installed():
    if not (neural.MODEL_DIR / neural.MODEL_FILENAME).exists():
        pytest.skip('Optional checkpoint is not installed')
    pytest.importorskip('onnxruntime')
    engine, status = neural.load_engine(True, 2)
    assert status == 'ready'
    output = engine.generate(np.full((120, 80, 3), 127, np.uint8), 1)
    assert output.shape == (120, 80, 3)


class IdentityV3Session:
    def get_inputs(self):
        return [SimpleNamespace(name='input', shape=[1, 'height', 'width', 3], type='tensor(float)')]

    def get_outputs(self):
        return [SimpleNamespace(name='output', shape=[1, 'height', 'width', 3], type='tensor(float)')]

    def run(self, names, inputs):
        tensor = inputs['input']
        assert names == ['output'] and tensor.shape == (1, 512, 512, 3)
        assert tensor.dtype == np.float32 and tensor.flags.c_contiguous
        assert tensor.min() >= -1 and tensor.max() <= 1
        return [tensor]


def test_v3_roundtrip():
    image = np.full((80, 32, 3), (10, 100, 240), np.uint8)
    engine = neural.AnimeV3Engine(IdentityV3Session())
    assert np.array_equal(engine.generate(image, 1), image)
    assert np.array_equal(engine.generate(image, 0), image)
    with pytest.raises(ValueError, match='NHWC'):
        neural.AnimeV3Engine(IdentitySession())


def test_v3_api(monkeypatch):
    def load(enabled, threads, variant):
        assert enabled and variant == 'v3'
        return neural.AnimeV3Engine(IdentityV3Session()), 'ready'
    monkeypatch.setattr('backend.app.main.load_engine', load)
    with TestClient(create_app(Settings(neural_enabled=True, neural_variant='v3'))) as client:
        assert client.get('/api/v1/models').json()['models'][0]['id'] == neural.V3_ID
        response = client.post('/api/v1/process', files=photo(), data={'style': 'anime'})
        assert response.status_code == 200
        assert response.headers['x-engine'] == 'animeganv3'
        assert Image.open(BytesIO(response.content)).size == (80, 64)


def test_real_v3_checkpoint_if_installed():
    if not (neural.MODEL_DIR / neural.V3_FILENAME).exists():
        pytest.skip('Optional v3 checkpoint is not installed')
    pytest.importorskip('onnxruntime')
    engine, status = neural.load_engine(True, 2, 'v3')
    assert status == 'ready'
    assert engine.generate(np.full((120, 80, 3), 127, np.uint8), 1).shape == (120, 80, 3)
