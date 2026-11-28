"""Optional portrait GAN inference; weights must be installed explicitly."""
import hashlib
import logging
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger('toonvision.neural')
MODEL_ID = 'animeganv2-face-paint-v2'
MODEL_FILENAME = 'face_paint_512_v2_0.onnx'
MODEL_SHA256 = '1381b17ed988e14a1f3cf8954d88073c0884ff4b70128ebe599f0d6021bca63e'
MODEL_URL = 'https://huggingface.co/akhaliq/AnimeGANv2-ONNX/resolve/980ee34/face_paint_512_v2_0.onnx'
MODEL_DIR = Path(__file__).resolve().parents[2] / 'models'
SIZE = 512
MAX_MODEL_BYTES = 16 * 1024 * 1024


class NeuralUnavailable(RuntimeError):
    pass


def verified_weights(path: Path) -> bytes:
    with path.open('rb') as stream:
        data = stream.read(MAX_MODEL_BYTES + 1)
    if len(data) > MAX_MODEL_BYTES or hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise ValueError('Model checksum mismatch; use the documented checkpoint.')
    return data


def preprocess(image: np.ndarray):
    """Fit within a square without stretching; pad with replicated borders."""
    h, w = image.shape[:2]
    scale = SIZE / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    top, left = (SIZE - nh) // 2, (SIZE - nw) // 2
    padded = cv2.copyMakeBorder(resized, top, SIZE - nh - top, left, SIZE - nw - left, cv2.BORDER_REPLICATE)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = np.ascontiguousarray((rgb.astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)[None])
    return tensor, (top, left, nh, nw)


def postprocess(output: np.ndarray, crop, shape):
    if output.shape != (1, 3, SIZE, SIZE) or not np.issubdtype(output.dtype, np.floating) or not np.isfinite(output).all():
        raise ValueError('Unexpected neural output tensor')
    rgb = np.rint((np.clip(output[0].transpose(1, 2, 0), -1, 1) + 1) * 127.5).astype(np.uint8)
    top, left, h, w = crop
    bgr = cv2.cvtColor(rgb[top:top+h, left:left+w], cv2.COLOR_RGB2BGR)
    return cv2.resize(bgr, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)


class AnimeEngine:
    def __init__(self, session):
        self.session = session
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError('Expected a single-input, single-output model')
        for info in (inputs[0], outputs[0]):
            if info.type != 'tensor(float)' or len(info.shape) != 4 or any(isinstance(a, int) and a != b for a, b in zip(info.shape, (1, 3, SIZE, SIZE))):
                raise ValueError('Expected float32 NCHW AnimeGAN model')
        self.input_name, self.output_name = inputs[0].name, outputs[0].name

    def generate(self, image, intensity):
        if intensity == 0:
            return image.copy()
        tensor, crop = preprocess(image)
        output = self.session.run([self.output_name], {self.input_name: tensor})[0]
        result = postprocess(output, crop, image.shape)
        # Keep the learned structure; moderate color drift against source chroma.
        source_lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        stylized_lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)
        stylized_lab[:, :, 1:] = cv2.addWeighted(stylized_lab[:, :, 1:], 0.72, source_lab[:, :, 1:], 0.28, 0)
        # Inject only a bounded amount of denoised luminance detail, not raw edges.
        source_l = cv2.GaussianBlur(source_lab[:, :, 0], (3, 3), 0.65).astype(np.float32)
        detail = np.clip(source_l - cv2.GaussianBlur(source_l, (0, 0), 2.0), -12, 12)
        stylized_lab[:, :, 0] = np.rint(np.clip(stylized_lab[:, :, 0].astype(np.float32) + 0.28 * detail, 0, 255)).astype(np.uint8)
        refined = cv2.cvtColor(stylized_lab, cv2.COLOR_LAB2BGR)
        return cv2.addWeighted(image, 1 - intensity, refined, intensity, 0)


def load_engine(enabled: bool, threads: int):
    if not enabled:
        return None, 'disabled'
    try:
        import onnxruntime as ort
        weights = verified_weights(MODEL_DIR / MODEL_FILENAME)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        session = ort.InferenceSession(weights, sess_options=options, providers=['CPUExecutionProvider'])
        engine = AnimeEngine(session)
        # Validate actual inference before advertising readiness.
        engine.generate(np.zeros((32, 32, 3), dtype=np.uint8), 1.0)
        return engine, 'ready'
    except Exception:
        logger.exception('Optional neural engine could not start; classical engine remains available')
        return None, 'unavailable'
