"""Classical CV engines, independent of the HTTP layer."""
import cv2
import numpy as np

QUALITY_LEVELS = ('fast', 'balanced', 'high')

STYLES = {
    'cartoon': {
        'label': 'Classic cartoon',
        'description': 'Perceptual LAB color clustering with soft ink outlines and preserved facial shading',
        'parameters': ['colors', 'intensity', 'quality'],
        'defaults': {'colors': 20, 'intensity': 0.85, 'quality': 'balanced'},
        'controls': {'colors': True},
    },
    'comic': {
        'label': 'Comic book',
        'description': 'Clean comic outlines, boosted contrast and a tighter color palette',
        'parameters': ['colors', 'intensity', 'quality'],
        'defaults': {'colors': 12, 'intensity': 0.8, 'quality': 'balanced'},
        'controls': {'colors': True},
    },
    'sketch': {
        'label': 'Pencil sketch',
        'description': 'Monochrome graphite shading with clean contours and natural tonal depth',
        'parameters': ['intensity', 'quality'],
        'defaults': {'colors': 20, 'intensity': 1.0, 'quality': 'balanced'},
        'controls': {'colors': False},
    },
    'watercolor': {
        'label': 'Watercolor',
        'description': 'Layered color washes, pigment pooling and subtle paper grain',
        'parameters': ['intensity', 'quality'],
        'defaults': {'colors': 10, 'intensity': 0.95, 'quality': 'balanced'},
        'controls': {'colors': False},
    },
}


def _sample_count(quality: str) -> int:
    return {'fast': 8_192, 'balanced': 16_384, 'high': 24_576}[quality]


def _odd(value: int) -> int:
    return value if value % 2 else value + 1


def quantize(image: np.ndarray, colors: int, quality: str = 'balanced') -> np.ndarray:
    """Fit K-means on a reproducible pixel sample; assign in bounded chunks."""
    if quality not in QUALITY_LEVELS:
        raise ValueError('Invalid quality preset')
    pixels = image.reshape(-1, 3)
    rng = np.random.default_rng(42)
    count = min(len(pixels), _sample_count(quality))
    indices = rng.choice(len(pixels), size=count, replace=False)
    sample = pixels[indices].astype(np.float32)
    k = min(colors, len(sample))
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    cv2.setRNGSeed(42)
    _, _, centers = cv2.kmeans(sample, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    result = np.empty_like(pixels)
    for start in range(0, len(pixels), 16_384):
        chunk = pixels[start:start + 16_384].astype(np.float32)
        _, nearest = cv2.batchDistance(chunk, centers, cv2.CV_32F, normType=cv2.NORM_L2SQR, K=1)
        result[start:start + len(chunk)] = np.clip(centers[nearest.ravel()], 0, 255).astype(np.uint8)
    return result.reshape(image.shape)



def _apply_clahe_bgr(image: np.ndarray, clip_limit: float = 2.2) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)



def _soft_ink(gray: np.ndarray, low: int, high: int, strength: float, thickness: int = 1, blur: int = 3) -> np.ndarray:
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blurred, low, high, L2gradient=True)
    if thickness > 1:
        edges = cv2.dilate(edges, np.ones((thickness, thickness), np.uint8), iterations=1)
    edges = cv2.GaussianBlur(edges, (_odd(blur), _odd(blur)), 0).astype(np.float32)
    return np.clip(edges * (strength / 255.0), 0, 0.95)



def detailed_cartoon(image: np.ndarray, colors: int, quality: str) -> np.ndarray:
    """Stylize chroma while retaining tonal structure and using soft ink outlines."""
    smooth = cv2.bilateralFilter(image, 7, 36 if quality == 'fast' else 42, 7)
    lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB)
    palette = quantize(lab, colors, quality)
    mixed = cv2.addWeighted(lab, 0.25, palette, 0.75, 0)
    mixed[:, :, 0] = cv2.addWeighted(lab[:, :, 0], 0.68, palette[:, :, 0], 0.32, 0)
    result = cv2.cvtColor(mixed, cv2.COLOR_LAB2BGR)
    gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)
    ink = _soft_ink(gray, 40, 105, 0.62, thickness=1, blur=3)
    return np.clip(result.astype(np.float32) * (1 - ink[..., None]), 0, 255).astype(np.uint8)



def comic_book(image: np.ndarray, colors: int, quality: str) -> np.ndarray:
    enhanced = _apply_clahe_bgr(image, 2.0)
    sigma = {'fast': (5, 26), 'balanced': (7, 30), 'high': (9, 34)}[quality]
    smooth = cv2.bilateralFilter(enhanced, sigma[0], sigma[1], 9)
    quantized = cv2.cvtColor(quantize(cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB), min(colors, 16), quality), cv2.COLOR_LAB2BGR)
    hsv = cv2.cvtColor(quantized, cv2.COLOR_BGR2HSV)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1].astype(np.float32) * 1.12, 0, 255).astype(np.uint8)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2].astype(np.float32) * 1.03, 0, 255).astype(np.uint8)
    result = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
    median = float(np.median(gray))
    low = max(30, int(0.66 * median))
    high = max(low + 40, int(min(210, 1.33 * median + 28)))
    ink = _soft_ink(gray, low, high, 0.78, thickness=2 if quality == 'high' else 1, blur=5)
    return np.clip(result.astype(np.float32) * (1 - ink[..., None]), 0, 255).astype(np.uint8)



def _working_image(image: np.ndarray, quality: str) -> np.ndarray:
    """Bound costly local filters while preserving aspect ratio."""
    limit = {'fast': 480, 'balanced': 768, 'high': 1280}[quality]
    h, w = image.shape[:2]
    scale = min(1.0, limit / max(h, w))
    if scale == 1:
        return image
    return cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)


def _restore_size(image: np.ndarray, shape: tuple) -> np.ndarray:
    if image.shape[:2] == shape[:2]:
        return image
    return cv2.resize(image, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)


def pencil_sketch(image: np.ndarray, quality: str) -> np.ndarray:
    """Graphite shading and soft, denoised local contours; no binary edge mask."""
    work = _working_image(image, quality)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    smooth = cv2.bilateralFilter(gray, 7, 28, 5).astype(np.float32) / 255
    # Local dark ridges, rather than Canny on contrast-amplified skin texture.
    surround = cv2.GaussianBlur(smooth, (0, 0), max(1.1, max(gray.shape) / 320))
    ridges = np.clip((surround - smooth - 0.018) * 2.4, 0, 0.38)
    # Keep smooth shading in hair, skin and shadows rather than whitening everything.
    shade = np.power(1 - smooth, 1.48)
    # Dodge-like local highlights lift broad shading, while dark ridges remain.
    local_paper = np.clip(smooth / np.maximum(surround, 0.08), 0, 1)
    graphite = 0.985 - 0.61 * shade - 0.13 * (1 - local_paper) - ridges
    # Fine directional graphite texture is confined to shaded areas.
    rng = np.random.default_rng(31)
    grain = rng.normal(0, 1, smooth.shape).astype(np.float32)
    strokes = cv2.filter2D(grain, -1, np.eye(5, dtype=np.float32) / 5)
    graphite += (0.015 + 0.075 * shade) * strokes
    output = np.rint(np.clip(graphite, 0.05, 1) * 255).astype(np.uint8)
    return cv2.cvtColor(_restore_size(output, image.shape), cv2.COLOR_GRAY2BGR)


def watercolor(image: np.ndarray, quality: str) -> np.ndarray:
    """Two-scale color washes with local pigment pooling and paper grain."""
    work = _working_image(image, quality)
    # Two inexpensive, edge-preserving passes instead of full-size mean shift.
    fine = cv2.bilateralFilter(work, 7, 27, 5)
    broad = cv2.bilateralFilter(fine, 11, 63, 9)
    lab = cv2.cvtColor(broad, cv2.COLOR_BGR2LAB).astype(np.float32)
    fine_l = cv2.cvtColor(fine, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    # Light washes, but retain local shading, particularly eyes and lips.
    # Soft stepped wash colors instead of uniform blur or hard posterization.
    for channel, step in enumerate((22, 10, 10)):
        layer = lab[:, :, channel]
        bands = np.rint(layer / step) * step
        lab[:, :, channel] = 0.50 * layer + 0.50 * bands
    lab[:, :, 0] = 0.76 * lab[:, :, 0] + 0.24 * fine_l
    luma = lab[:, :, 0]
    surround = cv2.GaussianBlur(luma, (0, 0), max(1.1, max(luma.shape) / 220))
    pooling = np.clip(surround - luma - 2.5, 0, 26) * 0.60
    lab[:, :, 0] = np.clip(luma + 19 * (1 - luma / 255) - pooling, 0, 255)
    lab[:, :, 1:] = np.clip(128 + (lab[:, :, 1:] - 128) * 1.11, 0, 255)
    wash = cv2.cvtColor(np.rint(lab).astype(np.uint8), cv2.COLOR_LAB2BGR)
    wash = _restore_size(wash, image.shape)
    # Reproducible fine paper tooth, strongest in light washes. Not random speckles.
    rng = np.random.default_rng(74)
    grain = rng.normal(0, 1.0, wash.shape[:2]).astype(np.float32)
    grain = cv2.GaussianBlur(grain, (3, 3), 0.65)
    grain *= 4.0 * (0.35 + 0.65 * cv2.cvtColor(wash, cv2.COLOR_BGR2GRAY) / 255)
    return np.rint(np.clip(wash.astype(np.float32) + grain[..., None], 0, 255)).astype(np.uint8)


def process(image: np.ndarray, style: str, colors: int = 20, intensity: float = 0.85, quality: str = 'balanced') -> np.ndarray:
    if style not in STYLES or not 2 <= colors <= 32 or not 0 <= intensity <= 1 or quality not in QUALITY_LEVELS:
        raise ValueError('Invalid processing settings')
    if intensity == 0:
        return image.copy()
    if style == 'cartoon':
        result = detailed_cartoon(image, colors, quality)
    elif style == 'comic':
        result = comic_book(image, colors, quality)
    elif style == 'sketch':
        result = pencil_sketch(image, quality)
    else:
        result = watercolor(image, quality)
    return cv2.addWeighted(image, 1 - intensity, result, intensity, 0)
