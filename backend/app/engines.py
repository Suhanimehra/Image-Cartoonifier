"""Classical CV engines, independent of the HTTP layer."""
import cv2
import numpy as np

STYLES = {
    'cartoon': {'label': 'Classic cartoon', 'description': 'Perceptual LAB color clustering, gentle smoothing and detail-preserving soft outlines', 'parameters': ['colors', 'intensity']},
    'comic': {'label': 'Comic book', 'description': 'Canny outlines and quantized colors', 'parameters': ['colors', 'intensity']},
    'sketch': {'label': 'Pencil sketch', 'description': 'Grayscale dodge blending', 'parameters': ['intensity']},
    'watercolor': {'label': 'Watercolor', 'description': 'Edge-preserving artistic stylization', 'parameters': ['intensity']},
}


def quantize(image: np.ndarray, colors: int) -> np.ndarray:
    """Fit K-means on a reproducible pixel sample; assign in bounded chunks."""
    pixels = image.reshape(-1, 3)
    rng = np.random.default_rng(42)
    count = min(len(pixels), 16_384)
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



def detailed_cartoon(image: np.ndarray, colors: int) -> np.ndarray:
    """Stylize chroma while retaining tonal structure and using soft ink outlines."""
    smooth = cv2.bilateralFilter(image, 7, 40, 7)
    lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB)
    palette = quantize(lab, colors)
    # Luminance carries most fine structure; keep more of it than chroma.
    mixed = cv2.addWeighted(lab, 0.25, palette, 0.75, 0)
    mixed[:, :, 0] = cv2.addWeighted(lab[:, :, 0], 0.65, palette[:, :, 0], 0.35, 0)
    result = cv2.cvtColor(mixed, cv2.COLOR_LAB2BGR)
    # Use soft, thin ink strokes instead of replacing edge pixels with black.
    gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(gray, 45, 110, L2gradient=True)
    ink = cv2.GaussianBlur(edges, (3, 3), 0).astype(np.float32) * (0.7 / 255)
    return np.clip(result.astype(np.float32) * (1 - ink[..., None]), 0, 255).astype(np.uint8)


def process(image: np.ndarray, style: str, colors: int = 20, intensity: float = 0.85) -> np.ndarray:
    if style not in STYLES or not 2 <= colors <= 32 or not 0 <= intensity <= 1:
        raise ValueError('Invalid processing settings')
    if intensity == 0:
        return image.copy()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if style == 'cartoon':
        result = detailed_cartoon(image, colors)
    elif style == 'comic':
        # Retain the bold, intentionally high-contrast comic style.
        smooth = cv2.bilateralFilter(image, 9, 300, 300)
        color = quantize(smooth, colors)
        edges = cv2.bitwise_not(cv2.dilate(cv2.Canny(gray, 70, 150), np.ones((2, 2), np.uint8)))
        result = cv2.bitwise_and(color, color, mask=edges)
    elif style == 'sketch':
        blur = cv2.GaussianBlur(255 - gray, (21, 21), 0)
        result = cv2.cvtColor(cv2.divide(gray, 255 - blur, scale=256), cv2.COLOR_GRAY2BGR)
    else:
        result = cv2.stylization(image, sigma_s=60, sigma_r=0.45)
    return cv2.addWeighted(image, 1 - intensity, result, intensity, 0)
