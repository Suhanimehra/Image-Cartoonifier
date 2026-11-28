"""Validate decoded image dimensions before allocating pixel arrays."""
from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import Settings


class ImageError(ValueError):
    pass


def decode_image(data: bytes, settings: Settings, max_side: int) -> np.ndarray:
    if not data:
        raise ImageError('The image is empty.')
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in {'JPEG', 'PNG', 'WEBP'}:
                raise ImageError('Supported image formats: JPEG, PNG and WebP.')
            if getattr(image, 'n_frames', 1) != 1:
                raise ImageError('Animated images are not supported.')
            width, height = image.size
            if min(width, height) < 8 or width * height > settings.max_pixels:
                raise ImageError('Image dimensions exceed the allowed limits or are too small.')
            image.load()
            image = ImageOps.exif_transpose(image)
            image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            if 'A' in image.getbands() or 'transparency' in image.info:
                rgba = image.convert('RGBA')
                background = Image.new('RGBA', rgba.size, 'white')
                background.alpha_composite(rgba)
                image = background.convert('RGB')
            else:
                image = image.convert('RGB')
            return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    except ImageError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ImageError('The image is corrupt, invalid or too large.') from exc


def encode_image(image: np.ndarray, output_format: str) -> tuple[bytes, str]:
    extensions = {'png': ('.png', 'image/png'), 'jpeg': ('.jpg', 'image/jpeg'), 'webp': ('.webp', 'image/webp')}
    extension, mime = extensions[output_format]
    params = { 'png': [cv2.IMWRITE_PNG_COMPRESSION, 3], 'jpeg': [cv2.IMWRITE_JPEG_QUALITY, 92], 'webp': [cv2.IMWRITE_WEBP_QUALITY, 92] }
    success, result = cv2.imencode(extension, image, params[output_format])
    if not success:
        raise RuntimeError('Image encoding failed')
    return result.tobytes(), mime
