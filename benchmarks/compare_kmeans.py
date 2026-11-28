"""Compare the original full-pixel K-means against sampled quantization.
Run from the repository root: python -m benchmarks.compare_kmeans --image photo.jpg
"""
import argparse
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np

from backend.app.config import Settings
from backend.app.engines import quantize
from backend.app.images import decode_image


def baseline(image, k):
    pixels = image.reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    cv2.setRNGSeed(42)
    _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    return centers.astype(np.uint8)[labels.ravel()].reshape(image.shape)


def measure(fn, image, k, repeats):
    times = []
    output = fn(image, k)  # warmup
    for _ in range(repeats):
        start = time.perf_counter()
        output = fn(image, k)
        times.append((time.perf_counter() - start) * 1000)
    return {'median_ms': round(float(np.median(times)), 2), 'p95_ms': round(float(np.percentile(times,95)), 2),
            'source_color_mae': round(float(np.abs(output.astype(np.float32)-image).mean()), 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, help='Local, appropriately licensed evaluation image')
    parser.add_argument('--side', type=int, choices=[256,512,1024], default=512)
    parser.add_argument('--repeats', type=int, choices=range(1,21), default=5)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    settings = Settings()
    if args.image:
        if args.image.stat().st_size > settings.max_upload:
            parser.error('Image exceeds upload limit')
        image = decode_image(args.image.read_bytes(), settings, args.side)
    else:
        rng = np.random.default_rng(42)
        image = rng.integers(0,256,(args.side,args.side,3),dtype=np.uint8)
    image = cv2.bilateralFilter(image, 9, 300, 300)
    report = {'input': 'local image' if args.image else 'synthetic random pixels (not a photo-quality evaluation)',
              'shape': list(image.shape), 'colors':8,'repeats':args.repeats,
              'python':platform.python_version(), 'platform':platform.platform(), 'opencv':cv2.__version__, 'numpy':np.__version__,
              'baseline':measure(baseline,image,8,args.repeats), 'sampled':measure(quantize,image,8,args.repeats)}
    report['median_speedup'] = round(report['baseline']['median_ms']/max(report['sampled']['median_ms'],0.01),2)
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        args.output.write_text(text+'\n')


if __name__ == '__main__':
    main()
