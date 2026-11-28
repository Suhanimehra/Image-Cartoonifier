"""Validated settings for the stateless image service."""
import os
from dataclasses import dataclass


def integer(name: str, default: int, minimum: int, maximum: int) -> int:
    value = int(os.getenv(name, str(default)))
    if not minimum <= value <= maximum:
        raise ValueError(f'{name} must be between {minimum} and {maximum}')
    return value


@dataclass(frozen=True)
class Settings:
    max_upload: int = 8 * 1024 * 1024
    max_pixels: int = 12_000_000
    max_side: int = 2048
    concurrency: int = 1
    requests_per_minute: int = 20
    neural_enabled: bool = False
    neural_threads: int = 2
    neural_variant: str = 'v2'

    @classmethod
    def from_env(cls):
        variant = os.getenv('NEURAL_MODEL', 'v2')
        if variant not in ('v2', 'v3'):
            raise ValueError('NEURAL_MODEL must be v2 or v3')
        return cls(
            max_upload=integer('MAX_UPLOAD_BYTES', 8 * 1024 * 1024, 1024, 16 * 1024 * 1024),
            max_pixels=integer('MAX_IMAGE_PIXELS', 12_000_000, 64, 25_000_000),
            max_side=integer('MAX_OUTPUT_SIDE', 2048, 256, 2048),
            concurrency=integer('PROCESSING_CONCURRENCY', 1, 1, 4),
            requests_per_minute=integer('REQUESTS_PER_MINUTE', 20, 1, 600),
            neural_enabled=os.getenv('ENABLE_NEURAL', '0') == '1',
            neural_threads=integer('NEURAL_THREADS', 2, 1, 4),
            neural_variant=variant,
        )
