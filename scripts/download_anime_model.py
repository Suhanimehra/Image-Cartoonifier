"""Explicit, checksum-verified download for a non-commercial local demo."""
import argparse
import hashlib
from pathlib import Path
import sys
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.app.neural import MODEL_DIR, MODEL_FILENAME, MODEL_SHA256, MODEL_URL, MAX_MODEL_BYTES, V3_FILENAME, V3_SHA256, V3_URL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--accept-noncommercial', action='store_true', help='Confirm you reviewed upstream terms and are using the model non-commercially.')
    parser.add_argument('--model', choices=('v2', 'v3'), default='v2')
    args = parser.parse_args()
    if not args.accept_noncommercial:
        parser.error('Review docs/MODEL_CARD.md and explicitly accept the non-commercial restriction.')
    MODEL_DIR.mkdir(exist_ok=True)
    filename, checksum, url = (V3_FILENAME, V3_SHA256, V3_URL) if args.model == 'v3' else (MODEL_FILENAME, MODEL_SHA256, MODEL_URL)
    destination = MODEL_DIR / filename
    with urlopen(url, timeout=60) as response:
        data = response.read(MAX_MODEL_BYTES + 1)
    if len(data) > MAX_MODEL_BYTES or hashlib.sha256(data).hexdigest() != checksum:
        raise SystemExit('Download rejected: model checksum or size mismatch.')
    temp = destination.with_suffix('.part')
    try:
        temp.write_bytes(data)
        temp.replace(destination)
    finally:
        temp.unlink(missing_ok=True)
    print(f'Verified checkpoint saved to {destination}')


if __name__ == '__main__':
    main()
