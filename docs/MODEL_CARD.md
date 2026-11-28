# AnimeGANv2 portrait integration (experimental)

- Model: `face_paint_512_v2_0.onnx`, pretrained image-to-image generator; not trained by this project.
- Source: https://huggingface.co/akhaliq/AnimeGANv2-ONNX/blob/main/face_paint_512_v2_0.onnx (revision `980ee34`). SHA-256: `1381b17ed988e14a1f3cf8954d88073c0884ff4b70128ebe599f0d6021bca63e`.
- Related implementation: https://github.com/bryandlee/animegan2-pytorch (MIT software license); ONNX conversion reference https://github.com/Kazuhito00/AnimeGANv2-ONNX-Sample.
- Original AnimeGANv2 upstream terms: https://github.com/TachibanaYoshino/AnimeGANv2 — restrict use to non-commercial purposes. The mirror does not explicitly establish independent rights to the checkpoint. Review all relevant terms; do not redistribute weights or deploy commercially without permission. Public neural deployment is disabled by default; confirm rights before enabling it.
- Input/output: RGB float32 NCHW, 512 × 512, normalized to [-1,1]. Preserve aspect ratio using padding, then crop and resize. Export resolution is not inference resolution; larger outputs do not contain new neural detail.
- CPU execution, one loaded session per worker, bounded threads and one simultaneous neural request. Classical functionality survives missing dependency, invalid weights or load failure.
- Limitations: may alter identity-related visual details, produce artifacts on unusual lighting, full-body compositions or non-portrait scenes. It is an artistic transformation, not a faithful reconstruction. No quality or fairness claims have been established.

## Local installation

From repository root, with the virtual environment active:

```bash
python -m pip install -r backend/requirements-neural.txt
python scripts/download_anime_model.py --accept-noncommercial
export ENABLE_NEURAL=1
python -m uvicorn backend.app.main:app --port 8000
```

Review terms before running the download command. The app checks the checksum again when loading. See `/api/v1/models` for readiness. Restart after changing settings. For PowerShell use `$env:ENABLE_NEURAL='1'`. Keep `models/*.onnx` out of Git. Hosted classical demo does not need ONNX Runtime or weights.

## Verification

Run `python -m pytest backend/tests -q`. Fake-session tests cover the tensor and API contract. Optional real-model smoke test runs only when weights and ONNX Runtime are available; report actual local results and visually assess licensed photos before making CV claims.
