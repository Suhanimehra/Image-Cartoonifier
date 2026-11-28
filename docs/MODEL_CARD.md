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

## Experimental alternative: AnimeGANv3 JP-face

The optional `NEURAL_MODEL=v3` setting selects an alternative portrait checkpoint, not a guaranteed quality or speed upgrade. The v2 model remains the default. Source: https://huggingface.co/vumichien/AnimeGANv3_JP_face (revision `558481a522604ef620fedb6712bba6c410705dbc`, SHA-256 `1e5f85aa230c64df96278b26bf51bc75d4327156e2f8606e613fa1574d8a6fff`). Upstream: https://github.com/TachibanaYoshino/AnimeGANv3. The model card and upstream restrict use to non-commercial purposes despite the mirror's metadata label. Review terms before downloading; public deployment remains disabled by default.

Run `python scripts/download_anime_model.py --model v3 --accept-noncommercial`, set `ENABLE_NEURAL=1`, `NEURAL_MODEL=v3` and restart. The adapter expects RGB float32 NHWC [-1,1] input/output, with a 512-square padded canvas; startup validates the actual tensor contract and runs a smoke inference. A failed initialization leaves classical processing available. To revert, set `NEURAL_MODEL=v2` and restart. Both model files may remain installed; only the selected checkpoint is loaded.

Compare identical original images at intensity 1.0, then at 0.85. Measure several warm requests with the same output resolution, thread count and format; record median latency and subjective portrait quality. Neither the real v3 checkpoint nor its quality or latency has been verified in the development sandbox. Do not advertise the experimental model as production-validated until the local smoke test and visual comparison succeed.
