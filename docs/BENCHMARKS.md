# Benchmark protocol

```bash
# Synthetic smoke benchmark
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.compare_kmeans --side 512 --repeats 5
# Real image (use licensed or personally owned samples)
python -m benchmarks.compare_kmeans --image photo.jpg --side 512 --repeats 5 --output result.json
```

The benchmark compares quantization only, using the same bilateral-smoothed input. The legacy baseline uses all pixels, 10 attempts and random centers; the sampled implementation uses 3 attempts and k-means++. The result therefore reflects the combined optimization, not sampling in isolation. The script records median and p95 wall-clock latency and source-color MAE. MAE is not cartoon quality. Synthetic random pixels are useful for exercising the benchmark, not demonstrating photo stylization quality.

Before making CV claims, evaluate diverse licensed portraits, landscapes and buildings with fixed hardware, software, resolution, warmup and repeat counts. Record end-to-end latency and peak process memory as separate measurements; inspect outputs and evaluate human preference. Use enough repeats for meaningful p95 estimates and report software/runtime and hardware. No real-photo benchmark or deployment measurements are supplied by this patch.
