# Roadmap

| Phase | Scope | Status |
| --- | --- | --- |
| P0 | Modular API, bounded uploads, safe responses, tests, container and docs | Implemented in patch; deployment pending |
| P1 | Classical styles, sampled K-means, configurable parameters | Initial implementation; real-photo benchmarks and further tuning pending |
| P2 | Licensed pretrained neural stylization, model integrity, ONNX evaluation | Planned |
| P3 | React/TypeScript studio, comparison slider, examples, accessibility/E2E tests | Planned; functional same-origin HTML studio exists |
| P4 | Real-photo evaluation, dependency audit, load testing, CI and verified public release | Planned; CI config and benchmark harness exist |

Do not claim GAN training, measured performance improvement or live deployment before verification. Select a neural model only after reviewing code and weight licenses and testing CPU memory/latency. Keep classical service available if neural inference is too costly.

P2 initial milestone: optional AnimeGANv2 CPU integration, checksum-verified installer, model status and UI selection. Real-checkpoint smoke test and quality/latency validation on target hardware are required before closing P2. Public deployment remains classical until licensing and resource checks are complete.
