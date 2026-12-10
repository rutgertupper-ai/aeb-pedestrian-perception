# aeb-pedestrian-perception

Camera-based pedestrian perception and decision logic for Automatic Emergency
Braking (AEB). A single-stage DNN detects pedestrians in the front camera
image; tracking, time-to-collision, radar plausibility and an arbiter turn the
detections into warning, partial-braking and full-braking requests. Runtime
monitors supervise the operational design domain (ODD), out-of-distribution
inputs, latency and model integrity.

> **Synthetic content.** Everything in this repository (code, data, model,
> results) was generated for a demonstration. It contains no Volkswagen Group
> code, data or requirements.

## Layout

| Path | Contents |
|---|---|
| `src/aeb_pd/` | Pipeline modules (see `docs/ARCHITECTURE.md`) |
| `tests/` | pytest unit tests |
| `data/synthetic/` | Dataset manifest (2,400 frames), label audit, scenario catalog, KPI results |
| `models/` | Placeholder model weights and signed model manifest |
| `tools/generate_synthetic_data.py` | Regenerates `data/` and `models/` (deterministic) |
| `.github/workflows/ci.yml` | Tests, CycloneDX SBOM, optional build report to Ketryx |

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest
```
