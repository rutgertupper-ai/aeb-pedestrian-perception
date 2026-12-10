#!/usr/bin/env python3
"""Generate the synthetic dataset metadata, label audit, KPI results and model
manifest used by this demo. Deterministic (seeded) so re-runs are reproducible.

Usage: python tools/generate_synthetic_data.py
"""
from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aeb_pd.integrity import sha256_file, sign_manifest  # noqa: E402

SEED = 26262
OUT = ROOT / "data" / "synthetic"
DEMO_SIGNING_KEY = b"demo-signing-key-not-a-secret"


def weighted(rng: random.Random, options: dict[str, float]) -> str:
    return rng.choices(list(options), weights=list(options.values()))[0]


def dataset_manifest(rng: random.Random, n: int = 2400) -> list[dict]:
    regions = {"DE": 26, "FR": 10, "ES": 8, "IT": 8, "SE": 6, "PL": 7, "CZ": 6, "CN": 17, "US": 7, "MX": 5}
    rows = []
    for i in range(n):
        seq = i // 40
        row_rng = random.Random(SEED * 7919 + seq)  # attributes stable within a sequence
        lighting = weighted(row_rng, {"day": 58, "dusk": 12, "night_lit": 18, "night_unlit": 12})
        rows.append({
            "frame_id": f"F{i:06d}",
            "sequence_id": f"SEQ{seq:04d}",
            "region": weighted(row_rng, regions),
            "road_type": weighted(row_rng, {"urban": 55, "suburban": 25, "rural": 12, "parking": 8}),
            "lighting": lighting,
            "weather": weighted(row_rng, {"clear": 55, "overcast": 22, "rain": 14, "fog": 4, "snow": 5}),
            "camera_sku": weighted(row_rng, {"FC-GEN3-A": 70, "FC-GEN3-B": 30}),
            "pedestrian_count": rng.choice([1, 1, 1, 2, 2, 3, 4, 6]),
            "age_group": weighted(rng, {"adult": 72, "child": 16, "elderly": 12}),
            "mobility_aid": weighted(rng, {"none": 94, "wheelchair": 2, "stroller": 2.5, "walker": 1.5}),
            "occlusion_pct": weighted(rng, {"0": 55, "25": 25, "50": 14, "75": 6}),
            "distance_m": round(rng.uniform(2.0, 60.0), 1),
            "clothing_contrast": weighted(rng, {"high": 70, "low": 30}),
            "label_source": weighted(rng, {"human": 65, "auto_reviewed": 35}),
            "split": weighted(rng, {"train": 70, "val": 15, "test": 15}),
        })
    return rows


def label_audit(rng: random.Random, n: int = 400) -> list[dict]:
    rows = []
    for i in range(n):
        iou = min(1.0, max(0.0, rng.gauss(0.90, 0.04)))
        if rng.random() < 0.004:  # rare genuine disagreements
            iou = rng.uniform(0.1, 0.45)
        rows.append({"box_id": f"B{i:05d}", "frame_id": f"F{rng.randrange(2400):06d}",
                     "annotator_a": f"ANN-{rng.randrange(1, 13):02d}", "annotator_b": f"ANN-{rng.randrange(13, 25):02d}",
                     "iou": round(iou, 4)})
    return rows


SCENARIOS = [
    # id, description, lighting, speed_kph, runs, target recall
    ("CPFA-50-D", "Adult crossing from far side, 50% impact point", "day", 40, 400, 0.997),
    ("CPNA-25-D", "Adult crossing from near side, 25% impact point", "day", 30, 400, 0.995),
    ("CPNA-75-D", "Adult crossing from near side, 75% impact point", "day", 50, 400, 0.995),
    ("CPLA-50-D", "Adult walking longitudinally in lane, 50% overlap", "day", 60, 400, 0.993),
    ("CPNC-50-D", "Child running from behind parked cars", "day", 30, 300, 0.973),
    ("CPFA-50-N", "Adult crossing from far side, street-lit", "night_lit", 40, 300, 0.985),
    ("CPNA-25-N", "Adult crossing from near side, unlit road", "night_unlit", 30, 300, 0.968),
    ("CPLA-50-N", "Adult walking longitudinally, unlit road", "night_unlit", 50, 300, 0.972),
    ("CPNC-50-N", "Child running from behind parked cars, street-lit", "night_lit", 30, 200, 0.955),
]


def kpi_results(rng: random.Random) -> dict:
    scenarios = []
    for sid, desc, light, v, runs, p in SCENARIOS:
        detected = sum(1 for _ in range(runs) if rng.random() < p)
        scenarios.append({"scenario_id": sid, "description": desc, "lighting": light, "ego_speed_kph": v,
                          "runs": runs, "detected": detected, "recall": round(detected / runs, 4)})
    return {
        "model_version": "pd-net 1.0.0",
        "dataset": "synthetic-test-split",
        "scenarios": scenarios,
        "shadow_mode": {"fleet_km": 4_200_000, "false_activations": 3, "false_activations_per_1e6_km": round(3 / 4.2, 3)},
        "latency_ms": {"p50": 61.4, "p95": 78.9, "p99": 88.2, "max": 97.5},
    }


def model_artifacts(rng: random.Random) -> None:
    model = ROOT / "models" / "pd_net_v1.0.0.weights"
    model.write_bytes(bytes(rng.randrange(256) for _ in range(4096)))  # synthetic placeholder weights
    manifest = {
        "model_name": "pd-net",
        "model_version": "1.0.0",
        "architecture": "single-stage anchor-free detector, ResNet-18 backbone, INT8",
        "input": "1920x1080 RGB, front camera FC-GEN3",
        "training_dataset": "synthetic-train-split (data/synthetic/dataset_manifest.csv)",
        "score_threshold": 0.35,
        "nms_iou": 0.5,
        "ood_energy_threshold": -4.0,
        "sha256": sha256_file(model),
    }
    manifest["signature"] = sign_manifest(manifest, DEMO_SIGNING_KEY)
    (ROOT / "models" / "model_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    rng = random.Random(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "dataset_manifest.csv", dataset_manifest(rng))
    write_csv(OUT / "label_audit.csv", label_audit(rng))
    write_csv(OUT / "scenario_catalog.csv", [
        {"scenario_id": s[0], "description": s[1], "lighting": s[2], "ego_speed_kph": s[3], "runs": s[4]} for s in SCENARIOS
    ])
    (OUT / "kpi_results.json").write_text(json.dumps(kpi_results(rng), indent=2) + "\n")
    model_artifacts(rng)
    print(f"Synthetic data written to {OUT.relative_to(ROOT)} and models/")


if __name__ == "__main__":
    main()
