#!/usr/bin/env python3
"""
Re-plot the METEORCAM detection-probability surface for the paper and give the
fitted logistic parameters with bootstrap uncertainties.

It reads the batch summary written by
``Mars_detection1_from_satellite_with_synthetic.py`` (``Mars_detection_batch_summary.pkl``),
which holds the original events, the synthetic speed-sweep events and the fitted
models. Nothing is re-simulated.

Outputs (in --output-dir):
  <prefix>_surface.png / .pdf  paper-style surface (no title, large labels)
  <prefix>_logistic_bootstrap.json / .txt
      logistic coefficients, x = b_v/b_m, the 50% threshold m v^x and the 50%
      mass at selected speeds, each with 16/50/84 percentiles from a bootstrap
      over the simulated cases.

Example
-------
python Mars_replot_detection_surface.py \
    --batch-summary ".../METEORCAM/All/10FPS/Mars_detection_batch_summary.pkl" \
    --which synthetic --output-dir ".../METEORCAM/paper_figures" --bootstrap 1000
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

import Mars_detection1_from_satellite_with_synthetic as det


def logistic_threshold(model: dict) -> dict:
    """Return b_m, b_v, x and the 50% proxy threshold m v^x [kg (km/s)^x]."""
    lm = model["camera_logistic_model"]
    c0, c1, c2 = lm["coefficients"]
    mu_m, mu_v = lm["feature_center"]
    s_m, s_v = lm["feature_scale"]
    b_m = c1/s_m
    b_v = c2/s_v
    # P = 0.5 where c0 + b_m (log m - mu_m) + b_v (log v - mu_v) = 0
    const = c0 - b_m*mu_m - b_v*mu_v
    x = b_v/b_m
    log_thr = -const/b_m
    return {"b_log10_mass": b_m, "b_log10_speed": b_v, "x": x,
            "constant": const, "threshold_kg_kms_x": 10.0**log_thr}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch-summary", required=True)
    ap.add_argument("--which", choices=["synthetic", "original"], default="synthetic",
                    help="synthetic = original events + speed sweep (paper); original = 33 cases only")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--prefix", default="METEORCAM_detection")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--speeds-kms", default="10,20,30,40,55")
    args = ap.parse_args()

    with open(args.batch_summary, "rb") as fh:
        summary = pickle.load(fh)
    events = list(summary["events"])
    if args.which == "synthetic":
        records = events + list(summary["synthetic_events"])
        model = summary["synthetic_detection_likelihood_model"]
    else:
        records = events
        model = summary["detection_likelihood_model"]
    minimum_frames = int(model.get("minimum_detected_frames", 10))

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    det.plot_detection_likelihood_surface(
        records, model, out/f"{args.prefix}_surface.png",
        limiting_apparent_magnitude=4.0, paper_style=True,
    )

    nominal = logistic_threshold(model)
    speeds = [float(v) for v in args.speeds_kms.split(",")]
    def m50(th):
        return {f"{v:g}": th["threshold_kg_kms_x"]/v**th["x"] for v in speeds}

    rng = np.random.default_rng(args.seed)
    boot = []
    n = len(records)
    # Resample whole parent fireballs: the mass copies and speed-sweep copies of
    # one event are not independent of it.
    parents: dict[str, list[int]] = {}
    for i, r in enumerate(records):
        parents.setdefault(str(r.get("source_event_name") or r.get("event_name")), []).append(i)
    names = sorted(parents)
    for _ in range(int(args.bootstrap)):
        draw = rng.integers(0, len(names), len(names))
        sample = [records[i] for j in draw for i in parents[names[j]]]
        try:
            fit = det.fit_detection_likelihood_model(sample, minimum_detected_frames=minimum_frames)
            if "camera_logistic_model" not in fit:
                continue
            boot.append(logistic_threshold(fit))
        except Exception:
            continue

    def pct(values):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        return [float(x) for x in np.percentile(values, [16, 50, 84])] if values.size else None

    result = {
        "batch_summary": str(args.batch_summary),
        "which": args.which,
        "cases": n,
        "parent_fireballs": len(names),
        "bootstrap_unit": "parent fireball",
        "detected": int(sum(bool(r.get("is_camera_detected", False)) for r in records)),
        "mass_range_kg": model.get("mass_range_kg"),
        "speed_range_kms": model.get("speed_range_kms"),
        "minimum_detected_frames": minimum_frames,
        "logistic_coefficients_standardised": model["camera_logistic_model"]["coefficients"],
        "feature_center": model["camera_logistic_model"]["feature_center"],
        "feature_scale": model["camera_logistic_model"]["feature_scale"],
        "nominal": {**nominal, "m50_kg": m50(nominal)},
        "bootstrap_successful": len(boot),
        "bootstrap_samples": [[b["constant"], b["b_log10_mass"], b["b_log10_speed"]] for b in boot],
        "bootstrap_16_50_84": {
            "x": pct([b["x"] for b in boot]),
            "threshold_kg_kms_x": pct([b["threshold_kg_kms_x"] for b in boot]),
            "b_log10_mass": pct([b["b_log10_mass"] for b in boot]),
            "b_log10_speed": pct([b["b_log10_speed"] for b in boot]),
            "m50_kg": {f"{v:g}": pct([b["threshold_kg_kms_x"]/v**b["x"] for b in boot]) for v in speeds},
        },
    }
    (out/f"{args.prefix}_logistic_bootstrap.json").write_text(json.dumps(result, indent=2))
    lines = [f"{k}: {v}" for k, v in result.items() if k != "bootstrap_samples"]
    (out/f"{args.prefix}_logistic_bootstrap.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
