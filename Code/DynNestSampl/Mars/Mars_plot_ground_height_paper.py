#!/usr/bin/env python3
"""
Paper figure: annual surface-camera detections per peak-height bin (no title,
large labels, PNG + PDF), from ``<prefix>_<CAM>_height_summary.csv`` written by
``Mars_ground_camera_yield.py``. Bars are the nominal rate; the error bars span
the lower and upper bounds of the 25-45 km/s interpolation. If a sensitivity CSV
is given, the optical-depth sweep is drawn as extra lines (rates per height are
not stored for the sweep, so only totals are annotated).

python Mars_plot_ground_height_paper.py --height-csv .../Mars_ground_camera_EMCCD_height_summary.csv \
    --output .../EMCCD_detections_by_height.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--height-csv", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--quantity", choices=["observable", "full_time"], default="observable")
    args = ap.parse_args()

    d = pd.read_csv(args.height_csv).sort_values("height_mid_km")
    key = f"annual_events_{args.quantity}"
    nom = d[key].to_numpy()
    lo = d[f"{key}_lower"].to_numpy()
    hi = d[f"{key}_upper"].to_numpy()
    h = d["height_mid_km"].to_numpy()
    w = d["height_width_km"].to_numpy()

    plt.rcParams.update({"font.size": 15})
    fig, ax = plt.subplots(figsize=(8.5, 7))
    ax.barh(h, nom, height=0.85*w, color="tab:blue", alpha=0.85, label="Nominal")
    ax.errorbar(nom, h, xerr=[nom - lo, hi - nom], fmt="none", ecolor="k", capsize=4, lw=1.5,
                label="Range from the 25–45 km/s gap")
    ax.set_xlabel(r"Detections per Earth year", fontsize=18)
    ax.set_ylabel("Peak-brightness height [km]", fontsize=18)
    ax.tick_params(labelsize=15)
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(fontsize=13, loc="lower right")
    ax.text(0.97, 0.97, f"Total {nom.sum():,.0f} yr$^{{-1}}$\n({lo.sum():,.0f}–{hi.sum():,.0f})",
            transform=ax.transAxes, ha="right", va="top", fontsize=14,
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"))
    fig.tight_layout()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    print(f"total {nom.sum():.1f} ({lo.sum():.1f}-{hi.sum():.1f}) -> {out}")


if __name__ == "__main__":
    main()
