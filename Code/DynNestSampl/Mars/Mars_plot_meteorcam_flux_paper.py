#!/usr/bin/env python3
"""
Paper figure of the MEM 3 mass-speed flux at Mars before and after the METEORCAM
detection model (two panels, no title, large labels, PNG + PDF).

Reads ``<prefix>_mass_speed_flux.csv`` written by
``Mars_detection2_extend_mem+define_flux_at_camera.py``. The right panel is the
probability-weighted detectable flux (Eq. 2 of the paper), i.e. every cell
weighted by its detection probability, not a hard P >= 0.99 cut.

python Mars_plot_meteorcam_flux_paper.py --csv .../Mars_MEM_camera_mass_speed_flux.csv \
    --output .../METEORCAM_MEM_flux_incident_detectable.png
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--speed-max-kms", type=float, default=60.0)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.csv, encoding="utf-8")))
    lo = np.array([float(r["mass_bin_low_g"]) for r in rows])
    hi = np.array([float(r["mass_bin_high_g"]) for r in rows])
    v = np.array([float(r["speed_bin_mid_kms"]) for r in rows])
    inc = np.array([float(r["incident_flux_in_mass_speed_bin_m2_yr"]) for r in rows])
    det = np.array([float(r["probability_weighted_detectable_flux_m2_yr"]) for r in rows])

    m_edges = np.unique(np.concatenate([lo, hi]))/1000.0  # kg
    speeds = np.unique(v)
    dv = np.median(np.diff(speeds))
    v_edges = np.concatenate([speeds - dv/2, [speeds[-1] + dv/2]])
    I = np.zeros((len(m_edges) - 1, len(speeds)))
    D = np.zeros_like(I)
    mi = np.searchsorted(m_edges, lo/1000.0 + 1e-15) - 0
    mi = np.array([np.argmin(np.abs(m_edges[:-1] - x/1000.0)) for x in lo])
    vi = np.array([np.argmin(np.abs(speeds - x)) for x in v])
    I[mi, vi] = inc
    D[mi, vi] = det

    positive = np.concatenate([I[I > 0], D[D > 0]])
    vmax = positive.max()
    vmin = max(positive.min(), vmax*1e-6)
    norm = LogNorm(vmin=vmin, vmax=vmax)

    plt.rcParams.update({"font.size": 15})
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), sharey=True, constrained_layout=True)
    for ax, data, label in zip(axes, (I, D), ("(a) Incident", "(b) Detectable (probability-weighted)")):
        mesh = ax.pcolormesh(v_edges, m_edges, np.ma.masked_less_equal(data, 0.0), norm=norm, shading="flat")
        ax.set_yscale("log")
        ax.set_xlim(v_edges[0], min(v_edges[-1], args.speed_max_kms))
        ax.set_xlabel("Speed at Mars [km/s]", fontsize=18)
        ax.text(0.03, 0.95, label, transform=ax.transAxes, va="top", fontsize=15,
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"))
        ax.grid(True, which="both", alpha=0.2)
        ax.tick_params(labelsize=15)
    axes[0].set_ylabel("Initial meteoroid mass [kg]", fontsize=18)
    cb = fig.colorbar(mesh, ax=axes, pad=0.01)
    cb.set_label(r"Flux per bin [m$^{-2}$ yr$^{-1}$]", fontsize=18)
    cb.ax.tick_params(labelsize=15)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    print(f"incident total {I.sum():.4e}, detectable total {D.sum():.4e} m^-2 yr^-1 -> {out}")


if __name__ == "__main__":
    main()
