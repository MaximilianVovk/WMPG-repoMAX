#!/usr/bin/env python3
"""
Directional dust flux on the LightShip orbit: IMEM2 and the Phobos/Deimos rings.

Run after ``add_schmidt_mars_rings_to_imem2.py``. It

1. puts IMEM2 and the ring fluxes on the same convention (six-face cube
   average) and plots the flux per mass bin (paper figure);
2. tabulates the flux on each of the six spacecraft faces (+x ram, -x wake,
   +y, -y, +z zenith, -z nadir) for IMEM2, Phobos, Deimos and the total, for
   both ring size slopes, and names the best face for each population;
3. sweeps the sensor normal over the whole sky of the spacecraft frame for the
   ring grains (>0.5 um, cumulative files) and finds the best pointing. IMEM2
   is only available on the six faces, so it is not swept.

Spacecraft frame (as in ``add_schmidt_mars_rings_to_imem2.py``):
  +x = ram (velocity), +z = zenith (radial), +y = r x v = orbit normal.

Example
-------
python dust_directional_flux.py \
  --rings-dir ".../combined_IMEM2_spectra/with_schmidt_circum_mars_dust" \
  --imem-box-csv ".../combined_IMEM2_spectra/imem2_mass_spectra_box_average.csv" \
  --schmidt-data ".../PHOBOS_DEIMOS_Dataset" \
  --output-dir ".../with_schmidt_circum_mars_dust/directional_analysis"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import add_schmidt_mars_rings_to_imem2 as rings

FACES = ["+x ram", "-x wake", "+y", "-y", "+z", "-z"]
FACE_LABEL = {"+x ram": "+x\nram", "-x wake": "−x\nwake", "+y": "+y\nnormal",
              "-y": "−y\nanti-normal", "+z": "+z\nzenith", "-z": "−z\nnadir"}
SECONDS_PER_YEAR = 3.15576e7


def load_case(rings_dir: Path, q: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    case = rings_dir/f"InertialFrame_power_{q}"
    box = pd.read_csv(case/"imem2_with_schmidt_rings.csv")
    directional = pd.read_csv(case/"imem2_directional_with_schmidt_rings.csv")
    return box, directional


def face_table(directional: pd.DataFrame, q_label: str) -> pd.DataFrame:
    cols = {
        "IMEM2": "flux_per_mass_bin_per_m2_yr",
        "Phobos": "phobos_flux_per_mass_bin_per_m2_yr",
        "Deimos": "deimos_flux_per_mass_bin_per_m2_yr",
        "Total": "flux_per_mass_bin_with_rings",
    }
    g = directional.groupby("direction")[list(cols.values())].sum()
    g.columns = list(cols.keys())
    g = g.reindex(FACES)
    g.loc["cube average"] = g.loc[FACES].mean()
    g.insert(0, "q", q_label)
    return g


def cube_average_bins(directional: pd.DataFrame) -> pd.DataFrame:
    cols = ["flux_per_mass_bin_per_m2_yr", "phobos_flux_per_mass_bin_per_m2_yr",
            "deimos_flux_per_mass_bin_per_m2_yr", "flux_per_mass_bin_with_rings"]
    g = directional.groupby(["mass_low_g", "mass_high_g", "mass_mid_g"])[cols].mean().reset_index()
    return g.sort_values("mass_mid_g")


def plot_cube_average(bins: dict[str, pd.DataFrame], box_imem: pd.DataFrame, out: Path) -> None:
    plt.rcParams.update({"font.size": 15})
    fig, ax = plt.subplots(figsize=(10, 6.5))
    edges = np.concatenate([box_imem["mass_low_g"].to_numpy(), [box_imem["mass_high_g"].to_numpy()[-1]]])
    imem = box_imem["flux_per_mass_bin_per_m2_yr"].to_numpy()
    ax.stairs(imem, edges, baseline=None, color="k", lw=2.5, label="IMEM2 (interplanetary)")
    styles = {"3p4": "-", "3p7": "--"}
    colours = {"phobos": "tab:red", "deimos": "tab:blue", "total": "tab:purple"}
    for q, b in bins.items():
        qlab = "q = 3.4" if q == "3p4" else "q = 3.7"
        e = np.concatenate([b["mass_low_g"].to_numpy(), [b["mass_high_g"].to_numpy()[-1]]])
        for key, col, name in (("phobos", "phobos_flux_per_mass_bin_per_m2_yr", "Phobos ring"),
                               ("deimos", "deimos_flux_per_mass_bin_per_m2_yr", "Deimos ring"),
                               ("total", "flux_per_mass_bin_with_rings", "IMEM2 + rings")):
            y = b[col].to_numpy().astype(float)
            y = np.where(y > 0, y, np.nan)
            ax.stairs(y, e, baseline=None, color=colours[key], ls=styles[q], lw=2.0, label=f"{name}, {qlab}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Particle mass [g]", fontsize=18)
    ax.set_ylabel(r"Cube-averaged flux per mass bin [m$^{-2}$ yr$^{-1}$]", fontsize=17)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=12, ncol=2, loc="lower left", framealpha=0.9)
    ax.tick_params(labelsize=15)
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def sky_sweep(schmidt_data: Path, q_power: float, args) -> dict[str, np.ndarray]:
    """Ring flux (>0.5 um) on a one-sided plate as a function of its normal in the S/C frame."""
    src = rings.SchmidtDataSource(schmidt_data) if hasattr(rings, "SchmidtDataSource") else None
    if src is None:
        raise RuntimeError("SchmidtDataSource not found in add_schmidt_mars_rings_to_imem2.py")
    grid = rings.load_grid(src.grid_path())
    orbit = rings.generate_orbit_samples(
        altitude_km=args.altitude_km, inclination_deg=args.inclination_deg, raan_deg=0.0,
        raan_samples=args.raan_samples, orbit_samples=args.orbit_samples,
    )
    pos = orbit.position_m
    v_sc = orbit.spacecraft_velocity_m_s
    r_hat = pos/np.linalg.norm(pos, axis=1)[:, None]
    x_hat = v_sc/np.linalg.norm(v_sc, axis=1)[:, None]
    y_hat = np.cross(r_hat, x_hat)
    y_hat /= np.linalg.norm(y_hat, axis=1)[:, None]
    z_hat = r_hat
    # relative velocity in the S/C frame
    vr = orbit.relative_velocity_m_s
    vx = np.einsum("ij,ij->i", vr, x_hat)
    vy = np.einsum("ij,ij->i", vr, y_hat)
    vz = np.einsum("ij,ij->i", vr, z_hat)

    az = np.radians(np.arange(-180, 181, 5.0))
    el = np.radians(np.arange(-90, 91, 5.0))
    out = {"az_deg": np.degrees(az), "el_deg": np.degrees(el)}
    for source in ("PHOBOS", "DEIMOS"):
        files = src.find_cumufiles(source, "InertialFrame", q_power) if hasattr(src, "find_cumufiles") else None
        if files is None:
            # fall back: pick the smallest-threshold file by name pattern
            cand = sorted(Path(schmidt_data).glob(f"{source}_InertialFrame_pow_{q_power:.1e}_s0_*.cumufile"))
            cand = [c for c in cand if "s0_5.0e-07" in c.name]
            path = cand[0]
        else:
            path = files[min(files)]
        dens = rings.sample_density_on_orbit(rings.load_number_density(Path(path), grid), grid, orbit)
        F = np.zeros((len(el), len(az)))
        for i, e in enumerate(el):
            for j, a in enumerate(az):
                nx, ny, nz = np.cos(e)*np.cos(a), np.cos(e)*np.sin(a), np.sin(e)
                proj = np.maximum(0.0, -(vx*nx + vy*ny + vz*nz))
                F[i, j] = np.mean(dens*proj)*SECONDS_PER_YEAR
        out[source] = F
        out[f"{source}_cross_sectional"] = float(np.mean(dens*orbit.relative_speed_m_s)*SECONDS_PER_YEAR)
    return out


def plot_faces_and_sky(tables: dict[str, pd.DataFrame], sky: dict | None, out: Path) -> None:
    plt.rcParams.update({"font.size": 14})
    ncols = 2 if sky is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(8*ncols, 6.3), constrained_layout=True)
    axes = np.atleast_1d(axes)
    ax = axes[0]
    x = np.arange(len(FACES))
    width = 0.16
    t34, t37 = tables["3p4"], tables["3p7"]
    ax.bar(x - 2*width, t34.loc[FACES, "IMEM2"], width, color="k", label="IMEM2")
    ax.bar(x - 1*width, t34.loc[FACES, "Phobos"], width, color="tab:red", label="Phobos ring, q = 3.4")
    ax.bar(x + 0*width, t37.loc[FACES, "Phobos"], width, color="tab:red", alpha=0.45, hatch="//", label="Phobos ring, q = 3.7")
    ax.bar(x + 1*width, t34.loc[FACES, "Deimos"], width, color="tab:blue", label="Deimos ring, q = 3.4")
    ax.bar(x + 2*width, t37.loc[FACES, "Deimos"], width, color="tab:blue", alpha=0.45, hatch="//", label="Deimos ring, q = 3.7")
    ax.set_yscale("log")
    ax.set_ylim(1, None)
    ax.set_xticks(x)
    ax.set_xticklabels([FACE_LABEL[f] for f in FACES], fontsize=13)
    ax.set_ylabel(r"Flux, $10^{-12}$–$10^{-4}$ g [m$^{-2}$ yr$^{-1}$]", fontsize=16)
    ax.legend(fontsize=12, loc="upper left")
    ax.grid(True, axis="y", which="both", alpha=0.25)
    ax.text(0.98, 0.97, "(a)", transform=ax.transAxes, ha="right", va="top", fontsize=16)
    if sky is not None:
        ax = axes[1]
        F = sky["PHOBOS"] + sky["DEIMOS"]
        mesh = ax.pcolormesh(sky["az_deg"], sky["el_deg"], F, shading="nearest", cmap="viridis")
        cb = fig.colorbar(mesh, ax=ax, pad=0.01)
        cb.set_label(r"Ring flux >0.5 µm, q = 3.4 [m$^{-2}$ yr$^{-1}$]", fontsize=14)
        for lab, (a, e) in {"+x": (0, 0), "−x": (175, 0), "+y": (90, 0), "−y": (-90, 0), "+z": (0, 88), "−z": (0, -88)}.items():
            ax.plot(a, e, "w+", ms=10, mew=2)
            off = (-24, 5) if a > 150 else (5, -16) if e > 80 else (5, 5)
            ax.annotate(lab, (a, e), xytext=off, textcoords="offset points", color="w", fontsize=13)
        ax.set_xlabel("Sensor-normal azimuth from ram toward +y [deg]", fontsize=15)
        ax.set_ylabel("Sensor-normal elevation toward zenith [deg]", fontsize=15)
        ax.set_xticks(np.arange(-180, 181, 90))
        ax.set_yticks(np.arange(-90, 91, 45))
        ax.text(0.98, 0.97, "(b)", transform=ax.transAxes, ha="right", va="top", fontsize=16, color="w")
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rings-dir", type=Path, required=True)
    ap.add_argument("--imem-box-csv", type=Path, required=True)
    ap.add_argument("--schmidt-data", type=Path, default=None, help="Ring data folder; enables the sky sweep.")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--altitude-km", type=float, default=5720.0)
    ap.add_argument("--inclination-deg", type=float, default=20.0)
    ap.add_argument("--raan-samples", type=int, default=12)
    ap.add_argument("--orbit-samples", type=int, default=720)
    args = ap.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    box_imem = pd.read_csv(args.imem_box_csv).sort_values("mass_mid_g")
    tables, bins = {}, {}
    for q in ("3p4", "3p7"):
        _, directional = load_case(args.rings_dir, q)
        tables[q] = face_table(directional, q.replace("p", "."))
        bins[q] = cube_average_bins(directional)
        bins[q].to_csv(out/f"cube_average_flux_per_mass_bin_q{q}.csv", index=False)
    faces = pd.concat([tables["3p4"], tables["3p7"]])
    faces.to_csv(out/"flux_per_face_totals.csv")

    best = {}
    for q, t in tables.items():
        tf = t.loc[FACES]
        best[q] = {pop: {"face": str(tf[pop].idxmax()), "flux": float(tf[pop].max()),
                         "cube_average": float(t.loc["cube average", pop]),
                         "best_over_cube_average": float(tf[pop].max()/t.loc["cube average", pop])}
                   for pop in ("IMEM2", "Phobos", "Deimos", "Total")}

    plot_cube_average(bins, box_imem, out/"IMEM2_vs_rings_cube_average_flux_per_mass_bin")

    sky = None
    if args.schmidt_data is not None:
        cache = out/"ring_sky_sweep_q3p4.npz"
        if cache.exists():
            z = np.load(cache)
            sky = {k: (z[k] if z[k].ndim else float(z[k])) for k in z.files}
        else:
            sky = sky_sweep(args.schmidt_data, 3.4, args)
        F = sky["PHOBOS"] + sky["DEIMOS"]
        i, j = np.unravel_index(np.argmax(F), F.shape)
        best["ring_sky_sweep_q3.4"] = {
            "best_azimuth_deg": float(sky["az_deg"][j]), "best_elevation_deg": float(sky["el_deg"][i]),
            "best_flux_gt_0p5um": float(F[i, j]),
            "flux_on_plus_y": float(F[np.argmin(np.abs(sky["el_deg"])), np.argmin(np.abs(sky["az_deg"] - 90))]),
            "flux_on_minus_y": float(F[np.argmin(np.abs(sky["el_deg"])), np.argmin(np.abs(sky["az_deg"] + 90))]),
            "flux_on_ram": float(F[np.argmin(np.abs(sky["el_deg"])), np.argmin(np.abs(sky["az_deg"]))]),
            "cross_sectional_total": sky["PHOBOS_cross_sectional"] + sky["DEIMOS_cross_sectional"],
        }
        np.savez(out/"ring_sky_sweep_q3p4.npz", **{k: v for k, v in sky.items()})
    plot_faces_and_sky(tables, sky, out/"dust_flux_per_face_and_ring_pointing")

    (out/"best_direction_summary.json").write_text(json.dumps(best, indent=2))
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(faces.round(1))
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
