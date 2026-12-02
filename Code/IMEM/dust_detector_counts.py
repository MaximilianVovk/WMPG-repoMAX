#!/usr/bin/env python3
"""
Expected yearly dust impacts for each detector of the comparison workbook,
folding each detector's mass-speed window through the IMEM2 and ring spectra on
the LightShip orbit.

Inputs
- the detector workbook (sheet "Source Data", SI units);
- IMEM2: cube-average flux per mass decade (imem2_mass_spectra_box_average.csv),
  per-face flux (imem2_directional_spectra.csv) and the speed histogram per mass
  decade (imem2_velocity_histograms.csv);
- rings: directional_analysis/cube_average_flux_per_mass_bin_q{3p4,3p7}.csv and
  InertialFrame_power_{q}/imem2_directional_with_schmidt_rings.csv
  (written by dust_directional_flux.py and add_schmidt_mars_rings_to_imem2.py).

Assumptions (stated in the output)
- Within each mass decade the flux is spread uniformly in log mass.
- IMEM2 speeds follow the IMEM2 histogram of that decade; ring grains all hit at
  the orbit-averaged relative speed (default 0.75 km/s).
- Momentum sensors accept m in [p_min/v, p_max/v], clipped to the quoted mass
  limits; other sensors accept the quoted mass box; both only for
  v_min <= v <= v_max. Detectors without mass bounds are skipped.
- Counts are per year for the detector's quoted total active area, for a sensor
  facing the cube-average direction and for one facing the best face (-y).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd


def read_detectors(xlsx: Path) -> list[dict]:
    ws = openpyxl.load_workbook(xlsx, data_only=True)["Source Data"]
    rows = list(ws.iter_rows(values_only=True))
    hdr = rows[0]
    out = []
    for r in rows[1:]:
        if not r[0]:
            continue
        d = dict(zip(hdr, r))
        f = lambda k, s=1.0: (float(d[k])*s if d.get(k) not in (None, "") else None)
        out.append({
            "name": d["Instrument"],
            "type": str(d.get("Sensor / detection type") or ""),
            "quantity": str(d.get("Primary measured quantity") or ""),
            "mmin_g": f("Minimum mass (kg)", 1e3), "mmax_g": f("Maximum mass (kg)", 1e3),
            "pmin": f("Minimum momentum (kg·m/s)"), "pmax": f("Maximum momentum (kg·m/s)"),
            "vmin": f("Minimum velocity (m/s)", 1e-3), "vmax": f("Maximum velocity (m/s)", 1e-3),
            "area": f("Total active area (m²)"),
        })
    return out


def accepted_fraction(det: dict, mlo: float, mhi: float, v: float) -> float:
    """Fraction (uniform in log m) of [mlo, mhi] g accepted at speed v km/s."""
    if det["vmin"] is not None and v < det["vmin"]:
        return 0.0
    if det["vmax"] is not None and v > det["vmax"]:
        return 0.0
    st, pq = det["type"].lower(), det["quantity"].lower()
    mech = (("pzt" in st) or ("piezo" in st) or ("momentum" in pq)) and ("ionisation" not in st)
    if mech and det["pmin"] and det["pmax"]:
        lo = det["pmin"]/(v*1e3)*1e3  # kg m/s / (m/s) -> kg -> g
        hi = det["pmax"]/(v*1e3)*1e3
        if det["mmin_g"]:
            lo = max(lo, det["mmin_g"])
        if det["mmax_g"]:
            hi = min(hi, det["mmax_g"])
    elif det["mmin_g"] and det["mmax_g"]:
        lo, hi = det["mmin_g"], det["mmax_g"]
    elif det["mmin_g"]:
        lo, hi = det["mmin_g"], np.inf
    else:
        return np.nan
    a, b = max(lo, mlo), min(hi, mhi)
    if b <= a:
        return 0.0
    return (np.log10(b) - np.log10(a))/(np.log10(mhi) - np.log10(mlo))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xlsx", type=Path, required=True)
    ap.add_argument("--imem-dir", type=Path, required=True, help="combined_IMEM2_spectra folder")
    ap.add_argument("--rings-dir", type=Path, required=True, help="with_schmidt_circum_mars_dust folder")
    ap.add_argument("--ring-speed-kms", type=float, default=0.75)
    ap.add_argument("--best-face", default="-y")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    box = pd.read_csv(args.imem_dir/"imem2_mass_spectra_box_average.csv")
    hist = pd.read_csv(args.imem_dir/"imem2_velocity_histograms.csv")
    imem_dir = pd.read_csv(args.imem_dir/"imem2_directional_spectra.csv")
    bins = box[["mass_low_g", "mass_high_g"]].to_numpy()

    def imem_speed_pdf(mlo):
        h = hist[np.isclose(hist["mass_low_g"], mlo, rtol=1e-6, atol=0.0)]
        if h.empty:  # some files store 0 for the mass columns; match by folder order
            return None
        w = h["flux_per_m2_yr"].to_numpy(float)
        return h["velocity_km_s"].to_numpy(float), w/w.sum()

    # Fall back on folder order if the histogram file has no mass columns.
    folders = list(dict.fromkeys(hist["folder"]))
    box_folders = list(box["folder"]) if "folder" in box.columns else folders

    def pdf_for_bin(i, mlo):
        # Match by run folder (one folder per mass decade); the mass columns of
        # the histogram file may be zero.
        h = hist[hist["folder"] == box_folders[i]]
        if h.empty:
            res = imem_speed_pdf(mlo)
            if res is None:
                raise KeyError(f"No IMEM2 speed histogram for bin {mlo} g")
            return res
        w = h["flux_per_m2_yr"].to_numpy(float)
        return h["velocity_km_s"].to_numpy(float), w/w.sum()

    imem_cube = box["flux_per_mass_bin_per_m2_yr"].to_numpy(float)
    face = imem_dir[imem_dir["direction"] == args.best_face].set_index("mass_low_g")
    imem_face = np.array([float(face.loc[m, "flux_per_mass_bin_per_m2_yr"]) if m in face.index else np.nan
                          for m in box["mass_low_g"]])

    ring = {}
    for q in ("3p4", "3p7"):
        cube = pd.read_csv(args.rings_dir/"directional_analysis"/f"cube_average_flux_per_mass_bin_q{q}.csv").set_index("mass_low_g")
        dirn = pd.read_csv(args.rings_dir/f"InertialFrame_power_{q}"/"imem2_directional_with_schmidt_rings.csv")
        dirn = dirn[dirn["direction"] == args.best_face].set_index("mass_low_g")
        rc = lambda df, m: float(df.loc[m, "phobos_flux_per_mass_bin_per_m2_yr"] + df.loc[m, "deimos_flux_per_mass_bin_per_m2_yr"]) if m in df.index else 0.0
        ring[q] = {"cube": np.array([rc(cube, m) for m in box["mass_low_g"]]),
                   "face": np.array([rc(dirn, m) for m in box["mass_low_g"]])}

    rows = []
    for det in read_detectors(args.xlsx):
        res = {"detector": det["name"], "area_m2": det["area"]}
        ok = True
        for orient, imem_flux in (("cube", imem_cube), ("best_face", imem_face)):
            n_imem = 0.0
            for i, (mlo, mhi) in enumerate(bins):
                v, p = pdf_for_bin(i, mlo)
                fr = np.array([accepted_fraction(det, mlo, mhi, vv) for vv in v])
                if np.any(np.isnan(fr)):
                    ok = False
                    break
                n_imem += imem_flux[i]*np.sum(p*fr)
            if not ok:
                break
            res[f"IMEM2_{orient}_per_m2_yr"] = n_imem
            for q in ("3p4", "3p7"):
                n_ring = sum(ring[q]["cube" if orient == "cube" else "face"][i]*accepted_fraction(det, mlo, mhi, args.ring_speed_kms)
                             for i, (mlo, mhi) in enumerate(bins))
                res[f"rings_q{q}_{orient}_per_m2_yr"] = n_ring
        if not ok:
            res["note"] = "no mass bounds in workbook; skipped"
        else:
            a = det["area"] or 0.0
            for k in list(res):
                if k.endswith("_per_m2_yr"):
                    res[k.replace("_per_m2_yr", "_per_yr_on_detector_area")] = res[k]*a
        rows.append(res)

    df = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3g}".format):
        print(df[[c for c in df.columns if "per_m2_yr" in c or c in ("detector", "area_m2", "note")]])


if __name__ == "__main__":
    main()
