"""
newmark_tool.py
CE 665 Term Project, Group 1, Track A
Rigid-block Newmark sliding-block tool.

The formulas follow the Phase 2 report, Section 1.3 ("Governing equations
and original sources"). Equation numbers below are those of the report.

The analysis is done in separate steps. Each step has its own function and
its own output table, so every intermediate value can be checked by hand.

Step 1  Factor of safety of the slope, Eq. (1)
        (Skempton & DeLory 1957; infinite slope)
            FS = [c' + (gamma z cos^2(b) - u) tan(phi')] / (gamma z sin(b) cos(b))
        u = pore pressure on the slip plane. The report does not define u;
        this code uses seepage parallel to the slope:
            u = gamma_w (z - dw) cos^2(b),   u = 0 if dw >= z or dry.
Step 2  Yield acceleration, Eq. (2) and Eq. (3)  (Newmark 1965)
            ky = (FS - 1) sin(b)            [g]
            ay = ky g
        If FS <= 1 then ky <= 0: the slope fails without an earthquake and
        Newmark is not run for it. ky can also be entered directly (--ky),
        which the report names as the primary input.
Step 3  Newmark sliding block for each slope and record, both polarities.
        a(t) = 9.80665 a_g(t)  [m/s^2],  polarity s = +1 or -1.
        Sliding starts when  s a(t) > ay.  While sliding, Eq. (4):
            u''_rel(t) = s a(t) - ay        (may become negative)
        and sliding stops when the relative velocity returns to 0.
        Trapezoidal rule with the record time step dt, Eq. (5):
            v_i = v_(i-1) + 1/2 (u''_i + u''_(i-1)) dt
            d_i = d_(i-1) + 1/2 (v_i + v_(i-1)) dt
            if v_i < 0: v_i = 0, with the stop time interpolated in the step
        Permanent displacement, Eq. (6):
            D_N+ = d_end(s = +1),  D_N- = d_end(s = -1),  D_N,max = max(D_N+, D_N-)
        Peak sliding velocity v_max is reported for each polarity.
Ground motion and benchmarks (reported next to the Newmark result)
        Arias intensity, Eq. (7b) (Arias 1970):
            Ia = pi / (2 g) * integral of a(t)^2 dt      [m/s], a in m/s^2
        Empirical benchmarks, D_N in cm, ac = ky and amax = PGA in g, Ia in m/s:
        Eq. (8)  Ambraseys & Menu (1988):
            log D_N = 0.90 + log[(1 - ac/amax)^2.53 (ac/amax)^-1.09]
        Eq. (9)  Jibson (2007), PGA-based:
            log D_N = 0.215 + log[(1 - ac/amax)^2.341 (ac/amax)^-1.438]   +/- 0.510
        Eq. (10) Jibson (2007), Arias-intensity-based:
            log D_N = 2.401 log Ia - 3.481 log ac - 3.230                  +/- 0.656
        All three are set to 0 when ac >= amax (no sliding is possible).
Closed-form check, Eq. (7a), rectangular pulse (Newmark 1965), in the tests:
            D = V^2 / (2 g N) (1 - N/A),  V = A g t0

Units
Input acceleration: g. ky: g. Time: s. c' in kPa, phi' and beta in degrees,
gamma and gamma_w in kN/m^3, z and dw in m (vertical, from the ground surface).
Output velocity: cm/s. Output displacement: cm.
Polarity "+" uses the record as given. Polarity "-" multiplies it by -1.

Usage (command line)
  One slope given by flags:
    python newmark_tool.py RSN139_TABAS_DAY-L1.AT2 RSN57_SFERN_ORR021.AT2 \
        --c 10 --phi 30 --gamma 19 --z 3 --beta 25 --dw 1.5 --out results
  Several slopes from a CSV file (columns: name, c_kPa, phi_deg,
  gamma_kNm3, z_m, beta_deg, dw_m; leave dw_m empty for a dry slope):
    python newmark_tool.py *.AT2 --slopes slopes.csv --out results
  ky entered directly (no soil parameters):
    python newmark_tool.py *.AT2 --ky 0.02 0.05 0.10 0.20 --out results --plot-ky 0.10
"""

import argparse
import csv
import math
import os
import re

import numpy as np

G = 9.80665          # standard gravity, m/s^2 (report: a(t) = 9.80665 a_g)
G_CM = 100.0 * G     # cm/s^2, used for unit conversion in outputs and tests
GAMMA_W = 9.81       # unit weight of water in kN/m^3


# ---------------------------------------------------------------------------
# 1. Slope stability: Steps 1 and 2, Eqs. (1)-(3)
# ---------------------------------------------------------------------------
def check_slope(c, phi, gamma, z, beta, dw=None, gamma_w=GAMMA_W, label="slope"):
    """Basic input checks for the soil and slope parameters."""
    vals = {"c": c, "phi": phi, "gamma": gamma, "z": z, "beta": beta, "gamma_w": gamma_w}
    for k, v in vals.items():
        if v is None or not np.isfinite(v):
            raise ValueError(f"{label}: {k} must be a number, got {v}")
    if c < 0:
        raise ValueError(f"{label}: cohesion c must be >= 0 kPa, got {c}")
    if not 0 <= phi < 90:
        raise ValueError(f"{label}: friction angle phi must be in [0, 90) degrees, got {phi}")
    if not 0 < beta < 90:
        raise ValueError(f"{label}: slope angle beta must be in (0, 90) degrees, got {beta}")
    if gamma <= 0 or z <= 0:
        raise ValueError(f"{label}: gamma and z must be > 0, got gamma={gamma}, z={z}")
    if gamma_w >= gamma:
        raise ValueError(f"{label}: gamma ({gamma}) must be larger than gamma_w ({gamma_w})")
    if dw is not None and (not np.isfinite(dw) or dw < 0):
        raise ValueError(f"{label}: water table depth dw must be >= 0 m (or empty for dry), got {dw}")


def pore_pressure(z, beta, dw=None, gamma_w=GAMMA_W):
    """u on the slip plane (kPa), seepage parallel to the slope; 0 if dry."""
    hw = 0.0 if dw is None else max(z - dw, 0.0)
    return gamma_w * hw * math.cos(math.radians(beta)) ** 2


def slope_stresses(c, phi, gamma, z, beta, dw=None, gamma_w=GAMMA_W):
    """Step 1: the terms of Eq. (1), all in kPa, and FS.

    numerator   tau_r = c' + (gamma z cos^2(b) - u) tan(phi')
    denominator tau_d = gamma z sin(b) cos(b)
    """
    check_slope(c, phi, gamma, z, beta, dw, gamma_w)
    b = math.radians(beta)
    sigma = gamma * z * math.cos(b) ** 2                 # normal stress
    u = pore_pressure(z, beta, dw, gamma_w)              # pore pressure
    sigma_eff = sigma - u                                # always > 0 since gamma > gamma_w
    tau_r = c + sigma_eff * math.tan(math.radians(phi))  # Eq. (1) numerator
    tau_d = gamma * z * math.sin(b) * math.cos(b)        # Eq. (1) denominator
    return {"sigma_kPa": sigma, "u_kPa": u, "sigma_eff_kPa": sigma_eff,
            "tau_resist_kPa": tau_r, "tau_drive_kPa": tau_d, "FS": tau_r / tau_d}


def factor_of_safety(c, phi, gamma, z, beta, dw=None, gamma_w=GAMMA_W):
    """Step 1: static factor of safety, Eq. (1)."""
    return slope_stresses(c, phi, gamma, z, beta, dw, gamma_w)["FS"]


def ky_from_fs(fs, beta):
    """Step 2: Eq. (2), ky = (FS - 1) sin(beta), in g. NaN when FS <= 1."""
    ky = (fs - 1.0) * math.sin(math.radians(beta))
    return float(ky) if ky > 0 else float("nan")


def yield_coefficient(c, phi, gamma, z, beta, dw=None, gamma_w=GAMMA_W):
    """Step 2: ky (g) from the soil parameters, Eqs. (1) and (2)."""
    return ky_from_fs(factor_of_safety(c, phi, gamma, z, beta, dw, gamma_w), beta)


def stability_check(slope, gamma_w=GAMMA_W):
    """Steps 1 and 2 for one slope.

    slope: dict with name, c, phi, gamma, z, beta, dw (dw may be None) and
           optionally gamma_w.
    Returns two dicts, one per step, with the intermediate values.
    """
    p = {k: slope[k] for k in ("c", "phi", "gamma", "z", "beta")}
    dw = slope.get("dw")
    name = slope.get("name", "slope")
    gamma_w = slope.get("gamma_w", gamma_w)
    check_slope(**p, dw=dw, gamma_w=gamma_w, label=name)

    s = slope_stresses(**p, dw=dw, gamma_w=gamma_w)
    stable = s["FS"] > 1.0
    step1 = {"slope": name, "c_kPa": p["c"], "phi_deg": p["phi"], "gamma_kNm3": p["gamma"],
             "z_m": p["z"], "beta_deg": p["beta"], "dw_m": "dry" if dw is None else dw,
             **s, "status": "stable" if stable else "UNSTABLE (FS <= 1)"}

    ky = ky_from_fs(s["FS"], p["beta"])
    step2 = {"slope": name, "FS_static": s["FS"], "FS_minus_1": s["FS"] - 1.0,
             "sin_beta": math.sin(math.radians(p["beta"])), "ky_g": ky,
             "ay_ms2": ky * G if stable else float("nan"),
             "note": "ky = (FS - 1) sin(beta), Eq. (2); ay = ky g, Eq. (3)" if stable
                     else "FS <= 1: fails without earthquake, Newmark not applicable"}
    return step1, step2


def read_slopes_csv(path):
    """Read slope cases. Columns: name, c_kPa, phi_deg, gamma_kNm3, z_m, beta_deg, dw_m."""
    need = ["name", "c_kPa", "phi_deg", "gamma_kNm3", "z_m", "beta_deg"]
    slopes = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        cols = [c.strip() for c in (reader.fieldnames or [])]
        missing = [c for c in need if c not in cols]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}. Found: {cols}")
        for i, row in enumerate(reader, start=2):
            row = {k.strip(): (v or "").strip() for k, v in row.items() if k}
            try:
                dw = row.get("dw_m", "")
                slopes.append({"name": row["name"] or f"slope_{i - 1}",
                               "c": float(row["c_kPa"]), "phi": float(row["phi_deg"]),
                               "gamma": float(row["gamma_kNm3"]), "z": float(row["z_m"]),
                               "beta": float(row["beta_deg"]),
                               "dw": None if dw.lower() in ("", "dry", "none") else float(dw)})
            except ValueError as e:
                raise ValueError(f"{path}, line {i}: {e}") from None
    if not slopes:
        raise ValueError(f"{path}: no slope rows found")
    return slopes


# ---------------------------------------------------------------------------
# 2. Reading PEER AT2 files
# ---------------------------------------------------------------------------
def read_at2(path):
    """Read a PEER NGA-West2 .AT2 file.

    The file has 4 header lines. Line 4 holds NPTS and DT.
    The data follow, 5 values per line, in units of g.

    Returns a dict with: name, header, npts, dt, time (s), acc_g (g).
    """
    with open(path, "r", encoding="latin-1") as f:
        lines = f.read().splitlines()
    if len(lines) < 5:
        raise ValueError(f"{path}: file is too short to be an AT2 file")
    if "UNITS OF G" not in lines[2].upper():
        raise ValueError(f"{path}: line 3 does not say 'UNITS OF G': {lines[2]!r}")
    m = re.search(r"NPTS\s*=\s*(\d+)\s*,\s*DT\s*=\s*([0-9.Ee+-]+)", lines[3])
    if m is None:
        raise ValueError(f"{path}: cannot find NPTS and DT on line 4: {lines[3]!r}")
    npts, dt = int(m.group(1)), float(m.group(2))
    values = np.array(" ".join(lines[4:]).split(), dtype=float)
    if values.size < npts:
        raise ValueError(f"{path}: header says NPTS={npts} but only {values.size} values found")
    acc = values[:npts]
    check_record(acc, dt, path)
    return {
        "name": os.path.splitext(os.path.basename(path))[0],
        "header": lines[1].strip(),
        "npts": npts,
        "dt": dt,
        "time": np.arange(npts) * dt,
        "acc_g": acc,
    }


def check_record(acc_g, dt, label="record"):
    """Basic input checks. Raises ValueError on bad input."""
    acc_g = np.asarray(acc_g, dtype=float)
    if not (np.isfinite(dt) and dt > 0):
        raise ValueError(f"{label}: time step dt must be a positive number, got {dt}")
    if acc_g.ndim != 1 or acc_g.size < 2:
        raise ValueError(f"{label}: acceleration must be a 1D series with at least 2 values")
    if not np.all(np.isfinite(acc_g)):
        raise ValueError(f"{label}: acceleration contains NaN or infinite values")
    if np.max(np.abs(acc_g)) > 5.0:
        raise ValueError(
            f"{label}: PGA = {np.max(np.abs(acc_g)):.2f} g is too large. "
            "Is the record in cm/s^2 or m/s^2 instead of g?"
        )


# ---------------------------------------------------------------------------
# 3. Rigid-block Newmark engine: Step 3, Eqs. (3)-(6)
# ---------------------------------------------------------------------------
def newmark_rigid(acc_g, dt, ky, keep_history=True):
    """Permanent displacement of a rigid block for one polarity.

    acc_g : 1D array, s * a_g(t) in g (the polarity is already applied).
    dt    : record time step in s.
    ky    : yield coefficient in g. Must be > 0.

    Trapezoidal rule, Eq. (5). The relative acceleration u''_rel is
    s a(t) - ay while sliding (Eq. 4) and 0 while the block moves with the
    ground. Sliding starts at the first sample with s a(t) > ay. When the
    trapezoidal velocity becomes negative, the stop time is interpolated
    linearly in the step and the velocity is set to 0.

    Returns D_cm, v_max_cms (peak sliding velocity), n_episodes, t_slide_s,
    and, if keep_history, time, acc_g, v_rel_cms, d_rel_cm.
    """
    acc_g = np.asarray(acc_g, dtype=float)
    check_record(acc_g, dt)
    if not (np.isfinite(ky) and ky > 0):
        raise ValueError(f"ky must be a positive number in g, got {ky}. "
                         "ky <= 0 means the slope is unstable without earthquake load.")

    a = acc_g * G              # a(t) = 9.80665 a_g(t), m/s^2
    ay = ky * G                # Eq. (3), m/s^2
    n = a.size

    v = 0.0                    # relative velocity, m/s
    d = 0.0                    # relative displacement, m
    acc_prev = 0.0             # u''_rel at the previous sample (0 when not sliding)
    sliding = False
    n_episodes = 0
    t_slide = 0.0
    v_max = 0.0
    if keep_history:
        v_hist = np.zeros(n)
        d_hist = np.zeros(n)

    for i in range(1, n):
        if not sliding and a[i] > ay:      # sliding starts: s a(t) > ay
            sliding = True
            n_episodes += 1
            acc_prev = 0.0                 # block was moving with the ground
        if sliding:
            acc_i = a[i] - ay                                  # Eq. (4)
            v_new = v + 0.5 * (acc_i + acc_prev) * dt          # Eq. (5), velocity
            if v_new > 0.0:
                d += 0.5 * (v_new + v) * dt                    # Eq. (5), displacement
                v = v_new
                acc_prev = acc_i
                t_slide += dt
            else:
                # Eq. (5): v < 0 -> v = 0, stop interpolated in the step
                tau = dt * v / (v - v_new) if v > 0.0 else 0.0
                d += 0.5 * v * tau
                t_slide += tau
                v = 0.0
                acc_prev = 0.0
                sliding = False
            v_max = max(v_max, v)
        if keep_history:
            v_hist[i] = v * 100.0
            d_hist[i] = d * 100.0

    out = {"D_cm": float(d * 100.0), "v_max_cms": float(v_max * 100.0),
           "n_episodes": n_episodes, "t_slide_s": float(t_slide), "ky_g": float(ky)}
    if keep_history:
        out.update({"time": np.arange(n) * dt, "acc_g": acc_g,
                    "v_rel_cms": v_hist, "d_rel_cm": d_hist})
    return out


def newmark_both_polarities(acc_g, dt, ky):
    """Eq. (6): run the engine for s = +1 and s = -1.

    Returns D_pos_cm, D_neg_cm, D_max_cm, the governing polarity and the
    peak sliding velocity of each polarity.
    """
    pos = newmark_rigid(acc_g, dt, ky, keep_history=False)
    neg = newmark_rigid(-np.asarray(acc_g), dt, ky, keep_history=False)
    gov = "+" if pos["D_cm"] >= neg["D_cm"] else "-"
    return {
        "ky_g": float(ky),
        "D_pos_cm": pos["D_cm"],
        "D_neg_cm": neg["D_cm"],
        "D_max_cm": max(pos["D_cm"], neg["D_cm"]),
        "D_mean_cm": 0.5 * (pos["D_cm"] + neg["D_cm"]),
        "governing_polarity": gov,
        "v_max_pos_cms": pos["v_max_cms"],
        "v_max_neg_cms": neg["v_max_cms"],
        "v_max_cms": pos["v_max_cms"] if gov == "+" else neg["v_max_cms"],
        "n_episodes_pos": pos["n_episodes"],
        "n_episodes_neg": neg["n_episodes"],
    }


# ---------------------------------------------------------------------------
# 4. Ground motion and empirical benchmarks, Eqs. (7b)-(10)
# ---------------------------------------------------------------------------
def arias_intensity(acc_g, dt):
    """Eq. (7b), Arias (1970): Ia = pi/(2g) * integral of a(t)^2 dt, in m/s.
    a in m/s^2; the integral over the record duration by the trapezoidal rule."""
    a = np.asarray(acc_g, dtype=float) * G
    return float(math.pi / (2.0 * G) * np.sum(0.5 * (a[1:] ** 2 + a[:-1] ** 2) * dt))


def _ratio(ac, amax):
    if not (np.isfinite(ac) and np.isfinite(amax) and ac > 0 and amax > 0):
        raise ValueError(f"ac and amax must be positive numbers in g, got ac={ac}, amax={amax}")
    return ac / amax


def ambraseys_menu_1988(ac, amax):
    """Eq. (8): D_N (cm) = 10^(0.90 + log[(1 - r)^2.53 r^-1.09]), r = ac/amax."""
    r = _ratio(ac, amax)
    if r >= 1.0:
        return 0.0
    return 10 ** (0.90 + math.log10((1 - r) ** 2.53 * r ** -1.09))


def jibson_2007_pga(ac, amax):
    """Eq. (9): D_N (cm) = 10^(0.215 + log[(1 - r)^2.341 r^-1.438]), r = ac/amax."""
    r = _ratio(ac, amax)
    if r >= 1.0:
        return 0.0
    return 10 ** (0.215 + math.log10((1 - r) ** 2.341 * r ** -1.438))


def jibson_2007_ia(ac, ia, amax):
    """Eq. (10): D_N (cm) = 10^(2.401 log Ia - 3.481 log ac - 3.230).
    Ia in m/s, ac in g. amax is used only to return 0 when ac >= amax."""
    if _ratio(ac, amax) >= 1.0:
        return 0.0
    if not (np.isfinite(ia) and ia > 0):
        raise ValueError(f"Arias intensity must be > 0 m/s, got {ia}")
    return 10 ** (2.401 * math.log10(ia) - 3.481 * math.log10(ac) - 3.230)


def benchmarks(ky, pga, ia):
    """Eqs. (8)-(10) for one ky and one record."""
    return {"D_AM88_cm": ambraseys_menu_1988(ky, pga),
            "D_J07_PGA_cm": jibson_2007_pga(ky, pga),
            "D_J07_Ia_cm": jibson_2007_ia(ky, ia, pga)}


def record_parameters(rec):
    """PGA (g) and Arias intensity (m/s) of one record."""
    return {"PGA_g": float(np.abs(rec["acc_g"]).max()),
            "Ia_ms": arias_intensity(rec["acc_g"], rec["dt"])}


# ---------------------------------------------------------------------------
# 5. Batch runs, CSV output and plots
# ---------------------------------------------------------------------------
def run_batch(files, ky_list, out_dir="results", plot_ky=None):
    """ky entered directly: Newmark displacement and benchmarks for each ky."""
    os.makedirs(out_dir, exist_ok=True)
    records = [read_at2(f) for f in files]
    nm_rows = []
    for rec in records:
        gm = record_parameters(rec)
        for ky in ky_list:
            res = newmark_both_polarities(rec["acc_g"], rec["dt"], ky)
            nm_rows.append({"record": rec["name"], **gm, "ky_over_PGA": ky / gm["PGA_g"],
                            **res, **benchmarks(ky, gm["PGA_g"], gm["Ia_ms"])})
    _write_csv(os.path.join(out_dir, "newmark_results.csv"), nm_rows)

    _plot_ky_curve(records, nm_rows, ky_list, os.path.join(out_dir, "D_vs_ky.png"))
    if plot_ky is not None:
        for rec in records:
            _plot_history(rec, plot_ky, os.path.join(out_dir, f"history_{rec['name']}_ky{plot_ky:.2f}.png"))
    return nm_rows


def run_analysis(files, slopes, out_dir="results", plots=True,
                 ky_curve=(0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30), verbose=True):
    """Full analysis, one step at a time. Each step writes its own CSV.

    files : list of PEER .AT2 paths (may be empty: then only Steps 1-2 run)
    slopes: list of dicts (name, c, phi, gamma, z, beta, dw)
    Returns a dict with the rows of every step.
    """
    os.makedirs(out_dir, exist_ok=True)
    say = print if verbose else (lambda *a, **k: None)
    names = [s.get("name", "slope") for s in slopes]
    if len(set(names)) != len(names):
        raise ValueError(f"slope names must be unique, got {names}")

    # Steps 1-2: stability
    step1, step2 = [], []
    for s in slopes:
        r1, r2 = stability_check(s)
        step1.append(r1)
        step2.append(r2)

    say("\nSTEP 1  Factor of safety, Eq. (1)")
    say(f"  {'slope':16s} {'sigma':>8s} {'u':>7s} {'sigma_eff':>9s} {'tau_r':>8s} {'tau_d':>8s} {'FS':>6s}  status")
    for r in step1:
        say(f"  {r['slope']:16s} {r['sigma_kPa']:8.2f} {r['u_kPa']:7.2f} {r['sigma_eff_kPa']:9.2f} "
            f"{r['tau_resist_kPa']:8.2f} {r['tau_drive_kPa']:8.2f} {r['FS']:6.3f}  {r['status']}")
    say("  (kPa on the slip plane; tau_r = numerator, tau_d = denominator of Eq. 1)")
    _write_csv(os.path.join(out_dir, "step1_static_FS.csv"), step1)

    say("\nSTEP 2  Yield acceleration, Eq. (2) ky = (FS - 1) sin(beta), Eq. (3) ay = ky g")
    say(f"  {'slope':16s} {'FS':>7s} {'FS-1':>7s} {'sin b':>7s} {'ky (g)':>8s} {'ay (m/s2)':>10s}")
    for r in step2:
        say(f"  {r['slope']:16s} {r['FS_static']:7.3f} {r['FS_minus_1']:7.3f} {r['sin_beta']:7.4f} "
            f"{r['ky_g']:8.4f} {r['ay_ms2']:10.3f}"
            + ("" if np.isfinite(r["ky_g"]) else "   <- " + r["note"]))
    _write_csv(os.path.join(out_dir, "step2_yield_acceleration.csv"), step2)

    # Step 3: Newmark displacement and benchmarks for each slope and record
    records = [read_at2(f) for f in files]
    gms = [record_parameters(rec) for rec in records]
    step3 = []
    if not records:
        say("\nSTEP 3  skipped (no .AT2 records given)")
        return {"step1": step1, "step2": step2, "step3": step3}
    for s2 in step2:
        for rec, gm in zip(records, gms):
            row = {"slope": s2["slope"], "record": rec["name"], "FS_static": s2["FS_static"],
                   "ky_g": s2["ky_g"], **gm}
            if not np.isfinite(s2["ky_g"]):
                nan = float("nan")
                row.update({"ky_over_PGA": nan, "D_pos_cm": nan, "D_neg_cm": nan, "D_max_cm": nan,
                            "governing_polarity": "", "v_max_cms": nan,
                            "v_max_pos_cms": nan, "v_max_neg_cms": nan,
                            "n_episodes_pos": "", "n_episodes_neg": "",
                            "D_AM88_cm": nan, "D_J07_PGA_cm": nan, "D_J07_Ia_cm": nan,
                            "result": "not computed: FS <= 1"})
            else:
                res = newmark_both_polarities(rec["acc_g"], rec["dt"], s2["ky_g"])
                row.update({"ky_over_PGA": s2["ky_g"] / gm["PGA_g"],
                            "D_pos_cm": res["D_pos_cm"], "D_neg_cm": res["D_neg_cm"],
                            "D_max_cm": res["D_max_cm"],
                            "governing_polarity": res["governing_polarity"],
                            "v_max_cms": res["v_max_cms"],
                            "v_max_pos_cms": res["v_max_pos_cms"],
                            "v_max_neg_cms": res["v_max_neg_cms"],
                            "n_episodes_pos": res["n_episodes_pos"],
                            "n_episodes_neg": res["n_episodes_neg"],
                            **benchmarks(s2["ky_g"], gm["PGA_g"], gm["Ia_ms"]),
                            "result": "no sliding (ky >= PGA)" if res["D_max_cm"] == 0 else "slides"})
            step3.append(row)
    say("\nSTEP 3  Newmark sliding block, Eqs. (3)-(6), with benchmarks Eqs. (8)-(10)")
    say(f"  {'slope':14s} {'record':24s} {'ky':>6s} {'PGA':>6s} {'Ia':>6s} {'D+':>7s} {'D-':>7s} "
        f"{'Dmax':>7s} {'vmax':>7s} | {'AM88':>7s} {'J07PGA':>7s} {'J07Ia':>7s}")
    for r in step3:
        if np.isfinite(r["ky_g"]):
            say(f"  {r['slope']:14s} {r['record']:24s} {r['ky_g']:6.3f} {r['PGA_g']:6.3f} {r['Ia_ms']:6.3f} "
                f"{r['D_pos_cm']:7.2f} {r['D_neg_cm']:7.2f} {r['D_max_cm']:7.2f} {r['v_max_cms']:7.2f} | "
                f"{r['D_AM88_cm']:7.2f} {r['D_J07_PGA_cm']:7.2f} {r['D_J07_Ia_cm']:7.2f}")
        else:
            say(f"  {r['slope']:14s} {r['record']:24s}   {r['result']}")
    say("  (ky, PGA in g; Ia in m/s; D in cm; vmax = peak sliding velocity in cm/s)")
    _write_csv(os.path.join(out_dir, "step3_newmark_displacement.csv"), step3)

    if plots:
        curve = []
        for rec in records:
            for ky in ky_curve:
                curve.append({"record": rec["name"], "ky_g": ky,
                              "D_max_cm": newmark_both_polarities(rec["acc_g"], rec["dt"], ky)["D_max_cm"]})
        _plot_ky_curve(records, curve, ky_curve, os.path.join(out_dir, "D_vs_ky.png"),
                       marks=[(r["slope"], r["ky_g"]) for r in step2 if np.isfinite(r["ky_g"])])
        for s2 in step2:
            if not np.isfinite(s2["ky_g"]):
                continue
            for rec in records:
                if s2["ky_g"] >= np.abs(rec["acc_g"]).max():
                    continue  # no sliding, nothing to show
                _plot_history(rec, s2["ky_g"],
                              os.path.join(out_dir, f"history_{_safe(s2['slope'])}_{rec['name']}.png"),
                              title_prefix=f"{s2['slope']}: ")
    say(f"\nTables and plots written to: {os.path.abspath(out_dir)}")
    return {"step1": step1, "step2": step2, "step3": step3}


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name))


def _write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for row in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})


def _get_plt():
    import matplotlib
    matplotlib.use("Agg")  # works without a screen
    import matplotlib.pyplot as plt
    return plt


def _record_key(name):
    """Group the two horizontal components of one PEER record.

    "RSN139_TABAS_DAY-L1" -> ("RSN139", "RSN139 TABAS").
    The first token is the record serial number (RSN); the second names the
    earthquake. Both components of one record share this key, so they are
    drawn in the same colour and appear once in the legend.
    """
    parts = str(name).split("_")
    rsn = parts[0]
    event = parts[1] if len(parts) > 1 else ""
    return rsn, (f"{rsn} {event}".strip() if event else rsn)


def _plot_ky_curve(records, nm_rows, ky_list, path, marks=()):
    """D_N,max against ky, one line per component.

    Colour identifies the record (both of its horizontal components share it);
    line style and marker identify the component within that record. The
    legend lists each record once and sits outside the axes, so the figure
    stays readable from 2 components up to about 40.
    """
    plt = _get_plt()

    # Group the components by record, keeping the order they were given in.
    groups, order = {}, []
    for rec in records:
        rsn, label = _record_key(rec["name"])
        if rsn not in groups:
            groups[rsn] = {"label": label, "recs": []}
            order.append(rsn)
        groups[rsn]["recs"].append(rec)

    n_rec = len(order)
    cmap = plt.get_cmap("tab10" if n_rec <= 10 else "tab20")
    n_slot = 10 if n_rec <= 10 else 20
    colours = {rsn: cmap(i % n_slot) for i, rsn in enumerate(order)}
    styles = [("-", "o"), ("--", "s"), (":", "^"), ("-.", "D")]

    # Wider canvas when the legend has many entries, so the axes keep their size.
    width = 6.5 if n_rec <= 4 else 9.0
    height = 4.2 if n_rec <= 8 else 5.2
    fig, ax = plt.subplots(figsize=(width, height))

    for rsn in order:
        for j, rec in enumerate(groups[rsn]["recs"]):
            rows = [r for r in nm_rows if r["record"] == rec["name"]]
            ky = [r["ky_g"] for r in rows]
            dmax = [max(r["D_max_cm"], 1e-3) for r in rows]
            ls, mk = styles[j % len(styles)]
            ax.semilogy(ky, dmax, ls=ls, marker=mk, ms=4, lw=1.2,
                        color=colours[rsn])

    for name, ky in marks:
        ax.axvline(ky, color="0.4", ls="--", lw=0.9)
        ax.text(ky, 1.0, f" {name}\n ky={ky:.3f}", transform=ax.get_xaxis_transform(),
                fontsize=7, va="top", ha="left", color="0.25")

    ax.set_xlabel("Yield acceleration, ky (g)")
    ax.set_ylabel("Permanent displacement, D_N,max (cm)")
    ax.set_ylim(bottom=1e-2)
    ax.grid(True, which="both", ls=":", lw=0.6)
    ax.set_title("Rigid-block Newmark displacement vs ky")

    # Legend outside the axes: one entry per record, then the component key.
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=colours[r], lw=1.8, label=groups[r]["label"])
               for r in order]
    n_comp = max(len(groups[r]["recs"]) for r in order)
    if n_comp > 1:
        handles.append(Line2D([], [], color="none", label=""))
        for j in range(n_comp):
            ls, mk = styles[j % len(styles)]
            handles.append(Line2D([], [], color="0.35", ls=ls, marker=mk, ms=4,
                                  lw=1.2, label=f"component {j + 1}"))
    ncol = 1 if n_rec <= 14 else 2
    ax.legend(handles=handles, fontsize=7.5, loc="upper left",
              bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0, ncol=ncol,
              frameon=False)

    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_history(rec, ky, path, title_prefix=""):
    plt = _get_plt()
    both = newmark_both_polarities(rec["acc_g"], rec["dt"], ky)
    sign = 1.0 if both["governing_polarity"] == "+" else -1.0
    res = newmark_rigid(sign * rec["acc_g"], rec["dt"], ky)
    t = res["time"]
    fig, axs = plt.subplots(3, 1, figsize=(6.5, 6.0), sharex=True)
    axs[0].plot(t, res["acc_g"], lw=0.6, color="0.3")
    axs[0].axhline(ky, color="C3", ls="--", lw=1.0, label=f"ky = {ky:.3f} g")
    axs[0].set_ylabel("s·a (g)")
    axs[0].legend(loc="upper right", fontsize=8)
    axs[1].plot(t, res["v_rel_cms"], lw=0.9, color="C0")
    axs[1].set_ylabel("v rel (cm/s)")
    axs[1].text(0.01, 0.9, f"peak sliding velocity = {res['v_max_cms']:.1f} cm/s",
                transform=axs[1].transAxes, fontsize=8, va="top")
    axs[2].plot(t, res["d_rel_cm"], lw=1.2, color="C0")
    axs[2].set_ylabel("D (cm)")
    axs[2].set_xlabel("Time (s)")
    axs[0].set_title(f"{title_prefix}{rec['name']}, polarity {both['governing_polarity']}, "
                     f"D = {res['D_cm']:.2f} cm")
    for ax in axs:
        ax.grid(True, ls=":", lw=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(
        description="Rigid-block Newmark tool, CE 665 Group 1 (formulas of the Phase 2 report)")
    ap.add_argument("files", nargs="+", help="PEER .AT2 acceleration files (units of g)")
    g = ap.add_argument_group("slope and soil (one slope)")
    g.add_argument("--c", type=float, help="effective cohesion c' (kPa)")
    g.add_argument("--phi", type=float, help="effective friction angle phi' (degrees)")
    g.add_argument("--gamma", type=float, help="soil unit weight (kN/m^3)")
    g.add_argument("--z", type=float, help="vertical depth of the slip plane (m)")
    g.add_argument("--beta", type=float, help="slope angle (degrees)")
    g.add_argument("--dw", type=float, default=None,
                   help="vertical depth of the water table (m); omit for a dry slope")
    g.add_argument("--name", default="slope_1", help="name of the slope case")
    ap.add_argument("--slopes", help="CSV with several slope cases (see the file header)")
    ap.add_argument("--gamma-w", type=float, default=GAMMA_W, help="unit weight of water (kN/m^3)")
    ap.add_argument("--ky", nargs="+", type=float, default=None,
                    help="ky entered directly, in g (no soil parameters needed)")
    ap.add_argument("--out", default="results", help="output folder")
    ap.add_argument("--plot-ky", type=float, default=None,
                    help="with --ky: ky (g) for the a/v/D time-history plots")
    ap.add_argument("--no-plots", action="store_true", help="skip the plots")
    args = ap.parse_args()

    soil = [args.c, args.phi, args.gamma, args.z, args.beta]
    if args.slopes or any(v is not None for v in soil):
        if args.slopes:
            slopes = read_slopes_csv(args.slopes)
        else:
            if any(v is None for v in soil):
                ap.error("for one slope give all of --c --phi --gamma --z --beta (and --dw if wet)")
            slopes = [{"name": args.name, "c": args.c, "phi": args.phi, "gamma": args.gamma,
                       "z": args.z, "beta": args.beta, "dw": args.dw}]
        for s in slopes:
            s["gamma_w"] = args.gamma_w
        run_analysis(args.files, slopes, out_dir=args.out, plots=not args.no_plots)
        return

    if args.ky is None:
        ap.error("give soil parameters (--c --phi --gamma --z --beta), --slopes FILE, or --ky values")
    for k in args.ky:
        if not k > 0:
            ap.error(f"ky must be > 0, got {k}")
    nm = run_batch(args.files, args.ky, args.out, args.plot_ky)
    print(f"{'record':28s} {'ky':>5s} {'D+ (cm)':>8s} {'D- (cm)':>8s} {'Dmax':>8s} {'vmax':>8s} | "
          f"{'AM88':>7s} {'J07PGA':>7s} {'J07Ia':>7s}")
    for r in nm:
        print(f"{r['record']:28s} {r['ky_g']:5.2f} {r['D_pos_cm']:8.2f} {r['D_neg_cm']:8.2f} "
              f"{r['D_max_cm']:8.2f} {r['v_max_cms']:8.2f} | {r['D_AM88_cm']:7.2f} "
              f"{r['D_J07_PGA_cm']:7.2f} {r['D_J07_Ia_cm']:7.2f}")
    print("(D in cm, vmax = peak sliding velocity in cm/s)")
    print(f"\nTables and plots written to: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
