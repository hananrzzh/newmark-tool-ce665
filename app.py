"""
app.py
Web interface for newmark_tool.py
CE 665 Term Project, Group 1, Track A

This page only calls the functions in newmark_tool.py. It does not change
any equation or the Newmark engine. The only extra operation is the optional
amplitude scaling of a record to a target PGA (acc x target / PGA).

Run:
    pip install -r requirements.txt
    streamlit run app.py
"""

import math
import os
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import newmark_tool as nt

KY_CURVE = (0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30)  # same as run_analysis()


# ---------------------------------------------------------------------------
# Helpers (no engineering formulas here)
# ---------------------------------------------------------------------------
def read_uploaded_at2(uploaded):
    """Save an uploaded file to a temporary folder and read it with nt.read_at2."""
    folder = tempfile.mkdtemp()
    path = os.path.join(folder, os.path.basename(uploaded.name))
    with open(path, "wb") as f:
        f.write(uploaded.getvalue())
    try:
        return nt.read_at2(path)
    except ValueError as e:
        raise ValueError(str(e).replace(path, uploaded.name)) from None
    finally:
        os.remove(path)
        os.rmdir(folder)


def parse_ky_list(text):
    """Turn '0.05, 0.10 0.2' into [0.05, 0.10, 0.2]. Raises ValueError."""
    parts = text.replace(";", ",").replace(",", " ").split()
    if not parts:
        raise ValueError("enter at least one ky value")
    out = []
    for p in parts:
        try:
            k = float(p)
        except ValueError:
            raise ValueError(f"'{p}' is not a number") from None
        if not (math.isfinite(k) and k > 0):
            raise ValueError(f"ky must be > 0, got {p}")
        out.append(k)
    return sorted(set(out))


def table(rows):
    return pd.DataFrame(rows)


def csv_button(df, label, filename, key):
    st.download_button(label, df.to_csv(index=False).encode("utf-8"),
                       file_name=filename, mime="text/csv", key=key)


def fmt_float(df, digits=4):
    return df.style.format(precision=digits, na_rep="-")


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Newmark Sliding-Block Tool", layout="wide")
st.title("Rigid-Block Newmark Sliding Tool")
st.caption("CE 665 Geotechnical Earthquake Engineering, Group 1, Track A. "
           "Units: acceleration and ky in g, D in cm, v in cm/s. "
           "Polarity + uses the record as given, polarity - multiplies it by -1.")

# ---------------- Sidebar: inputs ----------------
sb = st.sidebar
sb.header("1. Slope resistance")
mode = sb.radio("How is ky obtained?",
                ["From soil parameters (Eqs. 1 to 3)", "Enter ky directly"])

slope = None
ky_direct_text = None
if mode.startswith("From soil"):
    name = sb.text_input("Slope name", "slope_1")
    c = sb.number_input("Effective cohesion c' (kPa)", value=10.0, step=1.0)
    phi = sb.number_input("Effective friction angle phi' (deg)", value=30.0, step=1.0)
    gamma = sb.number_input("Unit weight gamma (kN/m3)", value=19.0, step=0.5)
    z = sb.number_input("Vertical depth of slip plane z (m)", value=3.0, step=0.5)
    beta = sb.number_input("Slope angle beta (deg)", value=25.0, step=1.0)
    dry = sb.checkbox("Dry slope (no water table)", value=False)
    dw = None if dry else sb.number_input("Water table depth dw (m, vertical)", value=1.5, step=0.5)
    gamma_w = sb.number_input("Unit weight of water gamma_w (kN/m3)", value=nt.GAMMA_W, step=0.01)
    slope = {"name": name or "slope_1", "c": c, "phi": phi, "gamma": gamma,
             "z": z, "beta": beta, "dw": dw, "gamma_w": gamma_w}
else:
    ky_direct_text = sb.text_input("ky values in g (comma separated)", "0.05, 0.10, 0.20")

sb.header("2. Ground motion")
uploads = sb.file_uploader("PEER NGA-West2 .AT2 files (units of g)",
                           type=["at2", "AT2"], accept_multiple_files=True)
do_scale = sb.checkbox("Scale each record to a target PGA", value=False,
                       help="Not part of newmark_tool.py. Scale factor = target PGA / record PGA.")
target_pga = sb.number_input("Target PGA (g)", value=0.30, step=0.05) if do_scale else None

# ---------------- Step 1 and 2 ----------------
input_errors = []
step1 = step2 = None
ky_list = []

if slope is not None:
    try:
        step1, step2 = nt.stability_check(slope)
        if math.isfinite(step2["ky_g"]):
            ky_list = [step2["ky_g"]]
    except ValueError as e:
        input_errors.append(f"Slope input: {e}")
else:
    try:
        ky_list = parse_ky_list(ky_direct_text)
    except ValueError as e:
        input_errors.append(f"ky input: {e}")

if do_scale and not (math.isfinite(target_pga) and 0 < target_pga <= 5.0):
    input_errors.append(f"Target PGA must be between 0 and 5 g, got {target_pga}")

# ---------------- Records ----------------
records = []
for up in uploads or []:
    try:
        rec = read_uploaded_at2(up)
        pga0 = float(np.abs(rec["acc_g"]).max())
        rec["PGA_original_g"] = pga0
        rec["scale_factor"] = 1.0
        if do_scale and not input_errors:
            if pga0 == 0:
                raise ValueError("record has zero acceleration, cannot scale")
            rec["scale_factor"] = target_pga / pga0
            rec["acc_g"] = rec["acc_g"] * rec["scale_factor"]
            nt.check_record(rec["acc_g"], rec["dt"], rec["name"])
        records.append(rec)
    except Exception as e:  # any bad file is reported and skipped
        input_errors.append(f"File '{up.name}' was not used: {e}")

names = [r["name"] for r in records]
if len(set(names)) != len(names):
    input_errors.append("Two uploaded files have the same name. Each record needs a unique file name.")

for msg in input_errors:
    st.error(msg)

# ---------------- Step 3 ----------------
step3 = []
for rec in records:
    gm = nt.record_parameters(rec)
    for ky in ky_list:
        res = nt.newmark_both_polarities(rec["acc_g"], rec["dt"], ky)
        step3.append({
            "slope": slope["name"] if slope else "ky input",
            "record": rec["name"], "scale_factor": rec["scale_factor"],
            "PGA_g": gm["PGA_g"], "Ia_ms": gm["Ia_ms"], "ky_g": ky,
            "ky_over_PGA": ky / gm["PGA_g"],
            "D_pos_cm": res["D_pos_cm"], "D_neg_cm": res["D_neg_cm"],
            "D_max_cm": res["D_max_cm"], "D_mean_cm": res["D_mean_cm"],
            "governing_polarity": res["governing_polarity"],
            "v_max_cms": res["v_max_cms"],
            "n_episodes_pos": res["n_episodes_pos"], "n_episodes_neg": res["n_episodes_neg"],
            **nt.benchmarks(ky, gm["PGA_g"], gm["Ia_ms"]),
            "result": "no sliding (ky >= PGA)" if res["D_max_cm"] == 0 else "slides",
        })

# ---------------- Tabs ----------------
tabs = st.tabs(["Steps 1 and 2: slope", "Step 3: Newmark results", "Time history",
                "D vs ky", "Verification", "Help and limits"])

# Tab 1: slope
with tabs[0]:
    if slope is None:
        st.info("ky is entered directly, so Steps 1 and 2 are skipped. "
                f"ky values used: {', '.join(f'{k:g}' for k in ky_list) or 'none'} g")
    elif step1 is not None:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Static FS, Eq. (1)", f"{step1['FS']:.3f}")
        m2.metric("ky (g), Eq. (2)", "-" if not math.isfinite(step2["ky_g"]) else f"{step2['ky_g']:.4f}")
        m3.metric("ay (m/s2), Eq. (3)", "-" if not math.isfinite(step2["ay_ms2"]) else f"{step2['ay_ms2']:.3f}")
        m4.metric("Pore pressure u (kPa)", f"{step1['u_kPa']:.2f}")
        if step1["FS"] <= 1.0:
            st.error("FS <= 1: the slope fails without an earthquake. "
                     "Newmark analysis is not applicable. Change the slope inputs.")
        else:
            st.success(f"Stable under static load. {step2['note']}")
        st.subheader("Step 1: factor of safety (stresses on the slip plane, kPa)")
        st.dataframe(fmt_float(table([step1])), hide_index=True, width="stretch")
        st.subheader("Step 2: yield acceleration")
        st.dataframe(fmt_float(table([step2])), hide_index=True, width="stretch")
        st.caption("u is computed for seepage parallel to the slope: "
                   "u = gamma_w (z - dw) cos^2(beta), and u = 0 if dw >= z or dry.")
        c1, c2 = st.columns(2)
        with c1:
            csv_button(table([step1]), "Download Step 1 (CSV)", "step1_static_FS.csv", "dl1")
        with c2:
            csv_button(table([step2]), "Download Step 2 (CSV)", "step2_yield_acceleration.csv", "dl2")

# Tab 2: results
with tabs[1]:
    if not records:
        st.info("Upload one or more .AT2 files in the sidebar to run Step 3.")
    elif not ky_list:
        st.warning("No valid ky, so Step 3 was not run.")
    else:
        df3 = table(step3)
        if len(step3) == 1:
            r = step3[0]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("D_N+ (cm)", f"{r['D_pos_cm']:.2f}")
            k2.metric("D_N- (cm)", f"{r['D_neg_cm']:.2f}")
            k3.metric("D_N,max (cm)", f"{r['D_max_cm']:.2f}")
            k4.metric("Peak sliding velocity (cm/s)", f"{r['v_max_cms']:.2f}")
        st.subheader("Newmark displacement, Eqs. (3) to (6), with empirical benchmarks, Eqs. (8) to (10)")
        st.dataframe(fmt_float(df3, 3), hide_index=True, width="stretch")
        st.caption("D_AM88 = Ambraseys and Menu (1988); D_J07_PGA and D_J07_Ia = Jibson (2007). "
                   "Benchmarks are set to 0 when ky >= PGA.")
        csv_button(df3, "Download Step 3 (CSV)", "step3_newmark_displacement.csv", "dl3")

# Tab 3: time history
with tabs[2]:
    if not records or not ky_list:
        st.info("Needs at least one record and one valid ky.")
    else:
        c1, c2, c3 = st.columns(3)
        rec_name = c1.selectbox("Record", names)
        ky_sel = c2.selectbox("ky (g)", ky_list, format_func=lambda k: f"{k:.4f}")
        rec = records[names.index(rec_name)]
        both = nt.newmark_both_polarities(rec["acc_g"], rec["dt"], ky_sel)
        pol = c3.radio("Polarity", ["governing", "+", "-"], horizontal=True)
        s = both["governing_polarity"] if pol == "governing" else pol
        sign = 1.0 if s == "+" else -1.0
        res = nt.newmark_rigid(sign * rec["acc_g"], rec["dt"], ky_sel)

        fig, axs = plt.subplots(3, 1, figsize=(9, 6.5), sharex=True)
        t = res["time"]
        axs[0].plot(t, res["acc_g"], lw=0.6, color="0.3")
        axs[0].axhline(ky_sel, color="C3", ls="--", lw=1.0, label=f"ky = {ky_sel:.3f} g")
        axs[0].set_ylabel("s·a (g)")
        axs[0].legend(loc="upper right", fontsize=8)
        axs[1].plot(t, res["v_rel_cms"], lw=0.9, color="C0")
        axs[1].set_ylabel("v rel (cm/s)")
        axs[2].plot(t, res["d_rel_cm"], lw=1.2, color="C0")
        axs[2].set_ylabel("D (cm)")
        axs[2].set_xlabel("Time (s)")
        axs[0].set_title(f"{rec['name']}, polarity {s}, D = {res['D_cm']:.2f} cm, "
                         f"peak sliding velocity = {res['v_max_cms']:.1f} cm/s")
        for ax in axs:
            ax.grid(True, ls=":", lw=0.6)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption(f"Sliding episodes: {res['n_episodes']}. Total sliding time: {res['t_slide_s']:.3f} s.")
        hist = pd.DataFrame({"time_s": t, "s_a_g": res["acc_g"],
                             "v_rel_cms": res["v_rel_cms"], "d_rel_cm": res["d_rel_cm"]})
        csv_button(hist, "Download time history (CSV)",
                   f"history_{nt._safe(rec['name'])}_ky{ky_sel:.3f}_pol{'pos' if s == '+' else 'neg'}.csv",
                   "dl4")

# Tab 4: D vs ky
with tabs[3]:
    if not records:
        st.info("Upload one or more .AT2 files to draw the curve.")
    else:
        kys = sorted(set(KY_CURVE) | set(ky_list))
        rows = []
        for rec in records:
            for ky in kys:
                rows.append({"record": rec["name"], "ky_g": ky,
                             "D_max_cm": nt.newmark_both_polarities(rec["acc_g"], rec["dt"], ky)["D_max_cm"]})
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for rec in records:
            rr = [r for r in rows if r["record"] == rec["name"]]
            ax.semilogy([r["ky_g"] for r in rr], [max(r["D_max_cm"], 1e-3) for r in rr],
                        marker="o", lw=1.2, label=rec["name"])
        if slope is not None:
            for ky in ky_list:
                ax.axvline(ky, color="0.4", ls="--", lw=0.9)
                ax.text(ky, 1.0, f" {slope['name']}\n ky={ky:.3f}", transform=ax.get_xaxis_transform(),
                        fontsize=7, va="top", ha="left", color="0.25")
        ax.set_xlabel("Yield acceleration, ky (g)")
        ax.set_ylabel("Permanent displacement, D_N,max (cm)")
        ax.set_ylim(bottom=1e-2)
        ax.grid(True, which="both", ls=":", lw=0.6)
        ax.legend(fontsize=8)
        ax.set_title("Rigid-block Newmark displacement vs ky")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Values below 0.001 cm are drawn at 0.001 cm so they show on the log axis.")
        csv_button(table(rows), "Download curve data (CSV)", "D_vs_ky.csv", "dl5")

# Tab 5: verification
with tabs[4]:
    st.subheader("Closed-form check: rectangular pulse, Eq. (7a), Newmark (1965)")
    st.markdown("Base acceleration a = A for 0 <= t <= t0, then 0. "
                "Closed form: D = V^2 / (2 g N) (1 - N/A), with V = A g t0 and N = ky.")
    c1, c2, c3 = st.columns(3)
    A = c1.number_input("Pulse amplitude A (g)", value=0.5, step=0.05)
    t0 = c2.number_input("Pulse duration t0 (s)", value=0.2, step=0.05)
    dtp = c3.selectbox("Time step dt (s)", [0.02, 0.01, 0.005, 0.002, 0.001, 0.0005], index=4)
    ky_txt = st.text_input("ky values (g)", "0.05, 0.10, 0.20, 0.30, 0.40")
    try:
        if not (A > 0 and t0 > 0):
            raise ValueError("A and t0 must be > 0")
        kyv = parse_ky_list(ky_txt)
        tp = np.arange(0.0, t0 + 3.0 + dtp / 2, dtp)
        pulse = np.where(tp <= t0 + 1e-9, A, 0.0)
        vrows = []
        for ky in kyv:
            V = A * nt.G * t0
            exact = 0.0 if ky >= A else V ** 2 / (2 * nt.G * ky) * (1 - ky / A) * 100.0
            tool = nt.newmark_rigid(pulse, dtp, ky, keep_history=False)["D_cm"]
            err = (tool - exact) / exact * 100.0 if exact > 0 else float("nan")
            vrows.append({"ky_g": ky, "closed_form_cm": exact, "tool_cm": tool, "error_pct": err})
        dfv = table(vrows)
        st.dataframe(fmt_float(dfv, 3), hide_index=True, width="stretch")
        csv_button(dfv, "Download verification table (CSV)", "verification_pulse.csv", "dl6")
    except ValueError as e:
        st.error(f"Verification input: {e}")

# Tab 6: help
with tabs[5]:
    st.markdown("""
**What the tool does**

1. Step 1: static factor of safety of an infinite slope, Eq. (1) (Skempton and DeLory 1957).
2. Step 2: yield acceleration ky = (FS - 1) sin(beta), Eq. (2), and ay = ky g, Eq. (3) (Newmark 1965).
3. Step 3: rigid-block Newmark integration for each record, both polarities, Eqs. (4) to (6).
   Trapezoidal rule at the record time step. Sliding stops when the relative velocity returns to 0.
4. Empirical benchmarks: Ambraseys and Menu (1988), Jibson (2007) PGA and Arias-intensity models.

**Inputs and units**

| Input | Unit | Note |
|---|---|---|
| c' | kPa | >= 0 |
| phi', beta | degrees | 0 <= phi' < 90, 0 < beta < 90 |
| gamma, gamma_w | kN/m3 | gamma must be larger than gamma_w |
| z, dw | m | vertical, from the ground surface; dw empty = dry |
| ky | g | must be > 0 |
| .AT2 record | g | PEER format, line 3 must say UNITS OF G |

**Sign convention**: polarity + uses the record as given (positive = downslope).
Polarity - multiplies the record by -1. D_N,max is the larger of the two.

**Limits of validity**

- Rigid block only. No flexible (decoupled or coupled) response.
- Downslope sliding only. No upslope sliding.
- One horizontal component at a time. No vertical acceleration.
- ky is constant during shaking (no strength loss, no pore pressure rise).
- Infinite-slope model with seepage parallel to the slope for ky from soil parameters.
- Empirical models are used outside their data range at your own risk.
- If FS <= 1 the slope fails without an earthquake and Newmark is not run.
""")
