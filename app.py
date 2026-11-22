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
    return df.style.format(precision=digits, na_rep="n/a")


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Newmark Sliding-Block Tool", layout="wide")
st.title("Rigid-Block Newmark Sliding Tool")
st.caption("CE 665 Geotechnical Earthquake Engineering, Group 1, Track A")

st.markdown("""
This tool estimates how far a slope may slide during an earthquake.
It uses the rigid sliding-block method of Newmark (1965). The soil above the slip
surface is treated as a rigid block. The block slides only when the ground acceleration
is larger than the **yield acceleration ky**. The tool adds up these small slips over the
whole record and reports the **permanent displacement D_N**. D_N is an index of slope
performance during shaking, not an exact prediction of field movement.
""")

q1, q2, q3 = st.columns(3)
q1.markdown("**1. Describe the slope**  \n"
            "In the sidebar, enter the soil and slope parameters to get FS and ky, "
            "or type ky directly.")
q2.markdown("**2. Add earthquake records**  \n"
            "Upload one or more PEER NGA-West2 .AT2 files (acceleration in g). "
            "Scaling to a target PGA is optional.")
q3.markdown("**3. Read the results**  \n"
            "Use the tabs below. The Method tab explains the equations. "
            "The Glossary tab explains every term and symbol.")

st.caption("Units: acceleration and ky in g, D in cm, v in cm/s. "
           "Polarity + uses the record as given, polarity - multiplies it by -1. "
           "Rigid block, downslope sliding only. See Help and limits.")
st.divider()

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
            "governing_polarity": "positive (+)" if res["governing_polarity"] == "+" else "negative (-)",
            "v_max_cms": res["v_max_cms"],
            "n_episodes_pos": res["n_episodes_pos"], "n_episodes_neg": res["n_episodes_neg"],
            **nt.benchmarks(ky, gm["PGA_g"], gm["Ia_ms"]),
            "result": "no sliding (ky >= PGA)" if res["D_max_cm"] == 0 else "slides",
        })

# ---------------- Tabs ----------------
tabs = st.tabs(["Steps 1 and 2: slope", "Step 3: Newmark results", "Time history",
                "D vs ky", "Verification", "Method", "Glossary", "Help and limits"])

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
        marks = [(slope["name"], ky) for ky in ky_list] if slope is not None else []
        # Same figure function as the command-line tool, so the web figure
        # matches the figures in the report.
        png_dir = tempfile.mkdtemp()
        png = os.path.join(png_dir, "D_vs_ky.png")
        try:
            nt._plot_ky_curve(records, rows, kys, png, marks=marks)
            st.image(png)
        finally:
            if os.path.exists(png):
                os.remove(png)
            os.rmdir(png_dir)
        st.caption("Colour = record (both horizontal components of one record share a colour). "
                   "Line style = component. Values below 0.001 cm are drawn at 0.001 cm "
                   "so they show on the log axis.")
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
        st.dataframe(dfv.style.format({"ky_g": "{:.3f}", "closed_form_cm": "{:.4f}",
                                       "tool_cm": "{:.4f}", "error_pct": "{:+.2e}"}, na_rep="n/a"),
                     hide_index=True, width="stretch")
        st.caption("error_pct = (tool - closed form) / closed form x 100, in percent.")
        csv_button(dfv, "Download verification table (CSV)", "verification_pulse.csv", "dl6")
    except ValueError as e:
        st.error(f"Verification input: {e}")

# Tab 6: method
with tabs[5]:
    st.subheader("What the method does")
    st.markdown("""
An earthquake can push a slope that is stable under its own weight past its strength
for short moments. Each time this happens, the soil mass above the slip surface slides
a little. Newmark (1965) modelled this mass as a **rigid block on an inclined plane**.
The block moves only when the ground acceleration is larger than a threshold, the
**yield acceleration**. Adding up all these small slips gives the **permanent displacement**
at the end of shaking.

The tool works in three steps. Each step has its own table, so every number can be
checked by hand.
""")
    st.markdown("""
| Step | Input | Output | Equations |
|---|---|---|---|
| 1. Static stability | c', phi', gamma, z, beta, dw | FS | (1) |
| 2. Yield acceleration | FS, beta | ky, ay | (2), (3) |
| 3. Sliding block | ky, a(t) from an .AT2 record | D_N+, D_N-, D_N,max, v_max | (4) to (6) |
| Check | ky, PGA, Ia | Empirical D_N | (7b) to (10) |
| Verification | Rectangular pulse | Error against the exact answer | (7a) |
""")

    st.subheader("Step 1: factor of safety of an infinite slope")
    st.markdown("The slip plane is parallel to the ground surface at vertical depth z. "
                "Water flows parallel to the slope (seepage parallel to the slope).")
    st.latex(r"FS = \frac{c' + (\gamma z \cos^2\beta - u)\tan\phi'}{\gamma z \sin\beta \cos\beta} \qquad (1)")
    st.latex(r"u = \gamma_w (z - d_w)\cos^2\beta, \qquad u = 0 \text{ if } d_w \ge z \text{ or dry}")
    st.markdown("The top line is the shear strength on the slip plane. The bottom line is the "
                "shear stress from the weight of the soil. If FS <= 1, the slope fails without an "
                "earthquake, and the tool stops here.")

    st.subheader("Step 2: yield acceleration")
    st.latex(r"k_y = (FS - 1)\sin\beta \quad [g] \qquad (2) \qquad\qquad a_y = k_y\, g \qquad (3)")
    st.markdown("ky is the acceleration, in units of g, at which FS drops to 1 and the block "
                "starts to slide. A larger FS or a steeper slope gives a larger ky. "
                "ky can also be typed in directly, for example from a Bishop or Spencer analysis.")

    st.subheader("Step 3: rigid-block integration")
    st.markdown("The record is used twice: as recorded (polarity +) and multiplied by -1 "
                "(polarity -), because the downslope direction of a record is not known in advance.")
    st.latex(r"\ddot u_{rel}(t) = s\,a(t) - a_y \quad \text{while sliding} \qquad (4)")
    st.latex(r"v_i = v_{i-1} + \tfrac{1}{2}(\ddot u_i + \ddot u_{i-1})\,\Delta t, \qquad "
             r"d_i = d_{i-1} + \tfrac{1}{2}(v_i + v_{i-1})\,\Delta t \qquad (5)")
    st.latex(r"D_{N+} = d_{end}(s=+1), \quad D_{N-} = d_{end}(s=-1), \quad "
             r"D_{N,max} = \max(D_{N+}, D_{N-}) \qquad (6)")
    st.markdown("""
1. The block is at rest. It starts to slide when s·a(t) > ay.
2. While sliding, the relative acceleration (4) is integrated twice with the trapezoidal rule (5).
3. The relative velocity grows while s·a(t) > ay and falls when s·a(t) < ay.
4. When the relative velocity reaches 0, the block stops. The stop time is interpolated inside the time step.
5. The block does not slide upslope. The displacement only grows.
6. Steps 1 to 5 repeat until the end of the record. The final value is the permanent displacement.
""")

    st.subheader("Empirical benchmarks")
    st.markdown("These regression equations give a quick estimate of D_N without a time history. "
                "They are shown next to the tool result as an independent check. "
                "D_N in cm, ac = ky and amax = PGA in g, Ia in m/s. All are set to 0 when ky >= PGA.")
    st.latex(r"I_a = \frac{\pi}{2g}\int a(t)^2\,dt \quad [m/s] \qquad (7b)")
    st.latex(r"\log D_N = 0.90 + \log\left[\left(1-\frac{a_c}{a_{max}}\right)^{2.53}"
             r"\left(\frac{a_c}{a_{max}}\right)^{-1.09}\right] \qquad (8)")
    st.latex(r"\log D_N = 0.215 + \log\left[\left(1-\frac{a_c}{a_{max}}\right)^{2.341}"
             r"\left(\frac{a_c}{a_{max}}\right)^{-1.438}\right] \pm 0.510 \qquad (9)")
    st.latex(r"\log D_N = 2.401\log I_a - 3.481\log a_c - 3.230 \pm 0.656 \qquad (10)")
    st.markdown("Eq. (8): Ambraseys and Menu (1988). Eq. (9) and (10): Jibson (2007), his Eqs. (6) and (9). "
                "The value after ± is one standard deviation of log D_N.")

    st.subheader("Verification")
    st.markdown("For one rectangular pulse of amplitude A (in g) and duration t0, Newmark (1965) "
                "gives an exact answer. The Verification tab compares the tool with it.")
    st.latex(r"D = \frac{V^2}{2gN}\left(1 - \frac{N}{A}\right), \qquad V = A\,g\,t_0, \quad N = k_y \qquad (7a)")

    st.subheader("How to read the results")
    st.markdown("""
- **ky/PGA >= 1**: the block never slides, so D_N = 0.
- **ky/PGA close to 1**: only the highest peaks pass ky, so D_N is small (millimetres).
- **ky/PGA small**: many peaks pass ky, so D_N can reach tens of centimetres or more.
- **D+ and D- differ**: this is normal. Records are not symmetric. Use D_N,max for a conservative value.
- **Tool and empirical results differ**: also normal. Empirical models give a median trend for
  many records. One record can sit well above or below that trend.
- D_N is best used as an **index of slope performance**, not as an exact prediction of field movement.
""")

    st.subheader("References")
    st.markdown("""
- Ambraseys, N.N. and Menu, J.M. (1988). Earthquake-induced ground displacements.
  *Earthquake Engineering and Structural Dynamics*, 16, 985-1006.
- Arias, A. (1970). A measure of earthquake intensity. In R.J. Hansen (ed.),
  *Seismic Design for Nuclear Power Plants*, MIT Press, 438-483.
- Jibson, R.W. (2007). Regression models for estimating coseismic landslide displacement.
  *Engineering Geology*, 91, 209-218.
- Newmark, N.M. (1965). Effects of earthquakes on dams and embankments.
  *Géotechnique*, 15(2), 139-160.
- Skempton, A.W. and DeLory, F.A. (1957). Stability of natural slopes in London Clay.
  *Proc. 4th Int. Conf. Soil Mechanics and Foundation Engineering*, London, 2, 378-381.
""")

# Tab 7: glossary
GLOSSARY = [
    # (term, symbol, unit, meaning)
    ("Factor of safety", "FS", "-",
     "Shear strength divided by shear stress on the slip plane. FS <= 1 means the slope fails under its own weight."),
    ("Effective cohesion", "c'", "kPa", "Part of the soil shear strength that does not depend on normal stress."),
    ("Effective friction angle", "phi'", "deg", "Part of the soil shear strength that grows with effective normal stress."),
    ("Unit weight of soil", "gamma", "kN/m3", "Weight of one cubic metre of soil."),
    ("Unit weight of water", "gamma_w", "kN/m3", "Weight of one cubic metre of water. Default 9.81."),
    ("Slope angle", "beta", "deg", "Angle of the ground surface (and of the slip plane) from the horizontal."),
    ("Slip plane depth", "z", "m", "Vertical depth from the ground surface to the slip plane."),
    ("Water table depth", "dw", "m", "Vertical depth from the ground surface to the water table. Empty = dry slope."),
    ("Pore water pressure", "u", "kPa", "Water pressure on the slip plane. It reduces the effective normal stress."),
    ("Normal stress", "sigma", "kPa", "Stress acting perpendicular to the slip plane from the soil weight."),
    ("Effective normal stress", "sigma'", "kPa", "sigma - u. The part of the normal stress carried by the soil grains."),
    ("Resisting shear stress", "tau_r", "kPa", "Shear strength on the slip plane. Numerator of Eq. (1)."),
    ("Driving shear stress", "tau_d", "kPa", "Shear stress from the soil weight along the slip plane. Denominator of Eq. (1)."),
    ("Infinite slope", "-", "-",
     "A long slope where the slip plane is parallel to the surface and the ends of the slide are ignored."),
    ("Seepage parallel to the slope", "-", "-",
     "Groundwater flows parallel to the ground surface. Used here to compute u."),
    ("Yield coefficient (critical acceleration)", "ky, ac", "g",
     "Ground acceleration at which FS becomes 1 and the block starts to slide. Eq. (2)."),
    ("Yield acceleration", "ay", "m/s2", "ky multiplied by g. Eq. (3)."),
    ("Rigid block", "-", "-",
     "The sliding mass is treated as one solid body. It does not deform and it moves with the ground until it slides."),
    ("Newmark sliding block analysis", "-", "-",
     "Method of Newmark (1965): integrate the part of the ground acceleration above ay twice to get displacement."),
    ("Ground acceleration record", "a(t)", "g", "Measured acceleration of the ground during an earthquake, one horizontal component."),
    ("Peak ground acceleration", "PGA, amax", "g", "Largest absolute value of a(t) in the record."),
    ("Arias intensity", "Ia", "m/s",
     "Measure of shaking energy, from the integral of a(t) squared over time. Eq. (7b). Accounts for all peaks and duration."),
    ("Critical acceleration ratio", "ky/PGA", "-", "ky divided by PGA. If >= 1 the block cannot slide."),
    ("Polarity", "s", "+1 or -1",
     "+ uses the record as given, - multiplies it by -1. Both are run because the downslope direction is not known."),
    ("Governing polarity", "-", "-", "The polarity that gives the larger displacement."),
    ("Relative acceleration", "u''_rel", "m/s2", "s·a(t) - ay while the block slides. Eq. (4)."),
    ("Relative velocity", "v_rel", "cm/s", "Speed of the block relative to the ground."),
    ("Peak sliding velocity", "v_max", "cm/s", "Largest relative velocity during the record."),
    ("Relative displacement", "d_rel", "cm", "Movement of the block relative to the ground, accumulated over time."),
    ("Sliding episode", "-", "-", "One period from the start of sliding until the block stops again."),
    ("Permanent (Newmark) displacement", "D_N", "cm", "Total relative displacement at the end of the record. Eq. (6)."),
    ("D_N+, D_N-", "-", "cm", "Permanent displacement for polarity + and polarity -."),
    ("D_N,max", "-", "cm", "Larger of D_N+ and D_N-. The conservative value."),
    ("D_N,mean", "-", "cm", "Average of D_N+ and D_N-."),
    ("Trapezoidal rule", "-", "-",
     "Numerical integration that averages the values at the start and end of each time step. Eq. (5)."),
    ("Time step", "dt", "s", "Time between two samples of the record. Read from the .AT2 header."),
    ("AT2 file", "-", "-",
     "Text file format of the PEER NGA-West2 database. 4 header lines, then acceleration values in g."),
    ("PEER NGA-West2", "-", "-", "Public database of recorded earthquake ground motions from shallow crustal earthquakes."),
    ("RSN", "-", "-", "Record Sequence Number. The ID of a record in the NGA-West2 database."),
    ("Scale factor", "-", "-",
     "Number that multiplies a record. Here: target PGA divided by record PGA. Optional."),
    ("Empirical (regression) model", "-", "-",
     "Equation fitted to many computed Newmark displacements. Gives a median estimate of D_N from ky, PGA or Ia."),
    ("Standard deviation of log D_N", "sigma_log", "-",
     "Scatter of the empirical model. ±0.510 in log10 means a factor of about 3 either way."),
    ("Closed-form solution", "-", "-", "Exact answer from a formula. Used to check the numerical integration."),
    ("Rectangular pulse", "A, t0", "g, s", "Constant acceleration A for a duration t0, then zero. Has an exact Newmark answer, Eq. (7a)."),
    ("Decoupled / coupled analysis", "-", "-",
     "Methods that also include the flexibility of the sliding mass. Not part of this tool (rigid block only)."),
]

with tabs[6]:
    st.subheader("Glossary")
    q = st.text_input("Search a term or symbol", "", placeholder="for example: ky, Arias, polarity", key="gloss_search")
    gdf = pd.DataFrame(GLOSSARY, columns=["Term", "Symbol", "Unit", "Meaning"])
    if q.strip():
        mask = gdf.apply(lambda r: q.strip().lower() in " ".join(r.astype(str)).lower(), axis=1)
        gdf = gdf[mask]
    if gdf.empty:
        st.info("No term found.")
    else:
        md = ["| Term | Symbol | Unit | Meaning |", "|---|---|---|---|"]
        for _, r in gdf.iterrows():
            cells = [str(v).replace("|", "/") for v in r]
            md.append("| **" + cells[0] + "** | " + " | ".join(cells[1:]) + " |")
        st.markdown("\n".join(md))
    st.caption(f"{len(GLOSSARY)} terms. Equation numbers refer to the Method tab.")

# Tab 8: help
with tabs[7]:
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
