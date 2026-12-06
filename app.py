"""
app.py
Web interface for newmark_tool.py (rigid-block Newmark sliding analysis).

The page only calls the functions in newmark_tool.py. It does not change any
equation or the Newmark engine. Extra operations done here are limited to
input handling, optional amplitude scaling of a record to a target PGA,
display formatting, and translation of error messages into plain language.

Run:
    pip install -r requirements.txt
    streamlit run app.py
"""

import base64
import html
import math
import os
import re
import tempfile
from urllib.parse import quote

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import newmark_tool as nt

KY_CURVE = (0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30)  # same as run_analysis()
DIRECT_KY_LABEL = "Direct ky"

# ---------------------------------------------------------------------------
# Display names for table columns (web tables and downloaded CSV files)
# ---------------------------------------------------------------------------
FS_COLUMNS = {
    "slope": "Slope", "c_kPa": "c′ (kPa)", "phi_deg": "φ′ (deg)", "gamma_kNm3": "γ (kN/m³)",
    "z_m": "z (m)", "beta_deg": "β (deg)", "dw_m": "dw (m)", "sigma_kPa": "σ (kPa)",
    "u_kPa": "u (kPa)", "sigma_eff_kPa": "σ′ (kPa)", "tau_resist_kPa": "τ resisting (kPa)",
    "tau_drive_kPa": "τ driving (kPa)", "FS": "FS", "status": "Status",
}
KY_COLUMNS = {
    "slope": "Slope", "FS_static": "FS", "FS_minus_1": "FS − 1", "sin_beta": "sin β",
    "ky_g": "ky (g)", "ay_ms2": "ay (m/s²)",
}
RESULT_COLUMNS = {  # most important columns first
    "record": "Record", "PGA_g": "PGA (g)", "ky_over_PGA": "ky/PGA", "D_max_cm": "D max (cm)",
    "D_pos_cm": "D+ (cm)", "D_neg_cm": "D− (cm)", "D_mean_cm": "D mean (cm)",
    "v_max_cms": "Peak sliding velocity (cm/s)", "governing_polarity": "Governing polarity",
    "result": "Result", "slope": "Slope", "ky_g": "ky (g)", "scale_factor": "Scale factor",
    "Ia_ms": "Ia (m/s)", "n_episodes_pos": "Sliding episodes (+)", "n_episodes_neg": "Sliding episodes (−)",
}
CURVE_COLUMNS = {"record": "Record", "ky_g": "ky (g)", "D_max_cm": "D max (cm)"}


# ---------------------------------------------------------------------------
# Error messages in plain language
# ---------------------------------------------------------------------------
def _num(text):
    """Format a number taken from an error message, e.g. '-5.0' -> '-5'."""
    try:
        return f"{float(text):g}"
    except ValueError:
        return text.strip()


ERROR_RULES = [
    (r"friction angle phi must be in \[0, 90\) degrees, got (\S+)",
     lambda m: f"Friction angle φ′ must be at least 0° and less than 90°. You entered {_num(m[1])}."),
    (r"slope angle beta must be in \(0, 90\) degrees, got (\S+)",
     lambda m: f"Slope angle β must be between 0° and 90°. You entered {_num(m[1])}."),
    (r"cohesion c must be >= 0 kPa, got (\S+)",
     lambda m: f"Cohesion c′ cannot be negative. You entered {_num(m[1])} kPa."),
    (r"gamma and z must be > 0",
     lambda m: "Unit weight γ and depth z must be greater than 0."),
    (r"gamma \((\S+)\) must be larger than gamma_w \((\S+)\)",
     lambda m: (f"Unit weight γ ({_num(m[1])} kN/m³) must be larger than the unit weight "
                f"of water γw ({_num(m[2])} kN/m³).")),
    (r"water table depth dw must be >= 0",
     lambda m: "Water table depth dw cannot be negative."),
    (r"must be a number",
     lambda m: "All slope inputs must be numbers."),
    (r"file is too short to be an AT2 file",
     lambda m: "This file is too short to be a PEER .AT2 record."),
    (r"does not say 'UNITS OF G'",
     lambda m: "This file is not a PEER .AT2 record in units of g."),
    (r"cannot find NPTS and DT",
     lambda m: "The file header does not contain NPTS and DT."),
    (r"header says NPTS=\d+ but only \d+ values found",
     lambda m: "The file has fewer acceleration values than stated in its header."),
    (r"PGA = (\S+) g is too large",
     lambda m: (f"The peak acceleration is {_num(m[1])} g, which is too large. "
                "The record may be in cm/s² or m/s² instead of g.")),
    (r"contains NaN or infinite values",
     lambda m: "The record contains missing or invalid values."),
    (r"time step dt must be a positive number",
     lambda m: "The time step in the file header must be a positive number."),
    (r"could not convert string to float",
     lambda m: "The file contains text where numbers are expected."),
]


def friendly_error(err):
    """Translate an error message from newmark_tool.py into plain language."""
    text = str(err)
    for pattern, make in ERROR_RULES:
        m = re.search(pattern, text)
        if m:
            return make(m)
    return text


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
    finally:
        os.remove(path)
        os.rmdir(folder)


def parse_ky_list(text):
    """Turn '0.05, 0.10 0.2' into [0.05, 0.10, 0.2]. Raises ValueError."""
    parts = text.replace(";", ",").replace(",", " ").split()
    if not parts:
        raise ValueError("Enter at least one ky value.")
    out = []
    for p in parts:
        try:
            k = float(p)
        except ValueError:
            raise ValueError(f"'{p}' is not a number.") from None
        if not (math.isfinite(k) and k > 0):
            raise ValueError(f"ky must be greater than 0. You entered {p}.")
        out.append(k)
    return sorted(set(out))


def show_table(df, digits=4, formats=None, column_config=None):
    styler = df.style.format(precision=digits, na_rep="n/a")
    if formats:
        styler = styler.format(formats, na_rep="n/a")
    config = dict(column_config or {})
    for col in df.columns:
        cfg = dict(config.get(col) or {})
        cfg["alignment"] = "center"
        config[col] = cfg
    st.dataframe(styler, hide_index=True, width="stretch", column_config=config)


def fs_summary_html(row):
    """Small factor-of-safety table (σ, u, σ′, FS, Status) drawn as HTML so it can show a status badge."""
    def num(v):
        return "n/a" if v is None or not math.isfinite(float(v)) else f"{float(v):.4f}"
    status = str(row.get("status", ""))
    badge = "nm-ok" if status.lower() == "stable" else "nm-bad"
    cells = [num(row["sigma_kPa"]), num(row["u_kPa"]), num(row["sigma_eff_kPa"]), num(row["FS"])]
    tds = "".join(f"<td>{c}</td>" for c in cells)
    return f"""
<style>
.nm-fs {{ border-collapse: separate; border-spacing: 0; border: 1px solid #CFE6D7; border-radius: 10px;
          overflow: hidden; min-width: 32rem; background: #FFFFFF; font-size: 0.95rem; }}
.nm-fs th {{ background: #EAF5EE; color: #3E8E62; font-weight: 500; text-align: center;
             padding: 0.55rem 1.1rem; border-bottom: 1px solid #CFE6D7; border-right: 1px solid #DCEDE2; }}
.nm-fs td {{ color: #3A3A3A; text-align: center; padding: 0.55rem 1.1rem; border-right: 1px solid #EAF3ED; }}
.nm-fs th:last-child, .nm-fs td:last-child {{ border-right: none; }}
.nm-fs .nm-ok, .nm-fs .nm-bad {{ display: inline-block; padding: 0.1rem 0.75rem; border-radius: 999px; }}
.nm-fs .nm-ok {{ background: #E6F2EA; color: #2F7A52; }}
.nm-fs .nm-bad {{ background: #FBE7E7; color: #B03A3A; }}
.nm-fs-wrap {{ overflow-x: auto; margin-bottom: 0.4rem; }}
</style>
<div class="nm-fs-wrap"><table class="nm-fs">
<tr><th>σ (kPa)</th><th>u (kPa)</th><th>σ′ (kPa)</th><th>FS</th><th>Status</th></tr>
<tr>{tds}<td><span class="{badge}">{html.escape(status)}</span></td></tr>
</table></div>
"""


def vertical_table(row, digits=3):
    """One result shown as two columns: Parameter and value (all as text)."""
    def fmt(v):
        if isinstance(v, (int, np.integer)):
            return str(v)
        if isinstance(v, (float, np.floating)):
            return "n/a" if not math.isfinite(v) else f"{v:.{digits}f}"
        return str(v)
    name = str(row.get("Record", "Value"))
    items = [(k, fmt(v)) for k, v in row.items() if k != "Record"]
    return pd.DataFrame(items, columns=["Parameter", name])


def csv_button(df, label, filename, key):
    # utf-8-sig so that Excel shows symbols such as φ′, γ and σ correctly
    st.download_button(label, df.to_csv(index=False).encode("utf-8-sig"),
                       file_name=filename, mime="text/csv", key=key)


def safe_name(text):
    return nt._safe(text)


# ---------------------------------------------------------------------------
# Page header
# ---------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
FAVICON = os.path.join(HERE, "hermark_favicon_64.png")
st.set_page_config(page_title="HerMark: Newmark Sliding-Block Tool",
                   page_icon=FAVICON if os.path.exists(FAVICON) else None, layout="wide")


def logo_data_uri():
    path = os.path.join(HERE, "hermark_logo.svg")
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        return "data:image/svg+xml;base64," + base64.b64encode(f.read()).decode("ascii")


STRIPES = "".join(
    f'<polygon points="{x},{y0} {x + 9},{y0} {x + 9 - 7},{y0 + h} {x - 7},{y0 + h}"/>'
    for x, y0, h in [
        (60, 0, 70), (82, 0, 70), (104, 0, 70), (126, 0, 70), (148, 0, 70),
        (104, 62, 70), (126, 62, 70), (148, 62, 70), (170, 62, 70),
        (148, 124, 60), (170, 124, 60), (192, 124, 60),
    ]
)

STRIPES_SVG = quote(
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 210 184">'
    f'<g fill="#008540">{STRIPES}</g></svg>'   # KFUPM Green
)
LOGO = logo_data_uri()
LOGO_HTML = (f'<img class="nm-logo" src="{LOGO}" alt="HerMark: Newmark Sliding-Block Tool">'
             if LOGO else '<div class="nm-title" role="heading" aria-level="1">HerMark</div>')


def font_data_uri():
    """Architects Daughter (SIL Open Font License), stored next to app.py so no font server is needed."""
    path = os.path.join(HERE, "architects_daughter.woff2")
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        return "data:font/woff2;base64," + base64.b64encode(f.read()).decode("ascii")


FONT_URL = font_data_uri()

st.html(f"""
<style>
@font-face {{ font-family: 'Architects Daughter'; font-style: normal; font-weight: 400;
             font-display: swap; src: url("{FONT_URL}") format("woff2"); }}
.nm-band {{ position: relative; overflow: hidden; background: #E8D5B0; border-radius: 0.6rem;
           border-top: 0.6rem solid #008540; display: flex; align-items: center; gap: 1.6rem;
           padding: 1.4rem 12rem 1.3rem 1.4rem; margin-bottom: 0.6rem; }}
.nm-band .nm-stripes {{ position: absolute; right: 0; top: 0; height: 100%; width: 10rem;
                       background: url("data:image/svg+xml,{STRIPES_SVG}") no-repeat right top / contain; }}
.nm-band .nm-logo {{ position: relative; flex: 0 0 12rem; width: 12rem; height: auto; }}
.nm-band .nm-title {{ position: relative; color: #2E7D4F; font-size: 2.3rem; }}
.nm-band .nm-text {{ position: relative; }}
.nm-band p {{ font-family: 'Architects Daughter', 'IBM Plex Sans', sans-serif; color: #4A3520;
             font-size: 1.05rem; line-height: 1.6; margin: 0 0 0.6rem 0; max-width: 60rem; }}
.nm-band p:last-child {{ margin-bottom: 0; }}
@media (max-width: 760px) {{
  .nm-band {{ flex-direction: column; align-items: flex-start; padding: 1.1rem 1.1rem 1.1rem 1.1rem; }}
  .nm-band .nm-stripes {{ width: 5rem; opacity: 0.35; }}
  .nm-band .nm-logo {{ flex-basis: auto; width: 10rem; }}
}}
</style>
<div class="nm-band">
  <div class="nm-stripes" aria-hidden="true"></div>
  {LOGO_HTML}
  <div class="nm-text">
  <p>The Newmark (1965) sliding-block method treats the potential sliding mass as a rigid block on an
  inclined plane. The block starts to slide when the ground acceleration exceeds the yield acceleration
  ky of the slope, and continues until its velocity relative to the ground returns to zero. The
  accumulated sliding gives the permanent displacement.</p>
  <p>This tool computes the static factor of safety and ky of an infinite slope from user-defined soil
  and slope parameters, or accepts ky as a direct input. It then performs the rigid-block integration
  for each uploaded earthquake record. Results include permanent displacement, peak sliding velocity,
  and time histories.</p>
  </div>
</div>
""")

# ---------------------------------------------------------------------------
# Sidebar: inputs
# ---------------------------------------------------------------------------
sb = st.sidebar
sb.header("1. Slope resistance")
mode = sb.radio(
    "How is ky obtained?",
    ["From soil parameters", "Enter ky directly"],
    help=("Calculate ky from soil and slope data (infinite slope), or enter ky directly, "
          "for example from a limit-equilibrium analysis."))

slope = None
ky_direct_text = None
if mode == "From soil parameters":
    name = sb.text_input("Slope name", "slope_1",
                         help="A label for this slope case. Used in tables, plots and downloaded files.")
    c = sb.number_input("Effective cohesion c′ (kPa)", value=10.0, step=1.0,
                        help="Effective (drained) cohesion of the soil on the slip plane. Use 0 for clean sand.")
    phi = sb.number_input("Effective friction angle φ′ (deg)", value=30.0, step=1.0,
                          help="Effective (drained) friction angle of the soil on the slip plane.")
    gamma = sb.number_input("Unit weight γ (kN/m³)", value=19.0, step=0.5,
                            help=("Total unit weight of the soil above the slip plane. "
                                  "Must be larger than the unit weight of water."))
    z = sb.number_input("Vertical depth of slip plane z (m)", value=3.0, step=0.5,
                        help="Vertical depth from the ground surface to the slip plane.")
    beta = sb.number_input("Slope angle β (deg)", value=25.0, step=1.0,
                           help="Angle of the ground surface from the horizontal. The slip plane is parallel to it.")
    dry = sb.checkbox("Dry slope (no water table)", value=False,
                      help="Tick if there is no water table above the slip plane.")
    dw = None if dry else sb.number_input(
        "Water table depth dw (m)", value=1.5, step=0.5,
        help=("Vertical depth from the ground surface to the water table. "
              "Seepage is assumed parallel to the slope."))
    gamma_w = sb.number_input("Unit weight of water γw (kN/m³)", value=nt.GAMMA_W, step=0.01,
                              help="Usually 9.81 kN/m³.")
    slope = {"name": name or "slope_1", "c": c, "phi": phi, "gamma": gamma,
             "z": z, "beta": beta, "dw": dw, "gamma_w": gamma_w}
else:
    ky_direct_text = sb.text_input(
        "ky values (g)", "0.05, 0.10, 0.20",
        help=("Yield acceleration in g. A ky calculated by this tool from FS acts along the slope. "
              "A yield coefficient from a pseudostatic limit-equilibrium analysis is usually horizontal. "
              "The tool uses the value you enter as it is. Separate several values with commas."))

sb.header("2. Ground motion")
uploads = sb.file_uploader("PEER .AT2 files (units of g)", type=["at2", "AT2"],
                           accept_multiple_files=True,
                           help="PEER .AT2 files with acceleration in g. More than one file can be uploaded.")
do_scale = sb.checkbox("Scale each record to a target PGA", value=False,
                       help="Multiplies each record so that its peak acceleration equals the target value.")
target_pga = sb.number_input("Target PGA (g)", value=0.30, step=0.05,
                             help="Peak ground acceleration after scaling, in g.") if do_scale else None

# ---------------------------------------------------------------------------
# Slope stability (factor of safety and yield acceleration)
# ---------------------------------------------------------------------------
input_errors = []
fs_row = ky_row = None
ky_list = []

if slope is not None:
    try:
        fs_row, ky_row = nt.stability_check(slope)
        if math.isfinite(ky_row["ky_g"]):
            ky_list = [ky_row["ky_g"]]
    except ValueError as e:
        input_errors.append(friendly_error(e))
else:
    try:
        ky_list = parse_ky_list(ky_direct_text)
    except ValueError as e:
        input_errors.append(str(e))

if do_scale and not (math.isfinite(target_pga) and 0 < target_pga <= 5.0):
    input_errors.append(f"Target PGA must be greater than 0 and at most 5 g. You entered {target_pga:g} g.")

# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------
records = []
for up in uploads or []:
    try:
        rec = read_uploaded_at2(up)
        pga0 = float(np.abs(rec["acc_g"]).max())
        rec["scale_factor"] = 1.0
        if do_scale and not input_errors:
            if pga0 == 0:
                raise ValueError("The record has zero acceleration and cannot be scaled.")
            rec["scale_factor"] = target_pga / pga0
            rec["acc_g"] = rec["acc_g"] * rec["scale_factor"]
            nt.check_record(rec["acc_g"], rec["dt"], rec["name"])
        records.append(rec)
    except Exception as e:  # any bad file is reported and skipped
        input_errors.append(f"File '{up.name}' was not used. {friendly_error(e)}")

names = [r["name"] for r in records]
if len(set(names)) != len(names):
    input_errors.append("Two uploaded files have the same name. Each record needs a unique file name.")

for msg in input_errors:
    st.error(msg)

# ---------------------------------------------------------------------------
# Newmark displacement for each record and ky
# ---------------------------------------------------------------------------
results = []
for rec in records:
    gm = nt.record_parameters(rec)
    for ky in ky_list:
        res = nt.newmark_both_polarities(rec["acc_g"], rec["dt"], ky)
        results.append({
            "slope": slope["name"] if slope else DIRECT_KY_LABEL,
            "record": rec["name"], "scale_factor": rec["scale_factor"],
            "PGA_g": gm["PGA_g"], "Ia_ms": gm["Ia_ms"], "ky_g": ky,
            "ky_over_PGA": ky / gm["PGA_g"],
            "D_pos_cm": res["D_pos_cm"], "D_neg_cm": res["D_neg_cm"],
            "D_max_cm": res["D_max_cm"], "D_mean_cm": res["D_mean_cm"],
            "governing_polarity": "positive (+)" if res["governing_polarity"] == "+" else "negative (−)",
            "v_max_cms": res["v_max_cms"],
            "n_episodes_pos": res["n_episodes_pos"], "n_episodes_neg": res["n_episodes_neg"],
            "result": "no sliding (ky ≥ PGA)" if res["D_max_cm"] == 0 else "slides",
        })

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tabs = st.tabs(["Slope stability", "Newmark displacement", "Time history",
                "Displacement vs ky", "Verification", "Help and limits"])

# Slope stability
with tabs[0]:
    if slope is None:
        st.info("ky is entered directly, so the slope stability calculation is not used. "
                f"ky values: {', '.join(f'{k:g}' for k in ky_list) or 'none'} g")
    elif fs_row is not None:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Static FS", f"{fs_row['FS']:.3f}")
        m2.metric("ky (g)", "-" if not math.isfinite(ky_row["ky_g"]) else f"{ky_row['ky_g']:.4f}")
        m3.metric("ay (m/s²)", "-" if not math.isfinite(ky_row["ay_ms2"]) else f"{ky_row['ay_ms2']:.3f}")
        m4.metric("Pore pressure u (kPa)", f"{fs_row['u_kPa']:.2f}")
        if fs_row["FS"] <= 1.0:
            st.error("FS ≤ 1: the slope fails without an earthquake. "
                     "Newmark analysis is not applicable. Change the slope inputs.")
        fs_df = pd.DataFrame([fs_row]).rename(columns=FS_COLUMNS)[list(FS_COLUMNS.values())]
        ky_df = pd.DataFrame([ky_row]).rename(columns=KY_COLUMNS)[list(KY_COLUMNS.values())]
        st.subheader("Factor of safety")
        st.html(fs_summary_html(fs_row))
        st.subheader("Yield acceleration")
        show_table(ky_df)
        c1, c2 = st.columns(2)
        with c1:
            csv_button(fs_df, "Download factor of safety (CSV)", "factor_of_safety.csv", "dl_fs")
        with c2:
            csv_button(ky_df, "Download yield acceleration (CSV)", "yield_acceleration.csv", "dl_ky")

# Newmark displacement
with tabs[1]:
    if not records:
        st.info("Upload one or more .AT2 files in the sidebar to see the results.")
    elif not ky_list:
        st.warning("No valid ky. The displacement was not calculated.")
    else:
        if len(results) == 1:
            r = results[0]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("D+ (cm)", f"{r['D_pos_cm']:.2f}")
            k2.metric("D− (cm)", f"{r['D_neg_cm']:.2f}")
            k3.metric("D max (cm)", f"{r['D_max_cm']:.2f}")
            k4.metric("Peak sliding velocity (cm/s)", f"{r['v_max_cms']:.2f}")
        res_df = pd.DataFrame(results).rename(columns=RESULT_COLUMNS)[list(RESULT_COLUMNS.values())]
        st.subheader("Newmark displacement")
        if len(res_df) == 1:
            # One result: easier to read as a vertical list
            vt = vertical_table(res_df.iloc[0].to_dict())
            st.dataframe(vt, hide_index=True, width="stretch", height=(len(vt) + 1) * 35 + 3,
                         column_config={col: st.column_config.Column(alignment="center") for col in vt.columns})
        else:
            # Several results: one row per record, Record column stays visible when scrolling
            show_table(res_df, 3, column_config={"Record": st.column_config.Column(pinned=True)})
        csv_button(res_df, "Download Newmark displacement (CSV)", "newmark_displacement.csv", "dl_res")

# Time history
with tabs[2]:
    if not records or not ky_list:
        st.info("Upload at least one .AT2 file and give a valid ky to see the time history.")
    else:
        c1, c2, c3 = st.columns(3)
        rec_name = c1.selectbox("Record", names)
        ky_sel = c2.selectbox("ky (g)", ky_list, format_func=lambda k: f"{k:.4f}")
        rec = records[names.index(rec_name)]
        both = nt.newmark_both_polarities(rec["acc_g"], rec["dt"], ky_sel)
        pol = c3.radio("Polarity", ["governing", "+", "−"], horizontal=True)
        s = both["governing_polarity"] if pol == "governing" else ("+" if pol == "+" else "-")
        sign = 1.0 if s == "+" else -1.0
        res = nt.newmark_rigid(sign * rec["acc_g"], rec["dt"], ky_sel)
        s_label = "+" if s == "+" else "−"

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
        axs[0].set_title(f"{rec['name']}, polarity {s_label}, D = {res['D_cm']:.2f} cm, "
                         f"peak sliding velocity = {res['v_max_cms']:.1f} cm/s")
        for ax in axs:
            ax.grid(True, ls=":", lw=0.6)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption(f"Sliding episodes: {res['n_episodes']}. Total sliding time: {res['t_slide_s']:.3f} s.")
        hist = pd.DataFrame({"Time (s)": t, "s·a (g)": res["acc_g"],
                             "Relative velocity (cm/s)": res["v_rel_cms"],
                             "Relative displacement (cm)": res["d_rel_cm"]})
        csv_button(hist, "Download time history (CSV)",
                   f"time_history_{safe_name(rec['name'])}_ky{ky_sel:.3f}_{'pos' if s == '+' else 'neg'}.csv",
                   "dl_hist")

# Displacement vs ky
with tabs[3]:
    if not records:
        st.info("Upload one or more .AT2 files in the sidebar to draw the curve.")
    else:
        kys = sorted(set(KY_CURVE) | set(ky_list))
        rows = []
        for rec in records:
            for ky in kys:
                rows.append({"record": rec["name"], "ky_g": ky,
                             "D_max_cm": nt.newmark_both_polarities(rec["acc_g"], rec["dt"], ky)["D_max_cm"]})
        marks = [(slope["name"], ky) for ky in ky_list] if slope is not None else []
        # Same figure function as the command-line tool
        png_dir = tempfile.mkdtemp()
        png = os.path.join(png_dir, "D_vs_ky.png")
        try:
            nt._plot_ky_curve(records, rows, kys, png, marks=marks)
            st.image(png)
        finally:
            if os.path.exists(png):
                os.remove(png)
            os.rmdir(png_dir)
        curve_df = pd.DataFrame(rows).rename(columns=CURVE_COLUMNS)
        csv_button(curve_df, "Download curve data (CSV)", "displacement_vs_ky.csv", "dl_curve")

# Verification
with tabs[4]:
    st.subheader("Closed-form check: rectangular pulse, Newmark (1965)")
    st.markdown("Base acceleration a = A for 0 ≤ t ≤ t0, then 0. "
                "Closed form: D = V² / (2 g N) · (1 − N/A), with V = A g t0 and N = ky.")
    c1, c2, c3 = st.columns(3)
    A = c1.number_input("Pulse amplitude A (g)", value=0.5, step=0.05)
    t0 = c2.number_input("Pulse duration t0 (s)", value=0.2, step=0.05)
    dtp = c3.selectbox("Time step dt (s)", [0.02, 0.01, 0.005, 0.002, 0.001, 0.0005], index=4)
    ky_txt = st.text_input("ky values (g)", "0.05, 0.10, 0.20, 0.30, 0.40", key="ver_ky")
    try:
        if not (A > 0 and t0 > 0):
            raise ValueError("Pulse amplitude A and duration t0 must be greater than 0.")
        kyv = parse_ky_list(ky_txt)
        tp = np.arange(0.0, t0 + 3.0 + dtp / 2, dtp)
        pulse = np.where(tp <= t0 + 1e-9, A, 0.0)
        vrows = []
        for ky in kyv:
            V = A * nt.G * t0
            exact = 0.0 if ky >= A else V ** 2 / (2 * nt.G * ky) * (1 - ky / A) * 100.0
            tool = nt.newmark_rigid(pulse, dtp, ky, keep_history=False)["D_cm"]
            err = (tool - exact) / exact * 100.0 if exact > 0 else float("nan")
            vrows.append({"ky (g)": ky, "Closed form (cm)": exact, "Tool (cm)": tool, "Error (%)": err})
        dfv = pd.DataFrame(vrows)
        show_table(dfv, formats={"ky (g)": "{:.3f}", "Closed form (cm)": "{:.4f}",
                                 "Tool (cm)": "{:.4f}", "Error (%)": "{:+.2e}"})
        csv_button(dfv, "Download verification table (CSV)", "verification_pulse.csv", "dl_ver")
    except ValueError as e:
        st.error(str(e))

# ---------------------------------------------------------------------------
# Help and limits
# ---------------------------------------------------------------------------
GLOSSARY = [
    # (term, symbol, unit, meaning)
    ("Factor of safety", "FS", "-",
     "Shear strength divided by shear stress on the slip plane. FS ≤ 1 means the slope fails under its own weight."),
    ("Effective cohesion", "c′", "kPa", "Part of the soil shear strength that does not depend on normal stress."),
    ("Effective friction angle", "φ′", "deg", "Part of the soil shear strength that grows with effective normal stress."),
    ("Unit weight of soil", "γ", "kN/m³", "Weight of one cubic metre of soil."),
    ("Unit weight of water", "γw", "kN/m³", "Weight of one cubic metre of water. Default 9.81."),
    ("Slope angle", "β", "deg", "Angle of the ground surface (and of the slip plane) from the horizontal."),
    ("Slip plane depth", "z", "m", "Vertical depth from the ground surface to the slip plane."),
    ("Water table depth", "dw", "m", "Vertical depth from the ground surface to the water table. Empty means a dry slope."),
    ("Pore water pressure", "u", "kPa", "Water pressure on the slip plane. It reduces the effective normal stress."),
    ("Normal stress", "σ", "kPa", "Stress acting perpendicular to the slip plane from the soil weight."),
    ("Effective normal stress", "σ′", "kPa", "σ − u. The part of the normal stress carried by the soil grains."),
    ("Resisting shear stress", "τ resisting", "kPa", "Shear strength on the slip plane."),
    ("Driving shear stress", "τ driving", "kPa", "Shear stress from the soil weight along the slip plane."),
    ("Infinite slope", "-", "-",
     "A long slope where the slip plane is parallel to the surface and the ends of the slide are ignored."),
    ("Seepage parallel to the slope", "-", "-",
     "Groundwater flows parallel to the ground surface. Used here to compute u."),
    ("Yield coefficient (critical acceleration)", "ky", "g",
     "Ground acceleration at which FS becomes 1 and the block starts to slide."),
    ("Yield acceleration", "ay", "m/s²", "ky multiplied by g."),
    ("Rigid block", "-", "-",
     "The sliding mass is treated as one solid body. It does not deform and it moves with the ground until it slides."),
    ("Newmark sliding-block analysis", "-", "-",
     "Method of Newmark (1965): the part of the ground acceleration above ay is integrated twice to get displacement."),
    ("Ground acceleration record", "a(t)", "g", "Measured acceleration of the ground during an earthquake, one horizontal component."),
    ("Peak ground acceleration", "PGA", "g", "Largest absolute value of a(t) in the record."),
    ("Arias intensity", "Ia", "m/s",
     "Measure of shaking energy, from the integral of a(t) squared over time. It accounts for all peaks and the duration."),
    ("Critical acceleration ratio", "ky/PGA", "-", "ky divided by PGA. If it is 1 or more, the block cannot slide."),
    ("Polarity", "s", "+1 or −1",
     "+ uses the record as given, − multiplies it by −1. Both are run because the downslope direction is not known."),
    ("Governing polarity", "-", "-", "The polarity that gives the larger displacement."),
    ("Relative acceleration", "ü rel", "m/s²", "s·a(t) − ay while the block slides."),
    ("Relative velocity", "v rel", "cm/s", "Speed of the block relative to the ground."),
    ("Peak sliding velocity", "v max", "cm/s", "Largest relative velocity during the record."),
    ("Relative displacement", "d rel", "cm", "Movement of the block relative to the ground, accumulated over time."),
    ("Sliding episode", "-", "-", "One period from the start of sliding until the block stops again."),
    ("Permanent (Newmark) displacement", "D", "cm", "Total relative displacement at the end of the record."),
    ("D+ and D−", "-", "cm", "Permanent displacement for polarity + and polarity −."),
    ("D max", "-", "cm", "Larger of D+ and D−. The conservative value."),
    ("D mean", "-", "cm", "Average of D+ and D−."),
    ("Trapezoidal rule", "-", "-",
     "Numerical integration that averages the values at the start and end of each time step."),
    ("Time step", "dt", "s", "Time between two samples of the record. Read from the .AT2 header."),
    ("AT2 file", "-", "-",
     "Text file format of the PEER ground-motion database. 4 header lines, then acceleration values in g."),
    ("PEER NGA-West2", "-", "-", "Public database of recorded earthquake ground motions from shallow crustal earthquakes."),
    ("RSN", "-", "-", "Record Sequence Number. The ID of a record in the PEER NGA-West2 database."),
    ("Scale factor", "-", "-",
     "Number that multiplies a record. Here: target PGA divided by record PGA. Optional."),
    ("Closed-form solution", "-", "-", "Exact answer from a formula. Used to check the numerical integration."),
    ("Rectangular pulse", "A, t0", "g, s",
     "Constant acceleration A for a duration t0, then zero. It has an exact Newmark answer."),
    ("Decoupled and coupled analysis", "-", "-",
     "Methods that also include the flexibility of the sliding mass. Not part of this tool (rigid block only)."),
]

with tabs[5]:
    st.markdown("""
#### What the tool does

1. **Factor of safety** of an infinite slope with seepage parallel to the slope (Skempton and DeLory 1957).
2. **Yield acceleration** ky = (FS − 1) sin β and ay = ky g (Newmark 1965).
3. **Rigid-block integration** of each record in both polarities. The trapezoidal rule is used at the
   record time step. Sliding stops when the relative velocity returns to 0, and the stop time is
   interpolated inside the time step.

#### Inputs and units

| Input | Unit | Note |
|---|---|---|
| c′ | kPa | ≥ 0 |
| φ′, β | degrees | 0 ≤ φ′ < 90, 0 < β < 90 |
| γ, γw | kN/m³ | γ must be larger than γw |
| z, dw | m | Vertical, from the ground surface. No dw means a dry slope |
| ky | g | Must be greater than 0 |
| .AT2 record | g | PEER format. Line 3 must say UNITS OF G |

ky calculated from FS follows ky = (FS − 1) sin β and assumes that the seismic force acts parallel to
the slope (Jibson 2011). For an infinite slope, the equivalent horizontal yield coefficient is
ky,h = ky / (cos β + sin β tan φ′), obtained from the pseudostatic infinite-slope equation of
Montoya-Araque et al. (2024) with FS = 1. When ky is entered directly, make sure it matches the
direction of the record.

#### Sign convention

Polarity + uses the record as given (positive = downslope). Polarity − multiplies the record by −1.
D max is the larger of the two.

#### Limits of validity

- Rigid block only. No flexible (decoupled or coupled) response.
- Downslope sliding only. No upslope sliding.
- One horizontal component at a time. No vertical acceleration.
- ky is constant during shaking (no strength loss, no pore pressure rise).
- Infinite-slope model with seepage parallel to the slope when ky is calculated from soil parameters.
- If FS ≤ 1, the slope fails without an earthquake and the Newmark analysis is not run.
""")

    st.markdown("#### Glossary")
    q = st.text_input("Search a term or symbol", "", placeholder="ky, Arias, polarity", key="gloss_search")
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

    st.markdown("""
#### References

- Arias, A. (1970). A measure of earthquake intensity. In R.J. Hansen (ed.), *Seismic Design for
  Nuclear Power Plants*, MIT Press, 438-483.
- Jibson, R.W. (2011). Methods for assessing the stability of slopes during earthquakes: A retrospective.
  *Engineering Geology*, 122, 43-50.
- Montoya-Araque, E.A., Montoya-Noguera, S., and Lopez-Caballero, F. (2024). An open-source application
  software for spatial prediction of permanent displacements in earthquake-induced landslides by the
  Newmark sliding block method: pyNewmarkDisp. *Environmental Modelling and Software*, 173, 105942.
- Newmark, N.M. (1965). Effects of earthquakes on dams and embankments. *Géotechnique*, 15(2), 139-160.
- Skempton, A.W. and DeLory, F.A. (1957). Stability of natural slopes in London Clay. *Proc. 4th Int.
  Conf. Soil Mechanics and Foundation Engineering*, London, 2, 378-381.
""")
