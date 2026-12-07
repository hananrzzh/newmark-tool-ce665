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


# Fixed decimal-point input. Text controls avoid browser-localized number
# rendering; the calculation module still receives ordinary finite floats.
_DECIMAL_INPUT_ERRORS = []


def _parse_decimal_input(text):
    """Parse one number with a decimal point, without guessing separators."""
    from decimal import Decimal, InvalidOperation

    raw = str(text).strip()
    if not raw:
        raise ValueError("Enter a number.")
    if len(raw) > 4096:
        raise ValueError("The number is too long.")
    if "," in raw:
        raise ValueError("Use a decimal point, for example 0.50. Commas and thousands separators are not supported here.")
    if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", raw):
        raise ValueError("Enter a valid number using a decimal point, for example 0.50.")
    try:
        decimal_value = Decimal(raw)
        numeric_value = float(decimal_value)
    except (InvalidOperation, ValueError, OverflowError):
        raise ValueError("Enter a finite number within the supported numeric range.") from None
    if not decimal_value.is_finite() or not math.isfinite(numeric_value):
        raise ValueError("Enter a finite number within the supported numeric range.")
    if decimal_value != 0 and numeric_value == 0:
        raise ValueError("This number is too small to represent. Enter a value within the supported numeric range.")
    return decimal_value


def _decimal_input_text(decimal_value, min_decimals=2):
    """Pad the display without rounding away any entered decimal digits."""
    if decimal_value == 0:
        decimal_value = abs(decimal_value)
    fixed = format(decimal_value, "f")
    whole, dot, fraction = fixed.partition(".")
    fraction = fraction.rstrip("0").ljust(min_decimals, "0")
    return whole + "." + fraction if fraction else whole


def _normalise_decimal_input(key, min_decimals):
    """Called before rerun; invalid text remains visible for correction."""
    try:
        value = _parse_decimal_input(st.session_state[key])
    except ValueError:
        return
    st.session_state[key] = _decimal_input_text(value, min_decimals)


def _step_decimal_input(key, step, direction, min_decimals):
    """Use decimal addition so the step buttons do not accumulate display noise."""
    from decimal import Decimal, localcontext

    try:
        current = _parse_decimal_input(st.session_state[key])
        delta = Decimal(str(step)) * direction
        precision = max(current.adjusted(), delta.adjusted()) - min(
            current.as_tuple().exponent, delta.as_tuple().exponent) + 3
        with localcontext() as context:
            context.prec = max(28, precision)
            updated = current + delta
        # Validate the new value before committing the display text.
        _parse_decimal_input(str(updated))
    except ValueError:
        return
    st.session_state[key] = _decimal_input_text(updated, min_decimals)


def decimal_input(container, label, value, step, key, help=None, min_decimals=2):
    """Validated decimal-point field with accessible decrement/increment buttons."""
    if key not in st.session_state:
        st.session_state[key] = _decimal_input_text(_parse_decimal_input(str(value)), min_decimals)

    hint = "Use a decimal point, for example 0.50. Thousands separators are not supported."
    if help:
        hint = help + " " + hint
    group = container.container()
    group.markdown(label, help=hint)
    field, minus, plus = group.columns([5, 1.2, 1.2], gap="small", vertical_alignment="bottom")
    text = field.text_input(label, key=key, label_visibility="collapsed",
                            on_change=_normalise_decimal_input, args=(key, min_decimals))
    try:
        parsed = _parse_decimal_input(text)
        number = float(parsed)
        error = None
    except ValueError as exc:
        number = float("nan")
        error = str(exc)

    step_text = str(step)
    minus.button("−", key=key + "_minus", width="stretch", disabled=error is not None,
                 help=f"Decrease {label} by {step_text}.",
                 on_click=_step_decimal_input, args=(key, step, -1, min_decimals))
    plus.button("+", key=key + "_plus", width="stretch", disabled=error is not None,
                help=f"Increase {label} by {step_text}.",
                on_click=_step_decimal_input, args=(key, step, 1, min_decimals))
    if error:
        group.error(f"{label}: {error}")
        _DECIMAL_INPUT_ERRORS.append(label)
    return number


# Browser animation of the existing engine results.
def _animation_html(history, record_name, ky, slope, polarity, fs_static=None):
    """Draw existing engine histories in the browser; never recalculate Newmark.

    The complete time series drives the readout, block position, and sliding
    state. Only the plotted background traces are reduced, using bucket extrema
    so short acceleration peaks are retained. Sliding bands use the full series.
    """
    import json

    t = np.asarray(history["time"], dtype=float)
    a = np.asarray(history["acc_g"], dtype=float)
    v = np.asarray(history["v_rel_cms"], dtype=float)
    d = np.asarray(history["d_rel_cm"], dtype=float)
    n = len(t)
    if n < 2 or any(len(x) != n for x in (a, v, d)):
        raise ValueError("Animation needs matching time-history arrays.")
    if not all(np.all(np.isfinite(x)) for x in (t, a, v, d)):
        raise ValueError("Animation data must be finite.")
    if not np.all(np.diff(t) > 0):
        raise ValueError("Animation time must increase.")

    # Each bucket contributes at most six extrema, keeping plots near 2000 points.
    if n <= 2000:
        plot_indices = np.arange(n)
    else:
        chosen = {0, n - 1}
        edges = np.linspace(0, n, 334, dtype=int)
        for lo, hi in zip(edges[:-1], edges[1:]):
            if hi <= lo:
                continue
            for arr in (a, v, d):
                chosen.add(lo + int(np.argmin(arr[lo:hi])))
                chosen.add(lo + int(np.argmax(arr[lo:hi])))
        plot_indices = np.array(sorted(chosen), dtype=int)

    # State follows the same sampled velocity used by the existing history plot.
    active = v > 0.0
    starts = np.flatnonzero(active & ~np.r_[False, active[:-1]])
    ends = np.flatnonzero(active & ~np.r_[active[1:], False])
    bands = [[float(t[lo]), float(t[min(hi + 1, n - 1)])]
             for lo, hi in zip(starts, ends)]
    generic = slope is None
    geometry = {"generic": generic,
                "beta": 30.0 if generic else float(slope["beta"]),
                "z": 1.0 if generic else float(slope["z"]),
                "dw": None if generic or slope.get("dw") is None else float(slope["dw"])}
    payload = {
        "record": str(record_name), "polarity": str(polarity), "ky": float(ky),
        "fs": float(fs_static) if fs_static is not None and math.isfinite(fs_static) else None,
        "time": t.tolist(), "a": a.tolist(), "v": v.tolist(), "d": d.tolist(),
        "plot": plot_indices.tolist(), "bands": bands, "geometry": geometry,
        "finalD": float(history["D_cm"]), "episodes": int(history["n_episodes"]),
    }
    # Script-safe serialization, including uploaded record names containing HTML.
    data = json.dumps(payload, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    data = data.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    return _ANIMATION_TEMPLATE.replace("__NEWMARK_DATA__", data)


def _show_animation(history, record_name, ky, slope, polarity, fs_static=None):
    st.subheader("Sliding-block animation")
    st.caption("Watch the block and response histories together. Select the record, ky and polarity above.")
    html = _animation_html(history, record_name, ky, slope, polarity, fs_static)
    # Content height adapts to the desktop or mobile layout without a nested scroll area.
    if callable(getattr(st, "iframe", None)):
        st.iframe(html, height="content", alt="Newmark sliding-block animation and response histories")
    else:
        import streamlit.components.v1 as components
        # JavaScript updates the frame height through the component message API.
        components.html(html, height=650, scrolling=False)


_ANIMATION_TEMPLATE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{font-family:Arial,sans-serif;color:#1F2A2A;background:#fff;font-size:14px;color-scheme:light}
*{box-sizing:border-box}html,body{margin:0;padding:0;overflow-x:hidden}
button,select,input{font:inherit}button,select{border:1px solid #ADC8C4;border-radius:7px;background:#fff;padding:8px 12px;color:#164C4F;min-height:38px}
button{cursor:pointer}button.primary{background:#116066;color:#fff;border-color:#116066;min-width:88px}
button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #C8702A;outline-offset:2px}
.wrap{width:100%;max-width:1440px;margin:auto;border:1px solid #D5E3E1;border-radius:11px;padding:14px;background:#fff}
.record-line{display:flex;gap:10px;align-items:baseline;justify-content:space-between;margin-bottom:10px;line-height:1.4}
.record{font-size:13px;font-weight:700;overflow-wrap:anywhere;min-width:0}
.polarity{font-size:12px;color:#506361;white-space:nowrap}
.metrics{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin-bottom:12px}
.metric{background:#EDF5F4;border:1px solid #D8E7E4;border-radius:7px;padding:9px 12px;min-width:0}
.metric span{display:block;font-size:11px;line-height:1.3;color:#506361}
.metric strong{display:block;font-size:20px;line-height:1.3;font-variant-numeric:tabular-nums;margin-top:3px;color:#116066;overflow-wrap:anywhere}
.toolbar{display:flex;align-items:center;gap:9px;flex-wrap:wrap;margin-bottom:12px}
.toolbar .speed-label{font-size:12px;color:#506361;margin-left:5px}
.seek{display:flex;gap:8px;align-items:center;flex:1 1 240px;min-width:0;margin-left:4px}
.seek label{font-size:12px;color:#506361}.seek input{flex:1;min-width:45px;accent-color:#116066;height:26px}
.seek output{font-size:12px;min-width:114px;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.panels{display:grid;grid-template-columns:minmax(0,.95fr) minmax(0,1.05fr);gap:12px}
.panel{min-width:0;border:1px solid #D5E3E1;border-radius:9px;background:#fff;overflow:hidden}
.panel-head{background:#EDF5F4;padding:9px 12px;font-size:13px;font-weight:700;line-height:1.3}
.panel-body{padding:8px 10px 10px;min-width:0}
canvas{display:block;width:100%;max-width:100%}#slope{height:242px}#plots{height:320px}
.diagram-note{font-size:11px;color:#62736F;line-height:1.4;margin:2px 0 7px}
.current-row{background:#F5F8F7;border:1px solid #E4ECEA;border-radius:7px;padding:9px;display:flex;align-items:center;gap:10px;justify-content:space-between;min-height:48px}
.current{font-size:11px;color:#506361;text-align:right}.current strong{font-size:17px;color:#1F2A2A;display:block;margin-top:2px;font-variant-numeric:tabular-nums}
.state{display:inline-block;border-radius:20px;padding:6px 10px;background:#E8EEEC;color:#405550;font-weight:700;font-size:12px;white-space:nowrap}
.state.sliding{background:#116066;color:#fff}
.snapshot{display:flex;gap:14px;justify-content:space-between;flex-wrap:wrap;font-size:11px;color:#506361;line-height:1.5;margin-top:5px}
.snapshot strong{color:#1F2A2A;font-weight:600;font-variant-numeric:tabular-nums}
.legend{display:flex;gap:7px 16px;flex-wrap:wrap;align-items:center;font-size:11px;color:#506361;line-height:1.6;margin-top:10px}
.key{display:inline-block;width:17px;height:3px;vertical-align:middle;margin-right:5px;background:#116066}
.key.dash{height:0;border-top:2px dashed #334744;background:none}.key.water{background:#3B82C4}
.key.ghost{height:0;border-top:2px dotted #8A9A9A;background:none}.key.band{height:10px;background:#DCEBE9}
.key.threshold{height:0;border-top:2px dashed #C0392B;background:none}
.foot{display:flex;justify-content:space-between;align-items:baseline;gap:8px;flex-wrap:wrap;border-top:1px solid #E9EFED;margin-top:8px;padding-top:7px}
.notice{font-size:11px;color:#506361;line-height:1.4;flex:1 1 280px}.status{font-size:11px;color:#506361;white-space:nowrap}
@media(max-width:760px){.panels{grid-template-columns:minmax(0,1fr)}#slope{height:230px}#plots{height:320px}
 .wrap{padding:10px}.toolbar{gap:7px}.seek{flex-basis:100%;margin-left:0}.metric{padding:8px}.metric strong{font-size:17px}}
@media(max-width:420px){.record-line{display:block}.polarity{display:block;margin-top:3px}.metrics{gap:6px}.metric span{font-size:10px}
 .metric strong{font-size:16px}.current-row{gap:6px}.legend{gap:5px 10px}.seek output{min-width:104px;font-size:11px}}
</style></head><body>
<main class="wrap" id="wrap">
 <div class="record-line"><div class="record" id="record"></div><div class="polarity" id="polarity"></div></div>
 <div class="metrics" aria-label="Final analysis results">
  <div class="metric"><span>Static factor of safety</span><strong id="fs-final"></strong></div>
  <div class="metric"><span>Yield acceleration ky (g)</span><strong id="ky-final"></strong></div>
  <div class="metric"><span>Final displacement (cm)</span><strong id="d-final"></strong></div>
 </div>
 <div class="toolbar" aria-label="Animation controls">
  <button class="primary" id="play" type="button">Play</button><button id="replay" type="button">Replay</button>
  <label class="speed-label" for="speed">Speed</label>
  <select id="speed"><option value="0.5">0.5x</option><option value="1" selected>1x</option><option value="2">2x</option></select>
  <div class="seek"><label for="time">Time</label><input id="time" type="range" min="0" max="1" step="any" value="0" aria-label="Animation time">
   <output id="clock" for="time"></output></div>
 </div>
 <div class="panels">
  <section class="panel" aria-labelledby="slope-heading"><div class="panel-head" id="slope-heading">Slope movement</div>
   <div class="panel-body">
    <canvas id="slope" role="img" aria-label="Schematic slope with block movement following the calculated displacement"></canvas>
    <div class="diagram-note" id="scale-note"></div>
    <div class="current-row"><span class="state" id="state" role="status" aria-live="off">At rest</span>
     <div class="current">Current displacement<strong><span id="dval"></span> cm</strong></div></div>
   </div></section>
  <section class="panel" aria-labelledby="plots-heading"><div class="panel-head" id="plots-heading">Response histories</div>
   <div class="panel-body">
    <canvas id="plots" role="img" aria-label="Acceleration, relative velocity and displacement with synchronized time cursor"></canvas>
    <div class="snapshot"><span>Current a: <strong id="aval"></strong> g</span><span>Current v rel: <strong id="vval"></strong> cm/s</span></div>
   </div></section>
 </div>
 <div class="legend" aria-label="Legend">
  <span><i class="key dash"></i>Slip plane</span><span id="water-key"><i class="key water"></i>Water table</span>
  <span><i class="key ghost"></i>Starting position</span><span><i class="key band"></i>Sliding interval</span>
  <span><i class="key threshold"></i>ky threshold</span>
 </div>
 <div class="foot"><div class="notice" id="notice"></div><span class="status" id="status"></span></div>
</main><script>
"use strict";
const data=__NEWMARK_DATA__;
const el=id=>document.getElementById(id),T=data.time,end=T[T.length-1],begin=T[0];
const ink="#1F2A2A",teal="#116066",red="#C0392B",gray="#8A9A9A",water="#3B82C4";
let now=begin,playing=false,raf=0,lastStamp=null,index=0,plotCache=null,layoutRaf=0,lastHeight=-1;
const amplitude=Math.max(data.ky,...data.plot.map(i=>Math.abs(data.a[i])),1e-9);
function value(x,digits=4){if(x===0)return (0).toFixed(digits);if(Math.abs(x)<Math.pow(10,-digits))return x.toExponential(2);return x.toFixed(digits);}
el("record").textContent=data.record;
el("polarity").textContent="Polarity: "+data.polarity+" | Episodes: "+data.episodes;
el("fs-final").textContent=data.fs===null?"Not calculated":value(data.fs,3);
el("fs-final").title=data.fs===null?"ky was entered directly; no slope stability calculation is available.":"Static factor of safety from the slope calculation.";
el("ky-final").textContent=value(data.ky);
el("d-final").textContent=value(data.finalD);
el("time").min=String(begin);el("time").max=String(end);
el("water-key").hidden=data.geometry.generic||data.geometry.dw===null||data.geometry.dw>=data.geometry.z;
el("notice").textContent=data.finalD===0?"No sliding displacement for this selection.":
 (data.geometry.generic?"Sketch only: slope geometry was not supplied. The response uses your entered ky.":
  "Schematic geometry. Current values use the original calculation time samples.");
function sampleAt(t){let lo=0,hi=T.length-1;while(lo<hi){const m=Math.ceil((lo+hi)/2);if(T[m]<=t)lo=m;else hi=m-1;}return lo;}
function fit(canvas){const box=canvas.getBoundingClientRect(),w=Math.max(1,box.width),h=Math.max(1,box.height),dpr=window.devicePixelRatio||1;
 const pw=Math.round(w*dpr),ph=Math.round(h*dpr);if(canvas.width!==pw||canvas.height!==ph){canvas.width=pw;canvas.height=ph;}
 const ctx=canvas.getContext("2d");ctx.setTransform(dpr,0,0,dpr,0,0);return {ctx,w,h,dpr};}
function text(c,s,x,y,color=ink,size=11,align="left"){c.fillStyle=color;c.font=size+"px Arial";c.textAlign=align;c.fillText(s,x,y);}
function line(c,pts,color,width=1,dash=[]){c.beginPath();pts.forEach((p,i)=>i?c.lineTo(p[0],p[1]):c.moveTo(p[0],p[1]));
 c.strokeStyle=color;c.lineWidth=width;c.setLineDash(dash);c.stroke();c.setLineDash([]);}
function polygon(c,pts,fill,stroke=ink,dash=[]){c.beginPath();pts.forEach((p,i)=>i?c.lineTo(p[0],p[1]):c.moveTo(p[0],p[1]));c.closePath();
 if(fill){c.fillStyle=fill;c.fill();}c.strokeStyle=stroke;c.lineWidth=1.5;c.setLineDash(dash);c.stroke();c.setLineDash([]);}
function arrow(c,x,y,dx,dy,color){const m=Math.hypot(dx,dy);if(m<3)return;const ux=dx/m,uy=dy/m;
 line(c,[[x,y],[x+dx,y+dy]],color,3);polygon(c,[[x+dx,y+dy],[x+dx-9*ux+5*uy,y+dy-9*uy-5*ux],[x+dx-9*ux-5*uy,y+dy-9*uy+5*ux]],color,color);}
function slope(){const {ctx:c,w,h}=fit(el("slope"));c.clearRect(0,0,w,h);if(w<60)return;
 const g=data.geometry,b=g.beta*Math.PI/180,u=[Math.cos(b),Math.sin(b)],n=[Math.sin(b),-Math.cos(b)];
 const L=Math.min(w*.78,(h-100)/Math.max(u[1],.03)),x=(w-L*u[0])/2,y=43;
 const depth=Math.min(35,Math.max(17,L*.13)),ppm=depth/(g.z*Math.cos(b));
 const gain=data.finalD>0?(.25*L)/(data.finalD/100*ppm):1;
 const shift=(data.d[index]/100)*ppm*gain;
 const p=(s,k=0)=>[x+s*u[0]-k*n[0],y+s*u[1]-k*n[1]];
 const s0=p(0),s1=p(L);
 polygon(c,[[0,s0[1]],s0,s1,[w,s1[1]],[w,h-16],[0,h-16]],"#E8DCC4","#E8DCC4");
 line(c,[[0,s0[1]],s0,s1,[w,s1[1]]],"#B9A57F",2);
 line(c,[p(0,depth),p(L,depth)],ink,1.5,[6,4]);
 if(!g.generic&&g.dw!==null&&g.dw<g.z)line(c,[p(0,depth*g.dw/g.z),p(L,depth*g.dw/g.z)],water,2);
 const start=.22*L,bl=.19*L,block=s=>[p(s),p(s+bl),p(s+bl,depth),p(s,depth)];
 polygon(c,block(start+shift),data.v[index]>0?teal:"#749A97",ink);polygon(c,block(start),null,gray,[2,4]);
 const center=p(start+shift+bl/2,-15),a=data.a[index],alen=Math.max(-54,Math.min(54,a/amplitude*54));
 arrow(c,center[0],center[1],alen*u[0],alen*u[1],a>data.ky?red:gray);
 text(c,g.generic?"Sketch only":"Slope angle: "+value(g.beta,1)+" deg",3,16,teal,11);
 text(c,"Downslope",Math.min(w-40,s1[0]+1),Math.min(h-23,s1[1]-9),"#506361",10,"center");
 text(c,"Schematic",w-3,h-2,"#62736F",10,"right");
 el("scale-note").textContent=data.finalD===0?"No displacement. The block remains at its starting position.":
  "Movement drawn x"+(gain>=100?gain.toFixed(0):gain>=1?gain.toFixed(1):gain.toPrecision(2))+" for visibility.";}
function extent(arr,nonnegative=false){let lo=0,hi=0;for(const j of data.plot){lo=Math.min(lo,arr[j]);hi=Math.max(hi,arr[j]);}
 if(nonnegative)return [0,hi>0?hi*1.18:1];let r=hi-lo;if(r===0)r=Math.max(Math.abs(hi)*.2,.01);return [lo-r*.12,hi+r*.18];}
function number(x){if(x===0)return "0";return Math.abs(x)<.001||Math.abs(x)>=10000?x.toExponential(1):Number(x.toPrecision(3)).toString();}
function makePlots(){const {ctx:visible,w,h,dpr}=fit(el("plots"));
 const off=document.createElement("canvas");off.width=el("plots").width;off.height=el("plots").height;
 const c=off.getContext("2d");c.scale(dpr,dpr);c.fillStyle="#fff";c.fillRect(0,0,w,h);
 const left=w<340?55:61,right=Math.max(left+1,w-12),top=23,gap=28,bottom=29,ph=(h-top-bottom-gap*2)/3;
 const ex=extent(data.a);ex[1]=Math.max(ex[1],data.ky*1.15);
 const rows=[{arr:data.a,range:ex,label:"Signed acceleration (g)",color:"#455B58"},
  {arr:data.v,range:extent(data.v,true),label:"Relative velocity (cm/s)",color:teal},
  {arr:data.d,range:extent(data.d,true),label:"Displacement (cm)",color:teal}];
 const tx=t=>left+(t-begin)/(end-begin)*(right-left);
 rows.forEach((r,k)=>{r.y=top+k*(ph+gap);r.height=ph;r.ty=val=>r.y+ph-(val-r.range[0])/(r.range[1]-r.range[0])*ph;
  c.save();c.beginPath();c.rect(left,r.y,right-left,ph);c.clip();c.fillStyle="#E0EEEC";
  for(const [a,b] of data.bands)c.fillRect(tx(a),r.y,Math.max(1,tx(b)-tx(a)),ph);
  for(let q=0;q<3;q++){const val=r.range[0]+(r.range[1]-r.range[0])*q/2;line(c,[[left,r.ty(val)],[right,r.ty(val)]],"#E5ECEB");}
  line(c,data.plot.map(i=>[tx(T[i]),r.ty(r.arr[i])]),r.color,1.3);
  if(k===0)line(c,[[left,r.ty(data.ky)],[right,r.ty(data.ky)]],red,1.4,[5,4]);c.restore();
  text(c,r.label,left,r.y-8,ink,11);
  for(let q=0;q<3;q++){const val=r.range[0]+(r.range[1]-r.range[0])*q/2;text(c,number(val),left-6,r.ty(val)+3,"#506361",10,"right");}
  line(c,[[left,r.y],[left,r.y+ph],[right,r.y+ph]],"#B4C8C5");
 });
 for(let q=0;q<=4;q++){const t=begin+(end-begin)*q/4;text(c,t.toFixed(1),tx(t),h-14,"#506361",10,"center");}
 text(c,"Time (s)",(left+right)/2,h-1,"#506361",10,"center");
 plotCache={canvas:off,w,h,left,right,rows,tx,dpr};return visible;}
function plots(){let {ctx:c,w,h,dpr}=fit(el("plots"));if(w<80)return;
 if(!plotCache||plotCache.w!==w||plotCache.h!==h||plotCache.dpr!==dpr)c=makePlots();
 c.drawImage(plotCache.canvas,0,0,plotCache.w,plotCache.h);const x=plotCache.tx(now);
 plotCache.rows.forEach(r=>{line(c,[[x,r.y],[x,r.y+r.height]],ink,1);
  c.beginPath();c.arc(plotCache.tx(T[index]),r.ty(r.arr[index]),3,0,2*Math.PI);c.fillStyle=r.color;c.fill();});}
function render(){index=sampleAt(now);el("time").value=String(now);el("clock").textContent=now.toFixed(2)+" / "+end.toFixed(2)+" s";
 el("aval").textContent=(data.a[index]>=0?"+":"")+value(data.a[index]);el("vval").textContent=value(data.v[index]);el("dval").textContent=value(data.d[index]);
 const sliding=data.v[index]>0;el("state").textContent=sliding?"Sliding":"At rest";el("state").className=sliding?"state sliding":"state";
 el("status").textContent=now>=end?(sliding?"End of record; block still moving":"End of record"):(playing?"Playing":"Paused");
 el("play").textContent=playing?"Pause":now>=end?"Play again":"Play";slope();plots();}
function pause(){playing=false;lastStamp=null;cancelAnimationFrame(raf);raf=0;}
function tick(stamp){if(!playing)return;if(lastStamp!==null)now=Math.min(end,now+(stamp-lastStamp)/1000*Number(el("speed").value));
 lastStamp=stamp;if(now>=end)pause();render();if(playing)raf=requestAnimationFrame(tick);}
function play(){if(now>=end)now=begin;playing=true;lastStamp=null;cancelAnimationFrame(raf);render();raf=requestAnimationFrame(tick);}
el("play").addEventListener("click",()=>{if(playing){pause();render();}else play();});
el("replay").addEventListener("click",()=>{pause();now=begin;play();});
el("time").addEventListener("input",()=>{pause();now=Number(el("time").value);render();});
el("speed").addEventListener("change",()=>{lastStamp=null;});
document.addEventListener("visibilitychange",()=>{if(document.hidden){pause();render();}});
window.addEventListener("pagehide",()=>{pause();cancelAnimationFrame(layoutRaf);});
// The modern iframe sizes itself to this document. The message supports the
// older Streamlit HTML component as well, including when tabs become visible.
function notifyHeight(){const height=Math.ceil(el("wrap").getBoundingClientRect().height)+2;
 if(height!==lastHeight){lastHeight=height;window.parent.postMessage({isStreamlitMessage:true,type:"streamlit:setFrameHeight",height},"*");}}
function layout(){cancelAnimationFrame(layoutRaf);layoutRaf=requestAnimationFrame(()=>{layoutRaf=0;plotCache=null;render();notifyHeight();});}
new ResizeObserver(layout).observe(el("wrap"));window.addEventListener("resize",layout);
render();notifyHeight();
</script></body></html>
'''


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


import sys
TAB_TOP = "0rem" if sys.platform == "emscripten" else "3.75rem"  # Hugging Face (stlite) has no header

st.html(f"""
<style>
div[data-testid="stTabs"],
div[data-testid="stTabs"] > div,
div[data-baseweb="tabs"] {{
  overflow: visible !important;
}}
div[data-testid="stTabs"] div[role="tablist"] {{
  position: sticky !important;
  top: {TAB_TOP};
  z-index: 999;
  background-color: white;
  padding-top: 0.4rem;
}}
</style>
""")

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
    c = decimal_input(sb, 'Effective cohesion c′ (kPa)', value=10.0, step=1.0, help='Effective (drained) cohesion of the soil on the slip plane. Use 0 for clean sand.', key='decimal_c')
    phi = decimal_input(sb, 'Effective friction angle φ′ (deg)', value=30.0, step=1.0, help='Effective (drained) friction angle of the soil on the slip plane.', key='decimal_phi')
    gamma = decimal_input(sb, 'Unit weight γ (kN/m³)', value=19.0, step=0.5, help='Total unit weight of the soil above the slip plane. Must be larger than the unit weight of water.', key='decimal_gamma')
    z = decimal_input(sb, 'Vertical depth of slip plane z (m)', value=3.0, step=0.5, help='Vertical depth from the ground surface to the slip plane.', key='decimal_z')
    beta = decimal_input(sb, 'Slope angle β (deg)', value=25.0, step=1.0, help='Angle of the ground surface from the horizontal. The slip plane is parallel to it.', key='decimal_beta')
    dry = sb.checkbox("Dry slope (no water table)", value=False,
                      help="Tick if there is no water table above the slip plane.")
    dw = None if dry else decimal_input(sb, 'Water table depth dw (m)', value=1.5, step=0.5, help='Vertical depth from the ground surface to the water table. Seepage is assumed parallel to the slope.', key='decimal_dw')
    gamma_w = decimal_input(sb, 'Unit weight of water γw (kN/m³)', value=nt.GAMMA_W, step=0.01, help='Usually 9.81 kN/m³.', key='decimal_gamma_w')
    slope = {"name": name or "slope_1", "c": c, "phi": phi, "gamma": gamma,
             "z": z, "beta": beta, "dw": dw, "gamma_w": gamma_w}
else:
    ky_direct_text = sb.text_input(
        "ky values (g)", "0.05, 0.10, 0.20",
        help=("Yield acceleration in g. A ky calculated by this tool from FS acts along the slope. "
              "A yield coefficient from a pseudostatic limit-equilibrium analysis is usually horizontal. "
              "The tool uses the value you enter as it is. Use a point for decimals; separate several values with commas."))

sb.header("2. Ground motion")
uploads = sb.file_uploader("PEER .AT2 files (units of g)", type=["at2", "AT2"],
                           accept_multiple_files=True,
                           help="PEER .AT2 files with acceleration in g. More than one file can be uploaded.")
EXAMPLE_RECORD = os.path.join(HERE, "examples", "HerMark_synthetic_example.AT2")
use_example = sb.checkbox(
    "Use example record (synthetic, not a real earthquake)", value=False,
    help=("Loads a synthetic record stored with the app, so no file has to be uploaded: filtered random "
          "shaking, 20 s, PGA 0.30 g, in PEER .AT2 format. It is not a real earthquake and is only for "
          "trying the tool. It can be used together with uploaded files."))
if os.path.exists(EXAMPLE_RECORD):
    with open(EXAMPLE_RECORD, "rb") as _f:
        sb.download_button("Download example record (.AT2)", _f.read(),
                           file_name="HerMark_synthetic_example.AT2", mime="text/plain", key="dl_example",
                           help="Save the example file, for example to see the .AT2 format or to try the upload.")
do_scale = sb.checkbox("Scale each record to a target PGA", value=False,
                       help="Multiplies each record so that its peak acceleration equals the target value.")
target_pga = decimal_input(sb, 'Target PGA (g)', value=0.3, step=0.05, help='Peak ground acceleration after scaling, in g.', key='decimal_target_pga') if do_scale else None

# Invalid numeric text never reaches slope analysis or ground-motion scaling.
if _DECIMAL_INPUT_ERRORS:
    st.error("Correct the highlighted numeric inputs before running the analysis.")
    st.stop()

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
sources = [(up.name, lambda up=up: read_uploaded_at2(up)) for up in uploads or []]
if use_example:
    if os.path.exists(EXAMPLE_RECORD):
        sources.insert(0, (os.path.basename(EXAMPLE_RECORD), lambda: nt.read_at2(EXAMPLE_RECORD)))
    else:
        input_errors.append("The example record is not available in this copy of the app. Upload a .AT2 file instead.")
for file_name, read_record in sources:
    try:
        rec = read_record()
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
        input_errors.append(f"File '{file_name}' was not used. {friendly_error(e)}")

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

        t = res["time"]
        fig, axs = plt.subplots(3, 1, figsize=(9, 6.5), sharex=True)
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

        _show_animation(res, rec["name"], ky_sel, slope, s_label,
                        fs_static=fs_row["FS"] if fs_row is not None else None)

        with st.expander("How to read this animation", expanded=False):
            st.markdown("""
- **Final displacement** is the end-of-record result for the selected polarity.
- **Current displacement**, acceleration and relative velocity follow the time slider.
- **Sliding** means the calculated relative velocity is positive. The block can continue moving
  after acceleration falls below ky, until relative velocity returns to zero.
- The **red arrow** indicates signed acceleration above ky. The dashed outline is the starting position.
- **Movement drawn x...** is a display scale. It does not change the reported displacement.
- With **direct ky**, the slope is a sketch only. Static FS and groundwater geometry are not inferred.
- The background plots retain the extrema of reduced display samples. Numeric readouts, block position
  and sliding status use the full calculation history. The CSV contains the full history.
""")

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
    A = decimal_input(c1, 'Pulse amplitude A (g)', value=0.5, step=0.05, key='decimal_pulse_A')
    t0 = decimal_input(c2, 'Pulse duration t0 (s)', value=0.2, step=0.05, key='decimal_pulse_t0')
    dtp = c3.selectbox("Time step dt (s)", [0.02, 0.01, 0.005, 0.002, 0.001, 0.0005], index=4)
    ky_txt = st.text_input("ky values (g)", "0.05, 0.10, 0.20, 0.30, 0.40", key="ver_ky",
                           help="Use a point for decimals. Commas separate different ky values.")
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
