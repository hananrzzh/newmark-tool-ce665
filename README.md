<p align="center"><img src="hermark_logo.svg" alt="HerMark logo" width="260"></p>

# HerMark: Newmark Sliding-Block Tool

A web tool for estimating earthquake-induced permanent slope displacement with the
rigid sliding-block method of Newmark (1965).

The tool computes the static factor of safety and the yield acceleration ky of an
infinite slope from soil and slope parameters, or accepts ky as a direct input. It then
integrates each uploaded earthquake record in both polarities and reports the permanent
displacement, peak sliding velocity, and time histories.

## Use online

| Link | Note |
|---|---|
| https://rigid-block-newmark.streamlit.app | Main link. Streamlit Community Cloud. May be blocked on some networks |
| https://rigid-block-newmark.static.hf.space | Backup link. Hugging Face. Python runs in your browser, so the first visit takes some time to load |

## Files

| File | Purpose |
|---|---|
| `newmark_tool.py` | All calculations. Can also be run from the command line |
| `app.py` | Web page (Streamlit). It calls the functions in `newmark_tool.py` and does no calculation itself |
| `requirements.txt` | Python libraries needed |
| `.streamlit/config.toml` | Colours and font of the web page |
| `hermark_logo.svg` | HerMark logo shown in the page header |
| `hermark_favicon_64.png` | Browser tab icon |
| `architects_daughter.woff2` | Architects Daughter font (SIL Open Font License) for the header text |

Keep `app.py`, `newmark_tool.py`, the logo, icon and font files, and the `.streamlit` folder together in the same folder.
Without `.streamlit/config.toml` the tool still works, but with the default Streamlit colours and font.

## Run on a computer

```
pip install -r requirements.txt
streamlit run app.py
```

The page opens in the browser at `http://localhost:8501`.

## How to use the web page

1. In the sidebar, enter the soil and slope parameters, or enter ky directly.
2. Upload one or more PEER `.AT2` files (acceleration in g). Scaling each record to a
   target PGA is optional.
3. Read the results in the tabs:

| Tab | Content |
|---|---|
| Slope stability | Factor of safety, yield acceleration, pore pressure and stresses on the slip plane |
| Newmark displacement | D+, D−, D max, D mean, peak sliding velocity, PGA, Ia and ky/PGA for each record |
| Time history | Ground acceleration with ky, relative velocity, relative displacement, and an animation of the sliding block |
| Displacement vs ky | D max against ky for every record |
| Verification | Rectangular pulse: tool against the closed-form solution of Newmark (1965) |
| Help and limits | Units, sign convention, limits of validity, glossary, references |

Every table has a CSV download button.

## Inputs and units

| Input | Unit | Note |
|---|---|---|
| Effective cohesion c′ | kPa | 0 or more |
| Effective friction angle φ′ | degrees | 0 ≤ φ′ < 90 |
| Slope angle β | degrees | 0 < β < 90. The slip plane is parallel to the ground surface |
| Unit weight of soil γ | kN/m³ | Must be larger than γw |
| Unit weight of water γw | kN/m³ | Default 9.81 |
| Depth of slip plane z | m | Vertical depth from the ground surface |
| Depth of water table dw | m | Vertical depth from the ground surface. Leave empty for a dry slope |
| ky (direct input) | g | Greater than 0. Used as entered |
| Ground motion record | g | PEER `.AT2` file. Line 3 must say UNITS OF G. NPTS and DT are read from line 4 |
| Target PGA (optional) | g | Greater than 0 and at most 5 |

In the web page, use a decimal point for numbers, for example 0.50.

## Outputs and units

| Output | Unit |
|---|---|
| Factor of safety FS | – |
| Yield acceleration ky | g (acts along the slope when calculated from FS) |
| Yield acceleration ay | m/s² |
| Pore pressure u and stresses on the slip plane | kPa |
| Permanent displacement D+, D−, D max, D mean | cm |
| Peak sliding velocity | cm/s |
| PGA | g |
| Arias intensity Ia | m/s |
| Time histories | s, g, cm/s, cm |
| Empirical estimates (command line only) | cm |

The command line also gives three empirical estimates for comparison:
Ambraseys and Menu (1988), Jibson (2007) PGA-based, and Jibson (2007) Arias-intensity-based.

## Sign convention

Positive acceleration and displacement are downslope. Polarity + uses the record as given.
Polarity − multiplies the record by −1. Upslope sliding is not allowed. D max is the larger
of D+ and D−. The governing polarity is the one that gives D max.

## Command line

One slope given by flags (omit `--dw` for a dry slope):

```
python newmark_tool.py RSN139_TABAS_DAY-L1.AT2 --c 5 --phi 30 --gamma 16 --z 1 --beta 35 --dw 0.5 --out results
```

Several slopes from a CSV file (columns: name, c_kPa, phi_deg, gamma_kNm3, z_m, beta_deg, dw_m;
leave dw_m empty for a dry slope):

```
python newmark_tool.py *.AT2 --slopes slopes.csv --out results
```

ky entered directly:

```
python newmark_tool.py *.AT2 --ky 0.02 0.05 0.10 0.20 --out results --plot-ky 0.10
```

Output files in the `results` folder:

| File | Content |
|---|---|
| `step1_static_FS.csv` | Stresses on the slip plane and FS for each slope |
| `step2_yield_acceleration.csv` | FS − 1, sin β, ky and ay for each slope |
| `step3_newmark_displacement.csv` | D+, D−, D max, peak sliding velocity, PGA, Ia, ky/PGA and the three empirical estimates |
| `newmark_results.csv` | Same as step 3, when ky is entered directly |
| `D_vs_ky.png` | D max against ky for every record |
| `history_*.png` | Acceleration, relative velocity and displacement for each record |

## Input checks

Invalid input is reported in plain language and is not used. Examples: a friction angle
outside 0 to 90°, a negative cohesion, a soil unit weight not larger than the unit weight
of water, a negative water table depth, a file that is not a PEER `.AT2` record, or a record
with a peak acceleration above 5 g (probably not in units of g). If FS ≤ 1, the slope fails
without an earthquake and the Newmark analysis is not run.

## Limits of validity

Rigid block, downslope sliding only, one horizontal component at a time, no vertical
acceleration, constant ky (no strength loss, no pore pressure rise), and an infinite slope
with seepage parallel to the slope when ky is calculated from soil parameters.

## Development

Developed as a term project for CE 665 Geotechnical Earthquake Engineering,
King Fahd University of Petroleum and Minerals.
