# Newmark Sliding-Block Tool

A web tool for estimating earthquake-induced permanent slope displacement with the
rigid sliding-block method of Newmark (1965).

The tool computes the static factor of safety and the yield acceleration ky of an
infinite slope from soil and slope parameters, or accepts ky as a direct input. It then
integrates each uploaded earthquake record in both polarities and reports the permanent
displacement, peak sliding velocity, and time histories.

## Use online

| Link | Note |
|---|---|
| https://rigid-block-newmark.static.hf.space | Hugging Face. Python runs in your browser. The first visit takes some time to load |
| https://rigid-block-newmark.streamlit.app | Streamlit Community Cloud. Blocked on some networks, including the KFUPM campus network |

## Files

| File | Purpose |
|---|---|
| `app.py` | Web page (Streamlit) |
| `newmark_tool.py` | Calculation module. Can also be used from the command line |
| `requirements.txt` | Python libraries needed |
| `.streamlit/config.toml` | Colours and font of the web page |

Keep `app.py`, `newmark_tool.py` and the `.streamlit` folder together in the same folder.
Without `.streamlit/config.toml` the tool still works, but with the default Streamlit colours and font.

## Run on a computer

```
pip install -r requirements.txt
streamlit run app.py
```

The page opens in the browser at `http://localhost:8501`.

## How to use

1. In the sidebar, enter the soil and slope parameters, or enter ky directly.
2. Upload one or more PEER `.AT2` files (acceleration in g). Scaling each record to a
   target PGA is optional.
3. Read the results in the tabs:

| Tab | Content |
|---|---|
| Slope stability | Factor of safety, yield acceleration, stresses on the slip plane |
| Newmark displacement | D+, D−, D max, peak sliding velocity for each record |
| Time history | Ground acceleration with ky, relative velocity, relative displacement |
| Displacement vs ky | D max against ky for every record |
| Verification | Rectangular pulse: tool against the closed-form solution of Newmark (1965) |
| Help and limits | Units, sign convention, limits of validity, glossary, references |

Every table has a CSV download button.

## Input checks

Invalid input is reported in plain language and is not used. Examples: a friction angle
outside 0 to 90°, a negative cohesion, a soil unit weight not larger than the unit weight
of water, a file that is not a PEER `.AT2` record, or a record with a peak acceleration
above 5 g (probably not in units of g). If FS ≤ 1, the slope fails without an earthquake
and the Newmark analysis is not run.

## Limits of validity

Rigid block, downslope sliding only, one horizontal component, no vertical acceleration,
constant ky, and an infinite slope with seepage parallel to the slope when ky is calculated
from soil parameters.

## Development

Developed as a term project for CE 665 Geotechnical Earthquake Engineering,
King Fahd University of Petroleum and Minerals.
