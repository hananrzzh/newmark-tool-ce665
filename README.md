# Newmark Sliding-Block Tool: web page

CE 665 Term Project, Group 1, Track A.

The web page (`app.py`) is a user interface for `newmark_tool.py`.
It only calls the functions in `newmark_tool.py`. The equations and the
Newmark engine are not changed. The command-line use of `newmark_tool.py`
still works as before.

## Files

| File | Purpose |
|---|---|
| `app.py` | Web page (Streamlit) |
| `newmark_tool.py` | Calculation module (unchanged) |
| `requirements.txt` | Python libraries needed |

Keep `app.py` and `newmark_tool.py` in the same folder.

## Run on a computer

```
pip install -r requirements.txt
streamlit run app.py
```

The page opens in the browser at `http://localhost:8501`.

## How to use

1. Sidebar, part 1: enter the soil and slope parameters, or enter ky directly.
2. Sidebar, part 2: upload one or more PEER NGA-West2 `.AT2` files (units of g).
   Optional: scale each record to a target PGA (scale factor = target / record PGA).
3. Read the results in the tabs:

| Tab | Content |
|---|---|
| Steps 1 and 2: slope | FS (Eq. 1), ky (Eq. 2), ay (Eq. 3), stresses on the slip plane |
| Step 3: Newmark results | D+, D-, Dmax, peak sliding velocity, empirical benchmarks (Eqs. 8 to 10) |
| Time history | s·a(t) with ky, relative velocity, relative displacement |
| D vs ky | Dmax against ky for every record |
| Verification | Rectangular pulse, tool against closed form (Eq. 7a) |
| Method | Description of the method, all equations, how to read the results, references |
| Glossary | 45 terms and symbols with units, with a search box |
| Help and limits | Units, sign convention, limits of validity |

Every table has a CSV download button.

## Input checks

Bad input is reported in red and is not used. Examples: phi outside 0 to 90,
c < 0, gamma <= gamma_w, a file that is not an AT2 file, a record with
PGA > 5 g (probably not in units of g), a ky value that is not a positive number.
If FS <= 1 the page says the slope fails without an earthquake and does not run Newmark.

## Limits of validity

Rigid block, downslope sliding only, one horizontal component, no vertical
acceleration, constant ky, infinite slope with seepage parallel to the slope.
