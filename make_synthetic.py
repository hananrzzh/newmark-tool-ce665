"""Make a synthetic example ground-motion record in PEER .AT2 format (free to share, not a real earthquake).

Band-limited random noise (seed fixed) shaped by a build-up and decay envelope, baseline corrected,
then scaled to a target PGA. Usage: python make_synthetic.py
"""
import numpy as np

SEED, DT, DURATION, PGA_TARGET = 665, 0.01, 20.0, 0.30
OUT = "HerMark_synthetic_example.AT2"

rng = np.random.default_rng(SEED)
t = np.arange(0.0, DURATION, DT)
n = len(t)

# White noise filtered to about 1 to 8 Hz in the frequency domain (smooth taper at the band edges)
f = np.fft.rfftfreq(n, DT)
band = np.clip((f - 0.5) / 0.5, 0, 1) * np.clip((10.0 - f) / 2.0, 0, 1)
noise = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * band, n)

# Envelope: builds up, strong part around 4 to 9 s, then decays (Saragoni and Hart type shape)
env = (t / 5.0) ** 2 * np.exp(-2.0 * (t / 5.0 - 1.0))
env /= env.max()
acc = noise * env

# Baseline correction: remove a quadratic trend from velocity so the record ends near rest
vel = np.cumsum(acc) * DT
coef = np.polyfit(t, vel, 2)
acc = acc - np.gradient(np.polyval(coef, t), DT)
acc *= np.hanning(n) ** 0.05  # gentle taper so the first and last values are close to zero
acc *= PGA_TARGET / np.abs(acc).max()

with open(OUT, "w") as fh:
    fh.write("SYNTHETIC EXAMPLE RECORD - NOT A REAL EARTHQUAKE\n")
    fh.write(f"HerMark example: filtered random noise, seed {SEED}, PGA {PGA_TARGET:.2f} g. Free to share.\n")
    fh.write("ACCELERATION TIME SERIES IN UNITS OF G\n")
    fh.write(f"NPTS= {n:6d}, DT= {DT:8.4f} SEC,\n")
    for i in range(0, n, 5):
        fh.write("".join(f"{v:15.7E}" for v in acc[i:i + 5]) + "\n")
print(OUT, n, "points, PGA", np.abs(acc).max())
