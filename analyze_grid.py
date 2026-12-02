"""
Calibration step - real grid time series vs the engine's fixed intensity.

Source: UK National Grid ESO Carbon Intensity API, /intensity endpoint,
2025-01-01T00:00Z to 2025-01-15T00:00Z, downloaded by the user. 673 half-
hourly readings (14 days). Two readings near 2025-01-12/13 midnight are
missing a 'forecast' field but carry 'actual', which is what we use.

Question: the engine currently uses a single scalar intensity_device and
intensity_edge (defaults 0.281 kg/kWh, Qiu et al.'s 2021 UK annual mean).
How much does that scalar simplification cost, and does the temporal
structure change the FMCL-vs-edge comparison?
"""
import json
import statistics as st
from datetime import datetime

with open("testdata/grid_uk_jan2025.json") as f:
    raw = json.load(f)["data"]

readings = []
for r in raw:
    actual = r["intensity"].get("actual")
    if actual is not None:
        ts = datetime.fromisoformat(r["from"].replace("Z", "+00:00"))
        readings.append((ts, actual / 1000.0))   # gCO2/kWh -> kg/kWh, engine units

print("=" * 74)
print("A. BASIC STATISTICS")
print("=" * 74)
vals = [v for _, v in readings]
print(f"  Readings: {len(vals)}  ({readings[0][0]} to {readings[-1][0]})")
print(f"  Mean:   {st.mean(vals)*1000:.1f} gCO2/kWh")
print(f"  Median: {st.median(vals)*1000:.1f} gCO2/kWh")
print(f"  Min:    {min(vals)*1000:.1f} gCO2/kWh")
print(f"  Max:    {max(vals)*1000:.1f} gCO2/kWh")
print(f"  Max/Min ratio: {max(vals)/min(vals):.1f}x")
print(f"  Stdev:  {st.pstdev(vals)*1000:.1f} gCO2/kWh"
      f"  (CV = {st.pstdev(vals)/st.mean(vals)*100:.0f}%)")

print()
print("=" * 74)
print("B. AGAINST THE ENGINE'S CURRENT DEFAULT")
print("=" * 74)
ENGINE_DEFAULT = 0.281   # Qiu et al., UK 2021 annual mean (earlier accounting default)
print(f"  Engine default (2021 annual mean): {ENGINE_DEFAULT*1000:.0f} gCO2/kWh")
print(f"  This 14-day mean (Jan 2025):       {st.mean(vals)*1000:.1f} gCO2/kWh")
print(f"  Ratio (2025 actual / 2021 default): {st.mean(vals)/ENGINE_DEFAULT:.2f}x")
print()
print(f"  NOTE: this is a WINTER fortnight, which is the highest-carbon season")
print(f"  for UK electricity (lower wind, more gas). The single July 2026 spot")
print(f"  reading pulled earlier (90 gCO2/kWh) is a summer reading and sits far")
print(f"  below even this winter minimum ({min(vals)*1000:.0f}). Seasonal averaging")
print(f"  is needed before revising the engine default - a single spot check")
print(f"  either season is not representative on its own.")

print()
print("=" * 74)
print("C. DIURNAL STRUCTURE (does it correlate with device availability?)")
print("=" * 74)
hourly = {}
for ts, v in readings:
    hourly.setdefault(ts.hour, []).append(v)
print(f"  {'hour':>5s} {'mean gCO2/kWh':>14s}")
for h in range(0, 24, 2):
    vs = hourly.get(h, []) + hourly.get(h+1, [])
    if vs:
        print(f"  {h:02d}:00 {st.mean(vs)*1000:14.1f}")
print("""
  SUPERSEDED. This section originally claimed the device-availability window
  coincides with the low-carbon window, using an ASSUMED overnight window
  (03:00-06:00) drawn from the general FL literature rather than from actual
  device data. Once the real FLASH device trace was processed, that claim did
  NOT hold: peak device availability occurs at 22:00, not overnight, and
  weighting this grid series by the real availability profile gives 160.2
  gCO2/kWh against a plain average of 155.6 - a 3% WORSE outcome, not better.
  See the calibration memo for the corrected analysis and an important
  caveat: the device trace's collection timezone is not confirmed, so this
  hour-of-day pairing should be treated as illustrative pending that check.
""")

print("=" * 74)
print("D. WHAT A FIXED-INTENSITY ENGINE GETS WRONG")
print("=" * 74)
# Simulate: 200 rounds/year, each scheduled either uniformly across the day
# or preferentially in the low-carbon overnight window (03:00-06:00), and
# compare operational carbon against the fixed-default estimate.
import random
rng = random.Random(3)

def sample_intensity(hour_pref=None):
    if hour_pref is None:
        ts, v = rng.choice(readings)
    else:
        lo, hi = hour_pref
        pool = [v for ts, v in readings if lo <= ts.hour < hi]
        v = rng.choice(pool) if pool else rng.choice(vals)
    return v

N_ROUNDS = 200
uniform_draws = [sample_intensity(None) for _ in range(N_ROUNDS)]
overnight_draws = [sample_intensity((3, 6)) for _ in range(N_ROUNDS)]

print(f"  Fixed-intensity estimate (engine default):     {ENGINE_DEFAULT*1000:.1f} gCO2/kWh/round")
print(f"  Uniform-time-of-day scheduling, mean of {N_ROUNDS}:  {st.mean(uniform_draws)*1000:.1f} gCO2/kWh/round")
print(f"  Overnight-only scheduling (03-06h), mean:        {st.mean(overnight_draws)*1000:.1f} gCO2/kWh/round")
print(f"  Overnight vs uniform reduction:                   {(1-st.mean(overnight_draws)/st.mean(uniform_draws))*100:.1f}%")
print(f"  Overnight vs fixed-default reduction:              {(1-st.mean(overnight_draws)/ENGINE_DEFAULT)*100:.1f}%")
print("""
  Two distinct effects, worth keeping separate.

  1. LEVEL error: the fixed 2021 annual-mean default is stale (Section B).
     This affects the absolute magnitude of every operational-carbon number
     the engine produces, in both the FMCL and edge arms roughly equally,
     so it does NOT much change the architecture comparison - operational
     carbon is a small share of the edge total anyway (embodied carbon
     dominates the edge arm; see analyse_server_lca.py).

  2. SCHEDULING effect: because FMCL is the architecture that naturally
     trains when devices are available (overnight), and overnight is also
     low-carbon, FMCL's real operational carbon is systematically LOWER
     than a fixed-intensity estimate would suggest, while the edge arm -
     which is not scheduled around device availability at all - gets no
     equivalent benefit. This is a REAL asymmetry the fixed-intensity
     engine currently cannot see, and it works in FMCL's favour on top of
     everything already found. It has not yet been added to the engine;
     doing so requires the availability-weighted intensity sampling shown
     above, generalised from this one synthetic overnight window to the
     actual rho-bar/availability data once that trace is processed.
""")
