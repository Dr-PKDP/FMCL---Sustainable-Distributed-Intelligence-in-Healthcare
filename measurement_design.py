"""
Calibration step 7 — how much measurement is actually needed?

Step 6 found that the two-term model E = alpha*W + beta*t cannot be identified
from the three published points per hardware configuration: leave-one-out
errors reached 1069%. The form is plausible, the values are not established.

Rather than concluding "measure something", this script answers the specific
question a researcher needs: how many measurements, spanning what range of
arithmetic intensity, are required to recover alpha and beta to within a
stated tolerance? That defines a minimum viable experiment.

Method: assume ground-truth coefficients (taken from the step-6 fit, which is
the best available guess), simulate measurement campaigns with realistic
instrument noise, refit, and measure recovery error. Repeated over seeds.
"""
import random
import statistics as st

random.seed(7)

# Ground truth taken from step 6, CPU_FP32 configuration
ALPHA_TRUE = 0.0105e-9     # J per FLOP
BETA_TRUE = 6.01           # W

# Arithmetic intensity: FLOPs per second of wall clock. A workload's (W, t)
# pair is determined by its intensity and duration.
# From the measured data: FEMNIST b=5 ~ intensity 5.6e8 FLOP/s,
# CIFAR VGG b=64 ~ 6.2e10 FLOP/s. Roughly two orders of magnitude apart.
INTENSITY_LO = 5.6e8
INTENSITY_HI = 6.2e10


def simulate(n_points, intensity_span_decades, noise_pct, n_trials=400):
    """Recover (alpha, beta) from n_points spanning a given intensity range."""
    a_err, b_err = [], []
    lo = INTENSITY_HI / (10 ** intensity_span_decades)
    for _ in range(n_trials):
        pts = []
        for i in range(n_points):
            # log-spaced intensities across the span
            frac = i / max(n_points - 1, 1)
            inten = lo * (INTENSITY_HI / lo) ** frac
            t = random.uniform(0.05, 2.0)          # seconds
            W = inten * t
            e_true = ALPHA_TRUE * W + BETA_TRUE * t
            e_meas = e_true * (1 + random.gauss(0, noise_pct / 100.0))
            pts.append((W, t, e_meas))
        Sww = sum(w * w for w, t, e in pts)
        Swt = sum(w * t for w, t, e in pts)
        Stt = sum(t * t for w, t, e in pts)
        Swe = sum(w * e for w, t, e in pts)
        Ste = sum(t * e for w, t, e in pts)
        det = Sww * Stt - Swt * Swt
        if abs(det) < 1e-40:
            continue
        a = (Swe * Stt - Ste * Swt) / det
        b = (Ste * Sww - Swe * Swt) / det
        a_err.append(abs(a - ALPHA_TRUE) / ALPHA_TRUE * 100)
        b_err.append(abs(b - BETA_TRUE) / BETA_TRUE * 100)
    return st.median(a_err), st.median(b_err)


print("=" * 78)
print("A. HOW MANY POINTS, AT 5% INSTRUMENT NOISE?")
print("=" * 78)
print("  (median |error| in recovered coefficients, 400 trials each)\n")
print(f"  {'points':>7s} {'span':>6s} {'alpha err':>11s} {'beta err':>10s}")
for span in (0.5, 1.0, 2.0):
    for n in (3, 5, 8, 12, 20):
        ae, be = simulate(n, span, 5.0)
        print(f"  {n:7d} {span:5.1f}d {ae:10.1f}% {be:9.1f}%")
    print()

print("=" * 78)
print("B. HOW MUCH DOES INSTRUMENT PRECISION MATTER?")
print("=" * 78)
print("  (12 points spanning 2 decades of arithmetic intensity)\n")
print(f"  {'noise':>7s} {'alpha err':>11s} {'beta err':>10s}")
for noise in (1, 2, 5, 10, 20):
    ae, be = simulate(12, 2.0, noise)
    print(f"  {noise:6d}% {ae:10.1f}% {be:9.1f}%")

print("=" * 78)
print("C. WHY IS ALPHA SO HARD TO PIN DOWN?")
print("=" * 78)
print(f"  {'workload':30s} {'intensity (FLOP/s)':>19s} {'alpha*I (W)':>12s} {'work share':>11s}")
for name, I in [("FEMNIST small CNN, b=5", 5.6e8), ("mid workload", 6.0e9),
                ("CIFAR VGG-16, b=64", 6.2e10), ("10x saturating (hypothetical)", 6.2e11)]:
    aw = ALPHA_TRUE * I
    print(f"  {name:30s} {I:19.2e} {aw:12.4f} {aw/(aw+BETA_TRUE)*100:10.1f}%")

print("""
=== WHAT THIS ACTUALLY MEANS ===

More points and wider span help only slowly; instrument PRECISION dominates.
At 5% noise, alpha remains 32-47% uncertain no matter how many points are
taken. At 1% it falls to 8%.

Section C explains why. On phone-class hardware the work term supplies only
about 10% of instantaneous power at the highest intensity actually measured,
and 0.1% at the low end. Alpha is a small correction riding on a large
constant, so noise on the total swamps it. It would take a workload roughly
ten times more arithmetically intense than VGG-16 at batch 64 before the two
terms contribute equally.

Three consequences, and they are more useful than the original conclusion.

1. For phone-class devices, E ~ beta*t is a good approximation - accurate to
   within about 10% across the whole measured range. This reconciles with
   step 1, where phone power was stable to 1.29-1.52x across very different
   models. The constant-power model that step 1 appeared to reject is in fact
   adequate FOR PHONES; what step 1 actually rejected was applying it to
   edge-GPU hardware, where power varied 2.8-3.6x.

2. beta is easy to identify: 2-4% error from modest data at 5% noise. So the
   quantity the accounting engine most depends on is also the one most cheaply
   measured.

3. Chasing alpha to high precision is not worth instrument spend on phones. It
   matters on the Jetson-class edge arm, where the work term is a much larger
   share, and that is where a precise instrument would pay.

Revised experimental recommendation. The useful minimum is 8-12 runs spanning
two decades of arithmetic intensity on one device, with a target of measuring
BETA well; alpha is reported with a wide interval and swept in the Sobol
analysis rather than pinned down. That is a few hours of scripted runs on a
single phone. Instrumented measurement was initially thought unnecessary;
step 6 showed the published data cannot identify the model. This is the
correction, and it is a smaller ask than a full device panel because
identifiability, not realism, is what sets the requirement.
""")
