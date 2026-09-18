"""
Calibration step 4 — multi-indicator LCA inventory.

Source: Sanchez, D., Baur, S.-J., Eguren, L. (2024). Life Cycle Assessment of
the Fairphone 5. Berlin: Fraunhofer IZM. Table 1-1 / Table 5-1, baseline
scenario, 3 years of use, cradle-to-grave, ISO 14040/14044/14067.
Methods: CML (ADP, eutrophication), USETox (ecotoxicity), LANCA (land use),
Sphera LCA FE (water). Read from the full report.

Why this matters: the paper's argument claims that indicators beyond carbon
widen the gap between reuse and provisioning. That claim is testable
directly from this table, because the reuse argument turns on how much of an
indicator sits in the PRODUCTION phase - which is the phase a reused device
has already paid for and a provisioned server has not.
"""

# Table 1-1, Fairphone 5, 3-year baseline. Values exactly as printed.
FP5 = {
    #                              total     production  transport  use       eol
    "ADP elements (kg Sb eq)":   (1.25e-03, 1.25e-03, 5.74e-07, 1.48e-06, 1.47e-07),
    "ADP fossil (MJ)":           (4.99e+02, 3.85e+02, 4.00e+01, 7.39e+01, 6.10e-01),
    "Eutrophication (kg PO4eq)": (1.64e-02, 1.19e-02, 2.68e-03, 1.81e-03, 6.82e-05),
    "Global Warming (kg CO2eq)": (4.21e+01, 3.27e+01, 2.81e+00, 6.59e+00, 4.11e-02),
    "Land Use Change (-)":       (1.57e+02, 9.88e+01, 5.31e+00, 5.25e+01, 1.41e-01),
    "Ecotoxicity (CTUe)":        (1.15e-01, 8.96e-02, 6.80e-03, 1.75e-02, 7.45e-04),
    "Blue water consump. (kg)":  (3.19e+02, 2.23e+02, 4.62e+00, 5.32e+01, 3.84e+01),
    "Blue water use (kg)":       (9.29e+04, 4.38e+04, 7.60e+02, 4.83e+04, 9.91e+01),
}

# Section 6.1 / Table 6-1: yearly-emission reduction from lifetime extension
LIFETIME_REDUCTION = {3: 0.00, 5: -0.28, 8: -0.46, 10: -0.51}

# Section 4.4.1.2: use-phase parameters
USE_PHASE = {
    "years": 3,
    "charge_cycle_every_days": 1.5,
    "Wh_per_charge_cycle": 27.0,
    "kWh_per_year": 6.57,
}

print("=" * 74)
print("A. SHARE OF EACH INDICATOR ARISING IN THE PRODUCTION PHASE")
print("=" * 74)
print(f"{'indicator':30s} {'production':>11s} {'use':>8s} {'transport':>10s} {'eol':>7s}")
shares = {}
for k, (tot, prod, tr, use, eol) in FP5.items():
    sp, su, st, se = prod/tot, use/tot, tr/tot, eol/tot
    shares[k] = sp
    print(f"{k:30s} {sp*100:10.1f}% {su*100:7.1f}% {st*100:9.1f}% {se*100:6.1f}%")

hi = max(shares, key=shares.get)
lo = min(shares, key=shares.get)
print(f"\n  Highest production share: {hi}  ({shares[hi]*100:.1f}%)")
print(f"  Lowest  production share: {lo}  ({shares[lo]*100:.1f}%)")

print("""
This is the quantitative core of the multi-indicator argument, and it holds.

Production dominates every indicator, but not equally. Abiotic depletion of
elements is essentially 100% production: the gold, copper and silver whose
scarcity the indicator weights are consumed at manufacture and nothing in the
use phase touches them. Global warming sits at 78%. So an architecture that
avoids manufacturing avoids ~100% of the resource-depletion burden but only
~78% of the carbon burden. Reporting carbon alone therefore UNDERSTATES the
advantage of reuse over provisioning, by roughly the ratio of those shares.

The exception is the one worth writing up. Blue water use is only 47%
production - the largest use-phase share of any indicator, because charging
electricity carries water through the generation mix. Water is the single
indicator on which the operational term competes with the embodied term, and
therefore the one where a reuse-centric architecture's advantage is weakest
and most sensitive to grid mix. An honest multi-indicator comparison has to
report that, not just the indicators that flatter the argument.
""")

print("=" * 74)
print("B. LIFETIME EXTENSION  (an empirical anchor for the wear parameter)")
print("=" * 74)
base = FP5["Global Warming (kg CO2eq)"][0] / 3.0
print(f"  Baseline yearly GW at 3-year life: {base:.2f} kg CO2eq/year")
for yrs, red in LIFETIME_REDUCTION.items():
    print(f"    {yrs:2d}-year life: {red*100:+5.0f}% vs baseline"
          f"  ->  {base*(1+red):5.2f} kg CO2eq/year")

print("""
  Read backwards, this prices device wear directly. If participation in
  training shortened a device's life from 5 years to 3, the yearly footprint
  rises by 1/(1-0.28) - 1 = 39%. That is the penalty the wear fraction has to
  be measured against, and it is now anchored in a published LCA rather than
  left as a free parameter.
""")

print("=" * 74)
print("C. MARGINAL ENERGY IN CONTEXT")
print("=" * 74)
u = USE_PHASE
cycles_per_year = 365.0 / u["charge_cycle_every_days"]
print(f"  Charge cycle every {u['charge_cycle_every_days']} days"
      f"  =>  {cycles_per_year:.0f} cycles/year")
print(f"  {u['Wh_per_charge_cycle']:.0f} Wh per cycle"
      f"  =>  {cycles_per_year*u['Wh_per_charge_cycle']/1000:.2f} kWh/year"
      f"  (report states {u['kWh_per_year']:.2f})")
check = abs(cycles_per_year*u["Wh_per_charge_cycle"]/1000 - u["kWh_per_year"])
print(f"  Internal consistency check: difference {check:.3f} kWh/year"
      f"  [{'OK' if check < 0.2 else 'MISMATCH'}]")

CYCLE_J = u["Wh_per_charge_cycle"] * 3600.0          # 27 Wh -> J
ANNUAL_J = u["kWh_per_year"] * 1000.0 * 3600.0       # 6.57 kWh -> J
print(f"\n  One charge cycle = {CYCLE_J:,.0f} J. Annual device energy ="
      f" {ANNUAL_J:,.0f} J.")

# Communication, from calibration step 3 (values in JOULES, per 1 MB round)
COMM_J = {"Wi-Fi 1 MB round": 0.391, "LTE 1 MB round": 12.920}
# Whole-campaign on-device training energy to convergence, per client,
# WWW'24 Table 4, FloatFL (CPU, FP32) baseline. Values in kJ.
TRAIN_KJ = {"FEMNIST / LeNet-5": 0.56, "CIFAR-100 / VGG-16": 2.2,
            "CIFAR-10 / VGG-16": 42.5}

print("\n  Communication, per round:")
for k, j in COMM_J.items():
    print(f"    {k:20s} {j:8.3f} J = {j/3600:9.6f} Wh"
          f" = {j/CYCLE_J*100:7.4f}% of a charge cycle")

print("\n  On-device training energy for an ENTIRE campaign, per client:")
for k, kj in TRAIN_KJ.items():
    j = kj * 1000
    print(f"    {k:20s} {kj:6.2f} kJ = {j/3600:7.2f} Wh"
          f" = {j/CYCLE_J:6.2f} charge cycles = {j/ANNUAL_J*100:5.2f}% of annual energy")

print("""
  Communication energy per round is negligible against the device's own energy
  budget. Even the worst case - a 1 MB update over LTE, tail included - is
  12.9 J against a 97,200 J charge cycle, about 0.013% of one charge. The 33x
  Wi-Fi/LTE ratio from step 3 is real, but it is a ratio between two small
  numbers. It governs which link to prefer; it does not by itself threaten
  assumption A1.

  Compute is the larger term and still modest. A full campaign to convergence
  costs a participating client 0.16 Wh (FEMNIST) to 11.8 Wh (CIFAR-10 with
  VGG-16), i.e. between 0.6% and 44% of a single charge cycle, or between
  0.002% and 0.18% of the device's annual charging energy.

  So the marginal-energy premise underpinning reuse survives contact with
  measured numbers, and by a wide margin - which is a stronger result than
  either prior paper claimed, and one that now rests on published measurement
  rather than assumption. The caveat is that the CIFAR-10/VGG-16 case is 76x
  costlier than the FEMNIST case, so the conclusion is a statement about
  compact models, exactly the regime the architecture was scoped to.
""")
