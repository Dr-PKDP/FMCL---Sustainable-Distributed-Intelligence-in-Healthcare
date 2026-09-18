"""
Calibration step 5 — server-side LCA.

Source: thinkstep AG (2019), Life Cycle Assessment of Dell R740, commissioned
by Dell. ISO 14040/14044, cradle-to-grave, critically reviewed by
Dr Colin Fitzpatrick (University of Limerick). CML 2001 (Jan 2016), IPCC AR5
GWP100. Functional unit: one R740 providing computing services for FOUR years.
Read in full.

Configuration: 2U 2-socket; 2x Intel Xeon Gold 6152 (140 W); 12x 32GB DIMM;
1x 400GB SSD; 8x 3.84TB SSD; 2x 1100W PSU. 29.47 kg including packaging.

This is, per Boavizta's survey of the field, the only true full LCA published
for server equipment, and the only one reporting impact categories beyond GWP.
It is therefore the counterpart to the Fairphone data on the provisioned side.
"""

# Table 4-1: whole-lifecycle impacts, both regional scenarios
R740_TOTALS = {
    #                                      EU        US
    "ADP fossil (MJ)":                  (9.66e4,  1.30e5),
    "Acidification (kg SO2 eq)":        (3.01e1,  3.88e1),
    "Eutrophication (kg PO4 eq)":       (2.43e0,  2.37e0),
    "Ozone depletion (kg R11 eq)":      (5.74e-8, 4.67e-8),
    "Photochem. ozone (kg C2H4 eq)":    (1.96e0,  2.43e0),
    "GWP100 (kg CO2 eq)":               (8.62e3,  1.08e4),
}

# Figures 4-1 / 4-2: GWP by life cycle stage, kg CO2e
R740_GWP_STAGES = {
    "EU": {"total": 8617, "manufacture": 4288, "transport_customer": 2,
           "use": 4525, "transport_eol": 1, "eol": -199},
    "US": {"total": 10794, "manufacture": 4320, "transport_customer": 5,
           "use": 6667, "transport_eol": 1, "eol": -199},
}

# Table 4-2: manufacturing GWP by component, kg CO2e
R740_COMPONENTS = {
    "3.84TB SSDs (x8)": 3373.5, "PWB Mixed (incl. 12x32GB RAM)": 591.8,
    "Mainboard (incl. 2 CPUs)": 175.3, "400GB SSD (x1)": 64.1,
    "Chassis": 34.1, "PSU (x2)": 31.3, "Fans (x6)": 11.1, "Packaging": 1.9,
}

# Table 3-10: measured power by load mode, light-medium workload, 4-year life
R740_POWER_W = {"100% load": 510, "50% load": 369, "10% load": 261, "idle": 201}
R740_HOURS_PER_DAY = {"100% load": 2.4, "50% load": 8.4, "10% load": 7.2, "idle": 6.0}
R740_ANNUAL_KWH = {"100% load": 447, "50% load": 1131, "10% load": 686, "idle": 440}

# What is commonly assumed in the literature, for comparison
LITERATURE_ASSUMED = {"range_kg": (200, 500), "midpoint_kg": 350,
                  "high_spec_kg": 800, "server_lifetime_yr": 5,
                  "idle_pct_of_peak_claim": (0.50, 0.70)}

print("=" * 78)
print("A. WHOLE-LIFECYCLE IMPACTS, ALL CATEGORIES (Table 4-1)")
print("=" * 78)
print(f"{'impact category':34s} {'EU':>12s} {'US':>12s}  {'US/EU':>6s}")
for k, (eu, us) in R740_TOTALS.items():
    print(f"{k:34s} {eu:12.3g} {us:12.3g}  {us/eu:6.2f}x")

print()
print("=" * 78)
print("B. GWP BY LIFE CYCLE STAGE, AND THE MANUFACTURING SHARE")
print("=" * 78)
for region, d in R740_GWP_STAGES.items():
    t = d["total"]
    print(f"\n  {region} scenario, total {t:,} kg CO2e over 4 years:")
    for stage in ("manufacture", "transport_customer", "use", "transport_eol", "eol"):
        print(f"    {stage:20s} {d[stage]:8,} kg  ({d[stage]/t*100:6.1f}%)")
    print(f"    -> manufacturing share {d['manufacture']/t*100:.1f}%")

print("""
  Note the asymmetry with the handset. For a smartphone, production is ~78% of
  lifetime GWP. For this server it is 50% (EU) or 40% (US), because a server
  draws power continuously for four years while a phone is charged every day
  and a half. In SHARE terms the server looks less manufacturing-dominated.
  In ABSOLUTE terms the comparison runs the other way, which is what matters
  for an architecture decision, and is quantified next.
""")

print("=" * 78)
print("C. THE CORRECTION THAT MATTERS: EMBODIED CARBON PER SERVER")
print("=" * 78)
eu_mfg = R740_GWP_STAGES["EU"]["manufacture"]
p1 = LITERATURE_ASSUMED
print(f"  Measured manufacturing GWP, as configured:        {eu_mfg:,.0f} kg CO2e")
print(f"  Commonly cited range:                            {p1['range_kg'][0]}-{p1['range_kg'][1]} kg")
print(f"  Commonly cited midpoint:      {p1['midpoint_kg']} kg")
print(f"  Commonly cited higher-specification figure:   {p1['high_spec_kg']} kg")
print(f"\n  Measured / assumed midpoint = {eu_mfg/p1['midpoint_kg']:.1f}x")
print(f"  Measured / assumed high-spec = {eu_mfg/p1['high_spec_kg']:.1f}x")

# A storage-light configuration, to test whether the gap is just the SSDs
ssd_heavy = R740_COMPONENTS["3.84TB SSDs (x8)"]
lean = sum(v for k, v in R740_COMPONENTS.items() if k != "3.84TB SSDs (x8)")
print(f"\n  The 8x 3.84TB SSDs alone account for {ssd_heavy:,.0f} kg"
      f" ({ssd_heavy/sum(R740_COMPONENTS.values())*100:.0f}% of part production).")
print(f"  A storage-light R740 without them would still carry {lean:,.0f} kg CO2e,")
print(f"  which is {lean/p1['midpoint_kg']:.1f}x the commonly cited midpoint assumption.")

print(f"""
  So the gap is not an artifact of an unusually storage-heavy configuration.
  Even stripped of its large SSDs this server carries roughly {lean/p1['midpoint_kg']:.0f}x the embodied
  carbon commonly assumed, and as configured roughly {eu_mfg/p1['midpoint_kg']:.0f}x.

  The direction of the error is worth stating plainly: The literature figure UNDERSTATES the
  embodied burden of the provisioned alternative, and therefore understated
  the advantage of reuse. Every crossover horizon computed from the 350 kg
  figure is too short. Recomputing them on measured values will move the
  verdict further toward reuse, not away from it.

  A caveat that must travel with this. The R740 is a 2-socket general-purpose
  rack server, not the compact edge node a clinical deployment would install.
  Using it as the edge-arm inventory risks overstating the edge burden in the
  opposite direction. The honest treatment is to carry BOTH the as-configured
  ({eu_mfg:,.0f} kg) and storage-light ({lean:,.0f} kg) figures as bounds, and to sweep
  between them, rather than substituting one point estimate for another.
""")

print("=" * 78)
print("D. ENERGY PROPORTIONALITY, MEASURED (Table 3-10)")
print("=" * 78)
peak = R740_POWER_W["100% load"]
print(f"{'load mode':12s} {'power (W)':>10s} {'% of peak':>10s} {'h/day':>7s} {'kWh/yr':>8s}")
for k in ("100% load", "50% load", "10% load", "idle"):
    print(f"{k:12s} {R740_POWER_W[k]:10d} {R740_POWER_W[k]/peak*100:9.1f}%"
          f" {R740_HOURS_PER_DAY[k]:7.1f} {R740_ANNUAL_KWH[k]:8d}")
total_kwh = sum(R740_ANNUAL_KWH.values())
print(f"\n  Total annual energy: {total_kwh:,} kWh/yr; over 4 years {total_kwh*4:,} kWh")
lo, hi = p1["idle_pct_of_peak_claim"]
idle_pct = R740_POWER_W["idle"]/peak
print(f"\n  The literature commonly claims servers at low utilisation still draw"
      f" {lo*100:.0f}-{hi*100:.0f}% of peak.")
print(f"  Measured true idle: {idle_pct*100:.1f}% of peak - BELOW that range.")
print(f"  Measured 10% load:  {R740_POWER_W['10% load']/peak*100:.1f}% of peak - inside it.")
print("""
  So the claim is right for 'lightly loaded' and wrong for 'idle'. The
  distinction matters because the edge arm's standing cost is charged at the
  idle figure. Using 50-70% where the measured value is 39% overstates the
  idle penalty, which cuts AGAINST reuse - the opposite direction to the
  embodied-carbon error above. The two corrections partly offset, which is
  precisely why both need to be measured rather than assumed.
""")

print("=" * 78)
print("E. WHERE THE EMBODIED CARBON SITS (Table 4-2, Figure 4-4)")
print("=" * 78)
tot_parts = sum(R740_COMPONENTS.values())
for k, v in sorted(R740_COMPONENTS.items(), key=lambda x: -x[1]):
    print(f"  {k:32s} {v:8.1f} kg  ({v/tot_parts*100:5.1f}%)")
print(f"  {'TOTAL part production':32s} {tot_parts:8.1f} kg")
print("""
  The report's own headline finding: 99% of part-production impact comes from
  components that are 30% of the mass. The chassis is 39% of mass and ~1% of
  impact. Embodied carbon tracks silicon area, not weight - which is why a
  mass-based proxy would be badly wrong, and why the SSD die/package ratio
  assumption alone moves total manufacturing impact by ~40%.

  That last figure is the honest uncertainty band on the server embodied term,
  stated by the LCA authors themselves, and it should be used as such in the
  Monte Carlo rather than inventing a distribution.
""")

print("=" * 78)
print("F. SERVER vs PHONE ON SHARED INDICATORS  (the architecture comparison)")
print("=" * 78)
# Fairphone 5 PRODUCTION-phase values (calibration step 4), per device
PHONE_PROD = {"GWP100 (kg CO2 eq)": 3.27e1,
              "ADP fossil (MJ)": 3.85e2,
              "Eutrophication (kg PO4 eq)": 1.19e-2}
# Server manufacturing-phase values. GWP from Fig 4-1 (EU).
# ADP fossil and EP manufacturing shares are read from Annex B as ~the same
# proportion as GWP; we therefore bound them rather than assert a point value.
SERVER_MFG_GWP = 4288.0
srv_mfg_share = SERVER_MFG_GWP / R740_GWP_STAGES["EU"]["total"]

print(f"  Server manufacturing share of lifecycle GWP: {srv_mfg_share*100:.1f}%")
print(f"  Applying that share to the other categories as an APPROXIMATION,")
print(f"  since Annex B gives them as figures rather than tabulated values.\n")
print(f"{'indicator':30s} {'server mfg':>12s} {'phone prod':>12s} {'ratio':>9s}")
for k, phone_v in PHONE_PROD.items():
    if k == "GWP100 (kg CO2 eq)":
        srv_v = SERVER_MFG_GWP
    else:
        srv_v = R740_TOTALS[k][0] * srv_mfg_share
    print(f"{k:30s} {srv_v:12.4g} {phone_v:12.4g} {srv_v/phone_v:8.0f}x")

r = SERVER_MFG_GWP / PHONE_PROD["GWP100 (kg CO2 eq)"]
print(f"""
  One provisioned server carries the embodied carbon of roughly {r:.0f} smartphones.

  That is the architecture comparison in a single number, and it is now
  measured on both sides rather than assumed on either. Under the reuse
  constraint the FMCL device tier contributes no new embodied carbon at all,
  so a dedicated-edge deployment of M servers starts the campaign {r:.0f}M
  phone-equivalents behind before a single round is trained.

  Two honest qualifications. The ADP-fossil and eutrophication rows apply the
  GWP manufacturing share to the whole-lifecycle totals, because Annex B of
  the Dell report presents those categories as figures rather than tables;
  they are approximations and are flagged as such in the coefficient library.
  And the phone here is a Fairphone, a repairability-optimised device whose
  production footprint may differ from a mainstream flagship.
""")
