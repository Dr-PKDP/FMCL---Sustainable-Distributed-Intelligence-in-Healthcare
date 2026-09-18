"""
Calibration step 3 — communication energy.

The gap being closed: the literature commonly assumes cellular costs "5-10x"
more energy per bit than Wi-Fi, citing no measurement. That assumption is
load-bearing for the whole reuse argument, because Wi-Fi-conditional
scheduling is the main mitigation offered whenever communication dominates.

Sources, both read in full or from their reported parameter tables:

[A] Y. Xiao et al. / cross-layer streaming study, arXiv:1403.3710.
    Measured on an HTC Velocity LTE handset. Reports transfer power at burst
    rate, tail power, and inactivity timers for Wi-Fi and LTE separately.
    Stated explicitly as LTE WITHOUT DRX.

[B] Sun et al., "Modeling WiFi Active Power/Energy Consumption in
    Smartphones", ICDCS 2014. ~6,000 measurements, throughput 0.12-44 Mbps.
    Reports the empirical distribution of Wi-Fi energy per bit.

[C] Balasubramanian et al., "Energy Consumption in Mobile Phones: A
    Measurement Study and Implications for Network Applications", IMC 2009.
    The TailEnder paper. Establishes that tail energy exceeds 55% of total
    transfer energy, and that upload costs more than download.

[D] CACM 2024, smartphone-vs-cloud ML. Uses a single 130 nJ/bit figure.
"""

# --- [A] measured radio parameters, HTC Velocity LTE ------------------------
RADIO = {
    "WiFi": {
        "transfer_power_mW": 760.0,     # delta P_rx at burst rate
        "burst_rate_Mbps":    20.0,
        "tail_power_mW":      435.0,
        "tail_timer_s":         0.2,    # Wi-Fi PSM timer
    },
    "LTE": {
        "transfer_power_mW": 1520.0,
        "burst_rate_Mbps":    16.0,
        "tail_power_mW":     1216.0,
        "tail_timer_s":        10.0,    # LTE inactivity timer, no DRX
    },
}

# --- [B] measured Wi-Fi energy-per-bit distribution -------------------------
WIFI_EPB_nJ = {"min": 13.97, "median": 60.15, "max": 1902.11,
               "throughput_range_Mbps": (0.12, 44.0), "n_measurements": 6000}

CACM_EPB_nJ = 130.0   # [D], single point estimate


def epb_nJ(link):
    """Transfer-only energy per bit, from power and burst rate."""
    p_W = RADIO[link]["transfer_power_mW"] / 1000.0
    r_bps = RADIO[link]["burst_rate_Mbps"] * 1e6
    return (p_W / r_bps) * 1e9


def tail_energy_J(link):
    return (RADIO[link]["tail_power_mW"] / 1000.0) * RADIO[link]["tail_timer_s"]


def round_energy_J(link, payload_MB):
    """Energy for one FL round's upload: transfer + one tail."""
    bits = payload_MB * 8e6
    t_s = bits / (RADIO[link]["burst_rate_Mbps"] * 1e6)
    transfer = (RADIO[link]["transfer_power_mW"] / 1000.0) * t_s
    return transfer + tail_energy_J(link), transfer, tail_energy_J(link)


print("=" * 76)
print("A. TRANSFER-ONLY ENERGY PER BIT")
print("=" * 76)
for link in ("WiFi", "LTE"):
    print(f"  {link:5s} {epb_nJ(link):8.2f} nJ/bit "
          f"({RADIO[link]['transfer_power_mW']:.0f} mW at "
          f"{RADIO[link]['burst_rate_Mbps']:.0f} Mbps)")
print(f"\n  LTE / WiFi transfer-only ratio = {epb_nJ('LTE')/epb_nJ('WiFi'):.2f}x")
print("  -> On transfer energy alone the cellular penalty is only ~2.5x,")
print("     BELOW the 5-10x commonly assumed in the literature.")

print()
print("=" * 76)
print("B. TAIL ENERGY  (paid once per transmission burst, not per bit)")
print("=" * 76)
for link in ("WiFi", "LTE"):
    print(f"  {link:5s} tail = {RADIO[link]['tail_power_mW']:.0f} mW x "
          f"{RADIO[link]['tail_timer_s']:.1f} s = {tail_energy_J(link)*1000:9.1f} mJ")
print(f"\n  LTE / WiFi tail-energy ratio = "
      f"{tail_energy_J('LTE')/tail_energy_J('WiFi'):.1f}x")

print()
print("=" * 76)
print("C. WHAT AN ACTUAL FL ROUND COSTS  (transfer + one tail)")
print("=" * 76)
print(f"{'payload':>10s} {'WiFi (J)':>10s} {'LTE (J)':>10s} {'ratio':>8s}"
      f"   {'LTE tail share':>15s}")
for mb in (0.1, 0.5, 1.0, 5.0, 15.0, 50.0):
    w, wt, wtl = round_energy_J("WiFi", mb)
    l, lt, ltl = round_energy_J("LTE", mb)
    print(f"{mb:9.1f}M {w:10.3f} {l:10.3f} {l/w:8.1f}x   {ltl/l*100:14.1f}%")

print("""
The ratio is payload-dependent, and strongly so. For the small compressed
updates FMCL actually sends, the LTE penalty is far larger than the 5-10x
assumed, because the 10 s LTE inactivity tail is charged in full against a
transfer lasting a fraction of a second. The penalty falls toward the ~2.5x
transfer-only ratio only for payloads large enough to amortise the tail.

Two consequences, in opposite directions:

1. The commonly cited figure is CONSERVATIVE about the cellular penalty in
   the regime that matters most here (small compressed updates). The
   Wi-Fi-conditional scheduling argument is stronger than that figure
   suggests, not weaker.

2. But the same mechanism means the sensitivity to network conditions in the
   cellular-heavy regime is worse than a single ratio suggests, and
   "cellular costs 5-10x" should not appear as a constant. It is a
   function of payload size and of the tail timer.
""")

print("=" * 76)
print("D. RECONCILING THE ENERGY-PER-BIT FIGURES ACROSS SOURCES")
print("=" * 76)
print(f"  [A] Wi-Fi transfer-only, derived      {epb_nJ('WiFi'):8.2f} nJ/bit")
print(f"  [B] Wi-Fi measured median (n~6000)    {WIFI_EPB_nJ['median']:8.2f} nJ/bit")
print(f"  [B] Wi-Fi measured min                {WIFI_EPB_nJ['min']:8.2f} nJ/bit")
print(f"  [B] Wi-Fi measured max                {WIFI_EPB_nJ['max']:8.2f} nJ/bit")
print(f"  [D] CACM single point estimate        {CACM_EPB_nJ:8.2f} nJ/bit")
print(f"\n  [B] spans {WIFI_EPB_nJ['max']/WIFI_EPB_nJ['min']:.0f}x across the "
      f"{WIFI_EPB_nJ['throughput_range_Mbps'][0]}-"
      f"{WIFI_EPB_nJ['throughput_range_Mbps'][1]} Mbps throughput range.")
print(f"  [A]-derived {epb_nJ('WiFi'):.1f} sits near the low end, as expected: it is")
print("  taken at the burst rate, i.e. best-case throughput.")
print(f"  [D]'s 130 nJ/bit sits between [B]'s median and its high tail.")
print("""
  So the three sources are consistent once throughput is accounted for, and
  the honest coefficient is a DISTRIBUTION, not a constant. Recommended for
  the Monte Carlo: Wi-Fi energy per bit lognormal-ish over roughly 14-1900
  nJ/bit with median 60, sampled jointly with the assumed link throughput.
  A fixed 130 nJ/bit, as in [D], is defensible as a central value but hides a
  two-orders-of-magnitude spread that Sobol analysis will almost certainly
  find to be one of the dominant inputs.
""")

print("=" * 76)
print("E. CAVEATS THAT MUST TRAVEL WITH THESE NUMBERS")
print("=" * 76)
print("""  1. [A] is explicitly LTE WITHOUT DRX. Discontinuous reception shortens the
     effective tail substantially on modern networks, so the tail-driven
     ratios above are an UPPER bound for contemporary LTE, and 5G NR's
     ultra-lean design reduces it further. The engine must expose the tail
     timer as a swept parameter rather than fixing it at 10 s.
  2. [A] is a single 2014-era handset. Radio efficiency has improved.
  3. [C] establishes that UPLOAD costs more than download; FL is
     upload-dominated, so using symmetric figures understates FMCL's cost.
     No verified asymmetry factor yet - this remains an open gap.
  4. None of these sources measures 5G. The cellular arm currently rests on
     LTE data only.""")
