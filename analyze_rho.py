"""
FMCL Paper 3 - full trace analysis. Run this once on the whole file.

Usage:   python analyze_rho.py state_traces.json

Pure standard library. No pip install needed. Prints the pairwise
device-availability correlation (rho-bar) and its scaling behaviour with
population size, computed from a real device-state trace.
"""
import sys
import re
import json
import math
import statistics as st
from datetime import datetime, timedelta

LINE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\s*\t(.+)$")
SLOT_SECONDS = 1800          # half-hourly, matches the UK grid data resolution
N_SLOTS = 336                # one week


def parse_messages(messages):
    for line in messages.split("\n"):
        line = line.strip()
        if not line:
            continue
        m = LINE_RE.match(line)
        if not m:
            continue
        ts_str, ev = m.groups()
        try:
            ts = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
        yield ts, ev.strip()


def availability_vector(messages, window_start, n_slots=N_SLOTS,
                        slot_seconds=SLOT_SECONDS):
    """0/1 list: available = screen off AND charging AND wifi, per half-hour."""
    events = list(parse_messages(messages))
    if not events:
        return None
    vec = [0] * n_slots
    screen_on, charging, network = None, None, None
    idx = 0
    for s in range(n_slots):
        slot_end = window_start + timedelta(seconds=(s + 1) * slot_seconds)
        while idx < len(events) and events[idx][0] <= slot_end:
            _, ev = events[idx]
            if ev == "screen_on":
                screen_on = True
            elif ev == "screen_off":
                screen_on = False
            elif ev == "battery_charged_on":
                charging = True
            elif ev == "battery_charged_off":
                charging = False
            elif ev in ("wifi", "2G", "3G", "4G", "5G", "Unknown"):
                network = ev
            idx += 1
        vec[s] = 1 if (screen_on is False and charging is True and network == "wifi") else 0
    return vec


def rho_bar(vectors):
    """
    Average pairwise correlation across devices with nonzero variance.
    Pure-Python O(n^2 * slots) — fine up to a few thousand devices; for larger
    N this should be rewritten with numpy, flagged below if N is large.
    """
    usable = [v for v in vectors if v is not None and len(set(v)) > 1]
    n = len(usable)
    if n < 2:
        return float("nan"), n
    means = [st.mean(v) for v in usable]
    sds = [st.pstdev(v) for v in usable]
    T = len(usable[0])

    total, count = 0.0, 0
    for i in range(n):
        for j in range(i + 1, n):
            cov = sum((usable[i][t] - means[i]) * (usable[j][t] - means[j])
                      for t in range(T)) / T
            denom = sds[i] * sds[j]
            if denom > 0:
                total += cov / denom
                count += 1
    return (total / count if count else float("nan")), n


def main(path):
    print(f"Loading {path} ...")
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    device_ids = list(raw.keys())
    print(f"Devices in file: {len(device_ids)}")

    # Find the global earliest timestamp to anchor a common week-long window,
    # so every device is compared on the same clock, and devices with no data
    # in that window correctly show as unavailable throughout rather than
    # being silently excluded.
    print("Scanning for the collection window (this reads every device once)...")
    earliest = None
    n_scanned = 0
    for did in device_ids:
        msgs = raw[did].get("messages", "")
        first_line = msgs.split("\n", 1)[0] if msgs else ""
        m = LINE_RE.match(first_line.strip())
        if m:
            ts = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
            if earliest is None or ts < earliest:
                earliest = ts
        n_scanned += 1
        if n_scanned % 200 == 0:
            print(f"  scanned {n_scanned}/{len(device_ids)}")

    window_start = earliest.replace(minute=0, second=0, microsecond=0)
    window_end = window_start + timedelta(seconds=N_SLOTS * SLOT_SECONDS)
    print(f"\nCollection window: {window_start} to {window_end}"
          f"  ({N_SLOTS} half-hour slots)\n")

    print("Building availability vectors for every device (this is the slow step)...")
    vectors = {}
    for k, did in enumerate(device_ids):
        msgs = raw[did].get("messages", "")
        vectors[did] = availability_vector(msgs, window_start)
        if (k + 1) % 100 == 0:
            print(f"  {k+1}/{len(device_ids)}")

    valid = {k: v for k, v in vectors.items() if v is not None}
    print(f"\nDevices with parseable data in this window: {len(valid)}")

    availability_rate = [sum(v) / len(v) for v in valid.values()]
    print(f"Per-device availability rate: mean {st.mean(availability_rate)*100:.2f}%"
          f"  median {st.median(availability_rate)*100:.2f}%"
          f"  min {min(availability_rate)*100:.2f}%"
          f"  max {max(availability_rate)*100:.2f}%")

    # Aggregate diurnal pattern: fraction of devices available in each slot,
    # averaged over the week's days - this is the check for a shared rhythm.
    print("\nDiurnal pattern (fraction of devices available, by hour of day, "
          "averaged over the week):")
    hourly = [[] for _ in range(24)]
    for v in valid.values():
        for s, val in enumerate(v):
            hour = (s // 2) % 24
            hourly[hour].append(val)
    for h in range(0, 24, 2):
        frac = st.mean(hourly[h]) if hourly[h] else 0.0
        bar = "#" * int(frac * 60)
        print(f"  {h:02d}:00  {frac*100:5.1f}%  {bar}")

    print("\n" + "=" * 74)
    print("RHO-BAR AT SEVERAL POPULATION SIZES")
    print("=" * 74)
    import random
    rng = random.Random(2026)
    all_vecs = list(valid.values())
    n_total = len(all_vecs)
    if n_total > 3000:
        print(f"  WARNING: {n_total} devices. The pure-Python pairwise estimator")
        print(f"  is O(n^2); this may take a long time. Consider capping N below")
        print(f"  or reporting only the smaller-N points quickly, then let the")
        print(f"  full-population point run in the background.\n")

    print("  NOTE ON TERMINOLOGY: N below is the number of devices SAMPLED from")
    print("  the fleet. k ('usable') is the number of those that show ANY")
    print("  availability at all in the observed window - i.e. devices that")
    print("  could ever be selected into a round. Devices with zero variance")
    print("  (never available) cannot participate under any policy, so k, not")
    print("  N, is the population the variance-inflation formula should use.\n")
    sizes = [s for s in (50, 100, 200, 500, 1000, 2000) if s <= n_total]
    sizes.append(n_total)
    results = []
    for n in sorted(set(sizes)):
        sample = rng.sample(all_vecs, n) if n < n_total else all_vecs
        r, k = rho_bar(sample)
        results.append((n, r, k))
        infl_k = 1 + (k - 1) * r if not math.isnan(r) else float("nan")
        pct_eligible = k / n * 100 if n else float("nan")
        print(f"  N={n:5d}  usable/eligible k={k:5d} ({pct_eligible:5.1f}% of N)"
              f"   rho-bar = {r:+.5f}   inflation 1+(k-1)*rho = {infl_k:8.1f}")

    print("\n  BOOTSTRAP 95% CI for rho-bar (resample devices with replacement,")
    print("  recompute rho-bar, capped for runtime -- the pairwise estimator is")
    print("  O(devices^2), so this uses a bounded subsample and fewer replicates")
    print("  than a full bootstrap would ideally use):")
    BOOT_CAP = 400
    N_REPLICATES = 25
    base_pool = all_vecs if n_total <= BOOT_CAP else rng.sample(all_vecs, BOOT_CAP)
    print(f"    subsample size {len(base_pool)}, {N_REPLICATES} replicates")
    import time as _time
    t_start = _time.time()
    boot_vals = []
    for b in range(N_REPLICATES):
        resampled = [rng.choice(base_pool) for _ in range(len(base_pool))]
        rb, _ = rho_bar(resampled)
        if not math.isnan(rb):
            boot_vals.append(rb)
        elapsed = _time.time() - t_start
        print(f"    replicate {b+1}/{N_REPLICATES}  ({elapsed:.1f}s elapsed)")
    if len(boot_vals) >= 20:
        boot_vals.sort()
        lo = boot_vals[int(0.025 * len(boot_vals))]
        hi = boot_vals[int(0.975 * len(boot_vals))]
        print(f"    rho-bar = {st.mean(boot_vals):.4f}  95% CI [{lo:.4f}, {hi:.4f}]"
              f"  (n={len(boot_vals)} valid replicates)")
    else:
        print(f"    Only {len(boot_vals)} valid replicates - too few for a CI.")

    print("\n  Scaling exponent (log|rho-bar| vs log N), the O(1/N) test:")
    xs = [math.log(n) for n, r, k in results if not math.isnan(r) and r != 0]
    ys = [math.log(abs(r)) for n, r, k in results if not math.isnan(r) and r != 0]
    if len(xs) < 3:
        print(f"    Only {len(xs)} usable (N, rho-bar) points with the sizes tried.")
        print("    A slope through 2 points fits exactly and its standard error is")
        print("    meaningless (reads as 0). Re-run with more size points below the")
        print("    total device count (e.g. add sizes 20, 35 if the file has few")
        print("    devices) before trusting any exponent estimate.")
    elif len(xs) >= 3:
        n_pts = len(xs)
        mx, my = st.mean(xs), st.mean(ys)
        cov = sum((xs[i]-mx)*(ys[i]-my) for i in range(n_pts))
        varx = sum((x-mx)**2 for x in xs)
        slope = cov / varx if varx > 0 else float("nan")
        resid = [ys[i] - (slope*(xs[i]-mx)+my) for i in range(n_pts)]
        se = math.sqrt(sum(r**2 for r in resid) / max(n_pts-2,1) / max(varx,1e-12))
        print(f"    exponent = {slope:+.3f} +/- {se:.3f}"
              f"   (target -1.000 for O(1/N) decay)")
        if n_pts < 5:
            print(f"    NOTE: fitted on only {n_pts} points; treat the +/- as")
            print("    indicative, not a reliable confidence interval.")
        if slope > -0.3:
            print("    Exponent near 0: rho-bar is NOT decaying with fleet size.")
            print("    This means enlarging the device population does not reduce")
            print("    the aggregation variance penalty the way independent-")
            print("    sampling theory would predict. This is the headline")
            print("    empirical finding of Section 'What the traces show'.")
        elif -0.7 >= slope >= -1.4:
            print("    Exponent near -1: rho-bar decays close to O(1/N), the")
            print("    regime where enlarging the fleet continues to help.")
        elif slope < -1.4:
            print("    Exponent STEEPER than -1: rho-bar decays faster than")
            print("    O(1/N). Enlarging the fleet helps MORE than independent-")
            print("    sampling theory predicts - an unusual result worth checking")
            print("    against the raw per-size rho-bar values above before")
            print("    reporting, since it may reflect too few devices per size")
            print("    rather than a real effect.")
        else:
            print("    Intermediate decay (between 0 and -1) - report as-is with CI.")
    else:
        print("    Not enough nonzero points to fit.")

    print("\nDone. Please paste this entire output back.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python analyze_rho.py state_traces.json")
        sys.exit(1)
    main(sys.argv[1])
