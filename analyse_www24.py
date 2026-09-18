"""
Calibration step 1.

Source: Yuan et al., "Towards Energy-efficient Federated Learning via INT8-based
Training on Mobile DSPs", WWW'24. Tables 1-4.
Measurement method stated by the authors: Android vFS /sys/class/power_supply,
sampled every 100 ms, MNN on-device training engine.

Question this script answers:
  A coefficient library indexed by JOULES PER FLOP was initially proposed.
  Is J/FLOP actually stable across models on the same hardware?
  If not, what IS stable?

Nothing here is assumed. Every input is a number printed in the paper.
"""

# ---------------------------------------------------------------------------
# Table 2: measured per-batch TRAINING time (ms) and energy (J), Xiaomi 10, MNN
# columns: (batch_size, {config: (T_ms, E_J)})
# ---------------------------------------------------------------------------
TABLE2 = {
    "FEMNIST/LeNet-5": {
        "batch": 5,
        "CPU_FP32": (58.0, 0.30),
        "CPU_INT8": (30.0, 0.15),
        "DSP_INT8": (11.0, 0.02),
    },
    "CIFAR-10/VGG-16": {
        "batch": 64,
        "CPU_FP32": (2076.0, 13.6),
        "CPU_INT8": (1075.0, 6.9),
        "DSP_INT8": (397.0, 1.1),
    },
    "CIFAR-100/VGG-16": {
        "batch": 64,
        "CPU_FP32": (2096.0, 14.0),
        "CPU_INT8": (1080.0, 7.2),
        "DSP_INT8": (401.0, 1.1),
    },
}

# ---------------------------------------------------------------------------
# Table 3: same measurement, three device tiers, DSP INT8 only
# ---------------------------------------------------------------------------
TABLE3 = {
    "Redmi Note 9 (low)":  {"FEMNIST": (23.0, 0.03), "CIFAR-10": (810.0, 1.7), "CIFAR-100": (812.0, 1.7)},
    "Xiaomi 10 (medium)":  {"FEMNIST": (11.0, 0.02), "CIFAR-10": (397.0, 1.1), "CIFAR-100": (401.0, 1.1)},
    "Xiaomi 11 Pro (high)":{"FEMNIST": ( 8.0, 0.02), "CIFAR-10": (300.0, 1.0), "CIFAR-100": (309.0, 1.0)},
}

# ---------------------------------------------------------------------------
# Table 1: measured INFERENCE time/energy, Xiaomi 10, TensorFlow Lite.
# Independent of Table 2 (different engine), so it is a separate power check.
# ---------------------------------------------------------------------------
TABLE1 = {
    "MobileNet-V1":   {"CPU_FP32": (11.4, 88.2),  "CPU_INT8": (4.3, 22.7),  "DSP_INT8": (2.5, 5.4)},
    "MobileNet-V2":   {"CPU_FP32": (8.6, 64.8),   "CPU_INT8": (4.6, 22.9),  "DSP_INT8": (3.1, 5.4)},
    "ResNet-50":      {"CPU_FP32": (78.7, 597.6), "CPU_INT8": (27.8, 131.4),"DSP_INT8": (9.2, 28.8)},
    "Inception-V4":   {"CPU_FP32": (266.3, 1980.0),"CPU_INT8": (81.5, 399.6),"DSP_INT8": (17.2, 59.4)},
    "EfficientNet-V2":{"CPU_FP32": (33.0, 187.2), "CPU_INT8": (13.4, 59.4), "DSP_INT8": (8.44, 12.6)},
}


def spread(vals):
    return max(vals) / min(vals)


print("=" * 78)
print("A. IMPLIED AVERAGE ACTIVE POWER DURING TRAINING (Table 2, Xiaomi 10)")
print("=" * 78)
print(f"{'workload':22s} {'config':10s} {'T (ms)':>9s} {'E (J)':>8s} {'P = E/T (W)':>12s}")
by_config = {}
for wl, d in TABLE2.items():
    for cfg in ("CPU_FP32", "CPU_INT8", "DSP_INT8"):
        t_ms, e_j = d[cfg]
        p_w = e_j / (t_ms / 1000.0)
        by_config.setdefault(cfg, []).append(p_w)
        print(f"{wl:22s} {cfg:10s} {t_ms:9.1f} {e_j:8.3f} {p_w:12.2f}")

print()
print("Power stability WITHIN each hardware configuration, across models:")
for cfg, ps in by_config.items():
    print(f"  {cfg:10s} min={min(ps):5.2f} W  max={max(ps):5.2f} W  "
          f"mean={sum(ps)/len(ps):5.2f} W  spread={spread(ps):.2f}x")

print()
print("=" * 78)
print("B. CROSS-CHECK ON AN INDEPENDENT TABLE (Table 1, inference, TFLite)")
print("=" * 78)
by_config_inf = {}
print(f"{'model':18s} {'config':10s} {'T (ms)':>9s} {'E (mJ)':>9s} {'P (W)':>8s}")
for m, d in TABLE1.items():
    for cfg in ("CPU_FP32", "CPU_INT8", "DSP_INT8"):
        t_ms, e_mj = d[cfg]          # Table 1 energies are mJ-scale for inference
        p_w = (e_mj / 1000.0) / (t_ms / 1000.0)
        by_config_inf.setdefault(cfg, []).append(p_w)
        print(f"{m:18s} {cfg:10s} {t_ms:9.2f} {e_mj:9.1f} {p_w:8.2f}")

print()
print("Power stability WITHIN each configuration, across five models:")
for cfg, ps in by_config_inf.items():
    print(f"  {cfg:10s} min={min(ps):5.2f} W  max={max(ps):5.2f} W  "
          f"mean={sum(ps)/len(ps):5.2f} W  spread={spread(ps):.2f}x")

print()
print("=" * 78)
print("C. DEVICE-TIER SCALING (Table 3, DSP INT8)")
print("=" * 78)
print(f"{'device':24s} {'workload':12s} {'T (ms)':>9s} {'E (J)':>8s} {'P (W)':>8s}")
tier_power = {}
for dev, d in TABLE3.items():
    for wl, (t_ms, e_j) in d.items():
        p_w = e_j / (t_ms / 1000.0)
        tier_power.setdefault(dev, []).append(p_w)
        print(f"{dev:24s} {wl:12s} {t_ms:9.1f} {e_j:8.3f} {p_w:8.2f}")

print()
print("Per-tier mean active power and time/energy ratios vs the high tier:")
ref_dev = "Xiaomi 11 Pro (high)"
for dev, d in TABLE3.items():
    mp = sum(tier_power[dev]) / len(tier_power[dev])
    t_ratio = sum(d[w][0] for w in d) / sum(TABLE3[ref_dev][w][0] for w in d)
    e_ratio = sum(d[w][1] for w in d) / sum(TABLE3[ref_dev][w][1] for w in d)
    print(f"  {dev:24s} mean P={mp:5.2f} W   time x{t_ratio:4.2f}   energy x{e_ratio:4.2f}")

print()
print("=" * 78)
print("D. IS ENERGY PROPORTIONAL TO TIME? (the coefficient-form question)")
print("=" * 78)
import statistics as st

pairs = []
for wl, d in TABLE2.items():
    for cfg in ("CPU_FP32", "CPU_INT8", "DSP_INT8"):
        pairs.append(d[cfg])
for dev, d in TABLE3.items():
    for wl, tv in d.items():
        pairs.append(tv)

ts = [p[0] for p in pairs]
es = [p[1] for p in pairs]
n = len(ts)
mt, me = st.mean(ts), st.mean(es)
num = sum((ts[i] - mt) * (es[i] - me) for i in range(n))
den = (sum((t - mt) ** 2 for t in ts) * sum((e - me) ** 2 for e in es)) ** 0.5
r = num / den
# slope through origin (E = P_eff * t), least squares
slope = sum(ts[i] * es[i] for i in range(n)) / sum(t * t for t in ts)
resid = [es[i] - slope * ts[i] for i in range(n)]
ss_res = sum(x * x for x in resid)
ss_tot = sum(e * e for e in es)
print(f"n = {n} measured (time, energy) pairs pooled across models, configs, devices")
print(f"Pearson r(time, energy)          = {r:.4f}")
print(f"Through-origin slope             = {slope*1000:.2f} mW  (i.e. effective mean power)")
print(f"R^2 of E = P_eff * t (no intercept) = {1 - ss_res/ss_tot:.4f}")
print()
print("Note: pooling across CPU/DSP mixes two power regimes, so the pooled fit")
print("is a sanity check only, not the model we adopt. The per-configuration")
print("spreads in sections A-C are the operative numbers.")
