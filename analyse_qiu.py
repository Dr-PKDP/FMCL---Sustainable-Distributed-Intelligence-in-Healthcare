"""
Calibration step 2 — independent cross-check.

Source: Qiu et al., "A First Look into the Carbon Footprint of Federated
Learning", JMLR 24 (2023), Table 1 and Section 4.1.
Measurement method stated by the authors: NVIDIA tegrastats on Jetson TX2 and
Xavier NX; nvidia-smi + psutil for the V100 server. Idle power measured
separately and reported in Section 4.1.

Question: step 1 (WWW'24, phone CPU/DSP) suggested average active power is
roughly stable within a hardware configuration across models (1.29-1.52x).
Does that hold on independent hardware measured by a different group with a
different instrument?
"""

# Table 1, "Power Usage (W)" column, FL rows only. Server rows kept separate.
# {workload: {device: active_power_W}}
QIU_ACTIVE = {
    "CIFAR10 / ResNet-18":       {"TX2": 4.7, "NX": 6.3},
    "ImageNet / ResNet-18":      {"TX2": 6.5, "NX": 9.7},
    "FEMNIST / shallow CNN":     {"TX2": 2.4, "NX": 2.7},
    "SpeechCmd / 4-layer LSTM":  {"TX2": 5.7, "NX": 7.9},
    "CV Italian / CNN-LSTM-DNN": {"TX2": 6.7, "NX": 9.8},
}

# Section 4.1: "we also measure the idle power consumption for both devices,
# which was recorded as 1.35W and 2.25W for TX2 and NX respectively."
QIU_IDLE = {"TX2": 1.35, "NX": 2.25}

# Centralized server rows, Table 1, reported as GPU+CPU
QIU_SERVER = {
    "CIFAR10":    (160, 42),
    "ImageNet":   (220, 84),
    "FEMNIST":    (96, 20),
    "SpeechCmd":  (68, 56),
    "CV Italian": (170, 48),
}

# Findings carried forward from step 1 (WWW'24, Xiaomi 10 / Redmi / Xiaomi 11 Pro)
WWW24_SPREAD = {
    "CPU_FP32 (training, 2 models)": 1.29,
    "CPU_INT8 (training, 2 models)": 1.33,
    "DSP_INT8 (training, 2 models)": 1.52,
    "CPU_FP32 (inference, 5 models)": 1.36,
    "CPU_INT8 (inference, 5 models)": 1.19,
    "DSP_INT8 (inference, 5 models)": 2.31,
}


def spread(v):
    return max(v) / min(v)


print("=" * 76)
print("A. ACTIVE POWER ACROSS WORKLOADS, SAME DEVICE (Qiu et al., Table 1)")
print("=" * 76)
print(f"{'workload':30s} {'TX2 (W)':>9s} {'NX (W)':>9s}")
for wl, d in QIU_ACTIVE.items():
    print(f"{wl:30s} {d['TX2']:9.2f} {d['NX']:9.2f}")

for dev in ("TX2", "NX"):
    vals = [d[dev] for d in QIU_ACTIVE.values()]
    print(f"\n  {dev}: min={min(vals):.2f} W  max={max(vals):.2f} W  "
          f"spread={spread(vals):.2f}x")

print()
print("=" * 76)
print("B. MARGINAL POWER OVER IDLE  (this is the quantity the accounting uses)")
print("=" * 76)
print(f"{'workload':30s} {'TX2 dP (W)':>12s} {'NX dP (W)':>12s}")
marg = {"TX2": [], "NX": []}
for wl, d in QIU_ACTIVE.items():
    row = []
    for dev in ("TX2", "NX"):
        dp = d[dev] - QIU_IDLE[dev]
        marg[dev].append(dp)
        row.append(dp)
    print(f"{wl:30s} {row[0]:12.2f} {row[1]:12.2f}")

for dev in ("TX2", "NX"):
    v = marg[dev]
    print(f"\n  {dev}: idle={QIU_IDLE[dev]:.2f} W  marginal min={min(v):.2f} W  "
          f"max={max(v):.2f} W  spread={spread(v):.2f}x")

print()
print("=" * 76)
print("C. IDLE AS A FRACTION OF ACTIVE  (bears on assumption A1, marginal energy)")
print("=" * 76)
for dev in ("TX2", "NX"):
    fracs = [QIU_IDLE[dev] / d[dev] for d in QIU_ACTIVE.values()]
    print(f"  {dev}: idle is {min(fracs)*100:4.1f}% to {max(fracs)*100:4.1f}% "
          f"of active power depending on workload")

print()
print("=" * 76)
print("D. RECONCILIATION WITH STEP 1")
print("=" * 76)
print("  Power spread across models, WWW'24 phone hardware:")
for k, v in WWW24_SPREAD.items():
    print(f"    {k:34s} {v:.2f}x")
print("  Power spread across workloads, Qiu et al. edge-GPU hardware:")
for dev in ("TX2", "NX"):
    vals = [d[dev] for d in QIU_ACTIVE.values()]
    m = marg[dev]
    print(f"    {dev} active{'':<27s}{spread(vals):.2f}x")
    print(f"    {dev} marginal over idle{'':<14s}{spread(m):.2f}x")

print("""
Interpretation.

The two sources disagree, and the disagreement is explicable rather than
contradictory. The WWW'24 measurements are phone CPU and DSP, where every
workload tested saturates the same fixed-function units and average power sits
near a platform ceiling. The Qiu measurements are edge devices with a GPU,
where a shallow CNN leaves most of the device idle and a ResNet-18 on ImageNet
does not, so average power tracks utilisation.

Consequence for the coefficient library: a single scalar power figure per
device is not defensible across heterogeneous workloads, and neither is a
single joules-per-FLOP figure. Both are special cases of a two-term model

        E  =  alpha * W  +  beta * t

with W the arithmetic work and t the wall-clock duration: alpha carries the
dynamic switching energy that scales with work done, beta the static and
leakage draw that scales with time held busy. Constant power is the alpha->0
limit; constant J/FLOP is the beta->0 limit. Neither limit holds on the
measured data.

This also bears directly on prior work. The carbon model in Qiu et al. Eq. 1
uses a scalar e_client,i per client. Their own Table 1 shows that scalar moving
by 2.79x (TX2) and 3.63x (NX) across workloads. Any estimate built on a single
per-device power figure inherits that as unmodelled error.

Caveat on the marginal figures. Netting out idle gives spreads of 5.10x (TX2)
and 16.78x (NX), but the NX figure is driven by a single small denominator:
FEMNIST active power on NX is 2.70 W against an idle of 2.25 W, so the marginal
term is 0.45 W and any measurement error in either number is amplified. The
active-power spreads of 2.79x and 3.63x do not involve differencing two close
quantities and are the robust statement. The marginal spreads are reported
because the accounting uses marginal energy, but the NX value should be treated
as a lower bound on precision rather than a point estimate.

That FEMNIST case is independently informative: a workload light enough to
leave a device almost at idle has almost no marginal cost, which is the
favourable end of the reuse argument, and it is measured rather than assumed.
""")
