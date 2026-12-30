"""
Smartphone power stability across models and device-tier ratios (paper Section IV-B).

Source: J. Yuan et al., "Towards energy-efficient federated learning via INT8-based training on
mobile DSPs", ACM Web Conf. 2024, Tables 1-3. Table 2 gives per-batch training time (ms) and energy
(J) on a Xiaomi 10; Table 3 repeats it on three device tiers (DSP, INT8); Table 1 gives inference
time (ms) and energy (mJ).

    python analyse_www24.py
"""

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

TABLE3 = {
    "Redmi Note 9 (low)":  {"FEMNIST": (23.0, 0.03), "CIFAR-10": (810.0, 1.7), "CIFAR-100": (812.0, 1.7)},
    "Xiaomi 10 (medium)":  {"FEMNIST": (11.0, 0.02), "CIFAR-10": (397.0, 1.1), "CIFAR-100": (401.0, 1.1)},
    "Xiaomi 11 Pro (high)":{"FEMNIST": ( 8.0, 0.02), "CIFAR-10": (300.0, 1.0), "CIFAR-100": (309.0, 1.0)},
}

TABLE1 = {
    "MobileNet-V1":   {"CPU_FP32": (11.4, 88.2),  "CPU_INT8": (4.3, 22.7),  "DSP_INT8": (2.5, 5.4)},
    "MobileNet-V2":   {"CPU_FP32": (8.6, 64.8),   "CPU_INT8": (4.6, 22.9),  "DSP_INT8": (3.1, 5.4)},
    "ResNet-50":      {"CPU_FP32": (78.7, 597.6), "CPU_INT8": (27.8, 131.4),"DSP_INT8": (9.2, 28.8)},
    "Inception-V4":   {"CPU_FP32": (266.3, 1980.0),"CPU_INT8": (81.5, 399.6),"DSP_INT8": (17.2, 59.4)},
    "EfficientNet-V2":{"CPU_FP32": (33.0, 187.2), "CPU_INT8": (13.4, 59.4), "DSP_INT8": (8.44, 12.6)},
}


CONFIGS = ("CPU_FP32", "CPU_INT8", "DSP_INT8")

print("Average training power across models (spread = max / min)")
for cfg in CONFIGS:
    power = [row[cfg][1] / (row[cfg][0] / 1000.0) for row in TABLE2.values()]
    print(f"  {cfg}: {min(power):.2f}-{max(power):.2f} W, spread {max(power) / min(power):.2f}x")

print("Average inference power across models")
for cfg in CONFIGS:
    power = [row[cfg][1] / row[cfg][0] for row in TABLE1.values()]
    print(f"  {cfg}: {min(power):.2f}-{max(power):.2f} W, spread {max(power) / min(power):.2f}x")

print("Training time relative to the measured device (Xiaomi 10)")
reference = sum(t for t, _ in TABLE3["Xiaomi 10 (medium)"].values())
for device, rows in TABLE3.items():
    print(f"  {device}: {sum(t for t, _ in rows.values()) / reference:.2f}")
