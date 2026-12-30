"""
Spread of average training power across workloads on embedded GPU devices (paper Section IV-B).

Source: X. Qiu et al., "A first look into the carbon footprint of federated learning",
J. Mach. Learn. Res. 24, 2023, Table 1 (Jetson TX2 and Xavier NX, federated rows).

    python analyse_qiu.py
"""

QIU_ACTIVE = {
    "CIFAR10 / ResNet-18":       {"TX2": 4.7, "NX": 6.3},
    "ImageNet / ResNet-18":      {"TX2": 6.5, "NX": 9.7},
    "FEMNIST / shallow CNN":     {"TX2": 2.4, "NX": 2.7},
    "SpeechCmd / 4-layer LSTM":  {"TX2": 5.7, "NX": 7.9},
    "CV Italian / CNN-LSTM-DNN": {"TX2": 6.7, "NX": 9.8},
}

QIU_IDLE = {"TX2": 1.35, "NX": 2.25}


for device in ("TX2", "NX"):
    power = [row[device] for row in QIU_ACTIVE.values()]
    print(f"{device}: {min(power):.1f}-{max(power):.1f} W, spread {max(power) / min(power):.2f}x")
