"""
Radio energy of one model transfer over Wi-Fi and LTE (paper Table 2 and Section IV-C).

Radio parameters: M. A. Hoque et al., "Saving energy in mobile devices for on-demand multimedia
streaming: A cross-layer approach", ACM Trans. Multimedia Comput. Commun. Appl. 10(3), 2014
(LTE without discontinuous reception); Wi-Fi burst rate and tail as in L. Sun et al., ICDCS 2014.

    python analyse_comms.py
"""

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

def tail_J(link):
    return RADIO[link]["tail_power_mW"] / 1000.0 * RADIO[link]["tail_timer_s"]


def round_J(link, payload_MB):
    """One transfer of the payload followed by one radio tail."""
    seconds = payload_MB * 8e6 / (RADIO[link]["burst_rate_Mbps"] * 1e6)
    return RADIO[link]["transfer_power_mW"] / 1000.0 * seconds + tail_J(link)


per_bit = {k: v["transfer_power_mW"] / v["burst_rate_Mbps"] for k, v in RADIO.items()}
print(f"LTE/Wi-Fi ratio, transfer energy per bit: {per_bit['LTE'] / per_bit['WiFi']:.1f}")
print(f"LTE/Wi-Fi ratio, tail energy:             {tail_J('LTE') / tail_J('WiFi'):.0f}")
print(f"{'payload (MB)':>12s} {'Wi-Fi (J)':>10s} {'LTE (J)':>9s} {'ratio':>7s} {'LTE tail share':>15s}")
for mb in (0.1, 1.0, 15.0, 50.0):
    w, l = round_J("WiFi", mb), round_J("LTE", mb)
    print(f"{mb:12.1f} {w:10.3f} {l:9.2f} {l / w:7.1f} {100 * tail_J('LTE') / l:14.1f}%")
