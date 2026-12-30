"""
Server inventory: manufacturing impact, storage share, power by load and the ratio to one smartphone
(paper Tables 3 and Sections IV-D, VII-A and VII-B).

Source: thinkstep AG, "Life cycle assessment of Dell R740", 2019 (two-socket 2U server, four-year
functional unit, European scenario unless stated).

    python analyse_server_lca.py
"""

R740_TOTALS = {
    "ADP fossil (MJ)":                  (9.66e4,  1.30e5),
    "Acidification (kg SO2 eq)":        (3.01e1,  3.88e1),
    "Eutrophication (kg PO4 eq)":       (2.43e0,  2.37e0),
    "Ozone depletion (kg R11 eq)":      (5.74e-8, 4.67e-8),
    "Photochem. ozone (kg C2H4 eq)":    (1.96e0,  2.43e0),
    "GWP100 (kg CO2 eq)":               (8.62e3,  1.08e4),
}

R740_GWP_STAGES = {
    "EU": {"total": 8617, "manufacture": 4288, "transport_customer": 2,
           "use": 4525, "transport_eol": 1, "eol": -199},
    "US": {"total": 10794, "manufacture": 4320, "transport_customer": 5,
           "use": 6667, "transport_eol": 1, "eol": -199},
}

R740_COMPONENTS = {
    "3.84TB SSDs (x8)": 3373.5, "PWB Mixed (incl. 12x32GB RAM)": 591.8,
    "Mainboard (incl. 2 CPUs)": 175.3, "400GB SSD (x1)": 64.1,
    "Chassis": 34.1, "PSU (x2)": 31.3, "Fans (x6)": 11.1, "Packaging": 1.9,
}

R740_POWER_W = {"100% load": 510, "50% load": 369, "10% load": 261, "idle": 201}
R740_HOURS_PER_DAY = {"100% load": 2.4, "50% load": 8.4, "10% load": 7.2, "idle": 6.0}
R740_ANNUAL_KWH = {"100% load": 447, "50% load": 1131, "10% load": 686, "idle": 440}


manufacture = R740_GWP_STAGES["EU"]["manufacture"]
parts = sum(R740_COMPONENTS.values())
ssd = R740_COMPONENTS["3.84TB SSDs (x8)"]
print(f"Manufacturing GWP: {manufacture:,} kg CO2e, {manufacture / 350:.1f} times 350 kg")
print(f"Eight solid-state drives: {100 * ssd / parts:.0f}% of part production")
print(f"Without the drives: {parts - ssd:,.0f} kg CO2e")

peak = R740_POWER_W["100% load"]
for mode, watts in R740_POWER_W.items():
    print(f"{mode:10s} {watts:4d} W  {100 * watts / peak:5.1f}% of peak")

phone = {"GWP100 (kg CO2 eq)": 32.7, "ADP fossil (MJ)": 385.0, "Eutrophication (kg PO4 eq)": 0.0119}
share = manufacture / R740_GWP_STAGES["EU"]["total"]
print(f"{'indicator':28s} {'server':>10s} {'phone':>9s} {'ratio':>6s}")
for name, value in phone.items():
    server = manufacture if name.startswith("GWP") else R740_TOTALS[name][0] * share
    print(f"{name:28s} {server:10.4g} {value:9.4g} {server / value:5.0f}x")
