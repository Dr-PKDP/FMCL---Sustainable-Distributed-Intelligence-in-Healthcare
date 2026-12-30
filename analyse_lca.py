"""
Share of each impact indicator that arises in smartphone production (paper Section IV-D).

Source: D. Sanchez, S.-J. Baur and L. Eguren, "Life cycle assessment of the Fairphone 5",
Fraunhofer IZM, 2024, Table 1-1 (three years of use, cradle to grave).
Columns: total, production, transport, use, end of life.

    python analyse_lca.py
"""

FP5 = {
    "ADP elements (kg Sb eq)":   (1.25e-03, 1.25e-03, 5.74e-07, 1.48e-06, 1.47e-07),
    "ADP fossil (MJ)":           (4.99e+02, 3.85e+02, 4.00e+01, 7.39e+01, 6.10e-01),
    "Eutrophication (kg PO4eq)": (1.64e-02, 1.19e-02, 2.68e-03, 1.81e-03, 6.82e-05),
    "Global Warming (kg CO2eq)": (4.21e+01, 3.27e+01, 2.81e+00, 6.59e+00, 4.11e-02),
    "Land Use Change (-)":       (1.57e+02, 9.88e+01, 5.31e+00, 5.25e+01, 1.41e-01),
    "Ecotoxicity (CTUe)":        (1.15e-01, 8.96e-02, 6.80e-03, 1.75e-02, 7.45e-04),
    "Blue water consump. (kg)":  (3.19e+02, 2.23e+02, 4.62e+00, 5.32e+01, 3.84e+01),
    "Blue water use (kg)":       (9.29e+04, 4.38e+04, 7.60e+02, 4.83e+04, 9.91e+01),
}


print(f"{'indicator':30s} {'production':>10s} {'share':>7s}")
for name, (total, production, *_) in FP5.items():
    print(f"{name:30s} {production:10.3g} {100 * production / total:6.1f}%")
