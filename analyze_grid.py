"""
Summary of the half-hourly grid carbon intensity series (paper Section VII-D).

Input: the JSON returned by the National Energy System Operator Carbon Intensity API for
2025-01-01T00:00Z to 2025-01-15T00:00Z, https://api.carbonintensity.org.uk/intensity/{from}/{to}

    python analyze_grid.py grid_uk.json
"""
import json
import statistics
import sys


def main(path):
    with open(path) as f:
        data = json.load(f)["data"]
    values = [x["intensity"]["actual"] for x in data if x["intensity"].get("actual") is not None]
    print(f"{len(values)} half-hourly readings")
    print(f"mean {statistics.mean(values):.1f}, range {min(values):.0f}-{max(values):.0f} gCO2/kWh")


if __name__ == "__main__":
    main(sys.argv[1])
