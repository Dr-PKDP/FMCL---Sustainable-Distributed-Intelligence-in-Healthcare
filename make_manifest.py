"""Builds manifest.csv: one row per run file in results/, with its configuration, split, seed, selection
policy, hardware and software, and the tables and figures of the paper that use it.

    python make_manifest.py --results results --out manifest.csv
"""
import argparse
import csv
import glob
import hashlib
import json
import os

FL_USES = "Tables 5-10"
CENTRAL_USES = "Table 5; Table 9 (Central); Table 10"


def split_id(groups):
    return hashlib.sha1(",".join(sorted(map(str, groups))).encode()).hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="manifest.csv")
    a = ap.parse_args()
    rows = []
    for path in sorted(glob.glob(os.path.join(a.results, "*", "*", "*", "seed*.json"))):
        r = json.load(open(path))
        c, s, sw = r["config"], r["split"], r.get("software", {})
        fl = r["mode"] == "fl"
        rows.append({
            "result_file": os.path.relpath(path, os.path.dirname(a.out) or "."),
            "domain": r["domain"], "model": r["model"], "mode": r["mode"], "seed": r["seed"], "fold": r["fold"],
            "split_id": split_id(s["test_groups"]),
            "n_train_subjects": s["n_train_clients"], "n_test_subjects": s["n_test_clients"],
            "n_test_samples": s["n_test_samples"], "n_eval_subsample": s["n_eval_subsample"],
            "classes_present_test": sum(1 for v in r["class_counts_test"] if v > 0),
            "chance_balanced_acc": round(r["chance_balanced_acc"], 6),
            "selection_policy": r["policy"] if fl else "none (centralised)",
            "participation_p": r["participation_p"] if fl else "",
            "rounds_budget": c["budget"] if fl else "", "rounds_ceiling": c["rounds"] if fl else "",
            "cohort_cap_K": c["K"] if fl else "", "local_epochs": c["epochs"] if fl else "", "mu": c["mu"] if fl else "",
            "central_epochs": "" if fl else c["central_epochs"],
            "learning_rate": c["lr"], "batch_size": c["bs"],
            "gpu": sw.get("gpu", ""), "torch": sw.get("torch", ""), "cuda": sw.get("cuda", ""),
            "used_in": (FL_USES + ("; Figs. 2-3" if r["domain"] == "ptbxl" else "")) if fl else CENTRAL_USES,
        })
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {a.out}: {len(rows)} runs")


if __name__ == "__main__":
    main()
