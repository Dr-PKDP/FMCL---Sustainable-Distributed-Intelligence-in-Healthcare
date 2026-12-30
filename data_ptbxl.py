"""
PTB-XL loader: one patient per client, five diagnostic superclasses taken from the highest-likelihood
SCP-ECG statement of each record.
"""
import ast
import csv
import os
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import wfdb


SUPERCLASS = {"NORM": 0, "MI": 1, "STTC": 2, "CD": 3, "HYP": 4}
N_CLASSES = 5
LEAD_NAMES = ["I","II","III","aVR","aVL","aVF","V1","V2","V3","V4","V5","V6"]
N_LEADS = 12
SAMPLE_RATE_100 = 100
SIGNAL_LENGTH = 1000


def load_scp_statements(base_dir: str) -> Dict[str, str]:
    """Map each diagnostic SCP code to its superclass."""
    path = os.path.join(base_dir, "scp_statements.csv")
    mapping = {}
    DIAG_CLASS_MAP = {"NORM": "NORM", "MI": "MI", "STTC": "STTC",
                      "HYP": "HYP", "CD": "CD"}
    with open(path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        first_col = cols[0] if cols else ""
        for row in reader:
            code = row.get(first_col, "").strip()
            if not code:
                continue
            sc = row.get("superclass", "").strip()
            if sc in SUPERCLASS:
                mapping[code] = sc
                continue
            dc = row.get("diagnostic_class", "").strip()
            if dc in DIAG_CLASS_MAP:
                mapping[code] = DIAG_CLASS_MAP[dc]
    return mapping


def record_to_superclass(scp_str: str, scp_map: Dict[str,str]) -> Optional[int]:
    """Superclass of the highest-likelihood diagnostic statement of a record."""
    try:
        codes = ast.literal_eval(scp_str)
    except Exception:
        return None
    best_sc, best_conf = None, -1.0
    for code, conf in codes.items():
        sc = scp_map.get(code)
        if sc and float(conf) > best_conf:
            best_sc, best_conf = sc, float(conf)
    return SUPERCLASS.get(best_sc)


def load_ptbxl(base_dir: str,
               max_records: Optional[int] = None,
               sampling_rate: int = 100) -> Tuple[Dict, List]:
    """Return (metadata, clients) with one client per patient."""
    scp_map = load_scp_statements(base_dir)
    db_path = os.path.join(base_dir, "ptbxl_database.csv")

    records_by_patient: Dict[str, list] = defaultdict(list)
    label_counts = Counter()
    n_excluded = 0

    signal_folder = f"records{sampling_rate}"
    sig_dir = os.path.join(base_dir, signal_folder)
    if not os.path.isdir(sig_dir):
        raise FileNotFoundError(f"Signal directory not found: {sig_dir}\n"
                                f"Check that {base_dir} is the root of the PTB-XL extract.")

    with open(db_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if max_records:
        rows = rows[:max_records]

    failed = 0
    for row in rows:
        label_idx = record_to_superclass(row.get("scp_codes", ""), scp_map)
        if label_idx is None:
            n_excluded += 1
            continue
        filename = row.get("filename_lr", row.get("filename", "")).strip()
        if not filename:
            n_excluded += 1
            continue
        rec_path = os.path.join(base_dir, filename)
        try:
            record = wfdb.rdrecord(rec_path)
            sig = record.p_signal
            if sig.shape[0] < SIGNAL_LENGTH:
                sig = np.pad(sig, ((0, SIGNAL_LENGTH - sig.shape[0]), (0,0)))
            else:
                sig = sig[:SIGNAL_LENGTH]
            sig = sig.T.astype(np.float32)
            mu = sig.mean(axis=1, keepdims=True)
            sd = sig.std(axis=1, keepdims=True) + 1e-8
            sig = (sig - mu) / sd
        except Exception:
            failed += 1
            continue
        patient_id = str(row.get("patient_id", "")).strip()
        records_by_patient[patient_id].append((sig, label_idx))
        label_counts[label_idx] += 1

    clients = []
    for pid, recs in sorted(records_by_patient.items()):
        Xs = np.stack([r[0] for r in recs])
        ys = np.array([r[1] for r in recs], dtype=np.int64)
        clients.append({"patient_id": pid, "X": Xs, "y": ys, "n_records": len(recs)})

    meta = {
        "n_clients":  len(clients),
        "n_records":  sum(c["n_records"] for c in clients),
        "n_excluded": n_excluded,
        "n_failed":   failed,
        "label_dist": dict(label_counts),
        "label_names": {v:k for k,v in SUPERCLASS.items()},
        "signal_shape": (N_LEADS, SIGNAL_LENGTH),
    }
    return meta, clients
