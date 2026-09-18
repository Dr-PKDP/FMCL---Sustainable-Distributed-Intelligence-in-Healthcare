"""
FMCL Paper 3 — PTB-XL dataset loader.

PTB-XL: 21,799 12-lead ECG records from 18,869 patients.
One patient = one natural FL client. Labels = 5-class diagnostic superclass.
Source: Wagner et al., Scientific Data 7:154 (2020). PhysioNet, ODC-BY 1.0.

Superclass mapping (from the PTB-XL paper, Table 1):
  NORM  — normal ECG
  MI    — myocardial infarction
  STTC  — ST/T-change
  CD    — conduction disturbance
  HYP   — hypertrophy
"""
import ast
import csv
import os
import json
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import wfdb


SUPERCLASS = {"NORM": 0, "MI": 1, "STTC": 2, "CD": 3, "HYP": 4}
N_CLASSES = 5
LEAD_NAMES = ["I","II","III","aVR","aVL","aVF","V1","V2","V3","V4","V5","V6"]
N_LEADS = 12
SAMPLE_RATE_100 = 100   # Hz, the low-rate version (2.5 MB per record vs 25 MB at 500 Hz)
SIGNAL_LENGTH = 1000    # samples at 100 Hz = 10 seconds


# --------------------------------------------------------------------------
# SCP code -> superclass mapping
# --------------------------------------------------------------------------
def load_scp_statements(base_dir: str) -> Dict[str, str]:
    """
    Maps SCP code (e.g. 'NDT') to superclass label (e.g. 'STTC').

    Real PTB-XL schema (confirmed from the actual file):
      - Code is in the FIRST column, named '' (empty string)
      - There is NO 'superclass' column
      - Superclass must be derived from 'diagnostic_class'
      - Only rows with diagnostic=1.0 are diagnostic codes

    diagnostic_class values map directly to SUPERCLASS keys:
      NORM, MI, STTC, HYP, CD
    """
    path = os.path.join(base_dir, "scp_statements.csv")
    mapping = {}
    # diagnostic_class values that map directly to our 5-class labels
    DIAG_CLASS_MAP = {"NORM": "NORM", "MI": "MI", "STTC": "STTC",
                      "HYP": "HYP", "CD": "CD"}
    with open(path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        # code is always the first column regardless of its name
        first_col = cols[0] if cols else ""
        for row in reader:
            code = row.get(first_col, "").strip()
            if not code:
                continue
            # Try explicit superclass column first (future-proof)
            sc = row.get("superclass", "").strip()
            if sc in SUPERCLASS:
                mapping[code] = sc
                continue
            # Fall back to diagnostic_class
            dc = row.get("diagnostic_class", "").strip()
            if dc in DIAG_CLASS_MAP:
                mapping[code] = DIAG_CLASS_MAP[dc]
    return mapping


def record_to_superclass(scp_str: str, scp_map: Dict[str,str]) -> Optional[int]:
    """
    Given the scp_codes field (a Python dict literal), return the superclass
    index of the highest-confidence code, or None if unmappable.
    """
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


# --------------------------------------------------------------------------
# Main loader
# --------------------------------------------------------------------------
def load_ptbxl(base_dir: str,
               max_records: Optional[int] = None,
               sampling_rate: int = 100) -> Tuple[Dict, List]:
    """
    Returns (metadata, client_list).

    client_list: one entry per patient.
      Each entry: {"patient_id": str,
                   "X": np.ndarray shape (n_records, N_LEADS, SIGNAL_LENGTH),
                   "y": np.ndarray shape (n_records,),
                   "n_records": int}

    Records where the superclass cannot be determined are excluded.
    Patients with no remaining records are excluded.
    """
    scp_map = load_scp_statements(base_dir)
    db_path = os.path.join(base_dir, "ptbxl_database.csv")

    # Pass 1: read metadata
    records_by_patient: Dict[str, list] = defaultdict(list)
    label_counts = Counter()
    n_excluded = 0

    # PTB-XL stores signals in sub-folders records100/ or records500/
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

    # Pass 2: load signals
    failed = 0
    for row in rows:
        label_idx = record_to_superclass(row.get("scp_codes", ""), scp_map)
        if label_idx is None:
            n_excluded += 1
            continue
        # filename field: e.g. "records100/00000/00001_lr"
        filename = row.get("filename_lr", row.get("filename", "")).strip()
        if not filename:
            n_excluded += 1
            continue
        rec_path = os.path.join(base_dir, filename)
        try:
            record = wfdb.rdrecord(rec_path)
            sig = record.p_signal   # shape (n_samples, n_leads)
            if sig.shape[0] < SIGNAL_LENGTH:
                sig = np.pad(sig, ((0, SIGNAL_LENGTH - sig.shape[0]), (0,0)))
            else:
                sig = sig[:SIGNAL_LENGTH]
            sig = sig.T.astype(np.float32)  # (n_leads, n_samples)
            # normalise per-lead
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


# --------------------------------------------------------------------------
# Validation on synthetic data (runs without real data, catches logic errors)
# --------------------------------------------------------------------------
def _make_fake_ptbxl(tmp_dir: str, n_patients: int = 5,
                     records_per_patient: int = 3) -> str:
    """
    Write a minimal PTB-XL-shaped directory so the loader can be unit-tested
    without downloading 2 GB.
    """
    import wfdb
    os.makedirs(tmp_dir, exist_ok=True)
    os.makedirs(os.path.join(tmp_dir, "records100", "00000"), exist_ok=True)

    # scp_statements.csv
    with open(os.path.join(tmp_dir, "scp_statements.csv"), "w", newline='') as f:
        f.write(",rhythm,diagnostic,form,superclass,diagnostic_class\n")
        f.write("NORM,0,1,0,NORM,\n")
        f.write("MI,0,1,0,MI,\n")
        f.write("STTC,0,1,0,STTC,\n")

    rows = []
    for pid in range(n_patients):
        for rec in range(records_per_patient):
            rec_id = pid * records_per_patient + rec
            fname = f"records100/00000/{rec_id:05d}_lr"
            full = os.path.join(tmp_dir, fname)
            sig = np.random.randn(SIGNAL_LENGTH, N_LEADS).astype(np.float32)
            wfdb.wrsamp(
                os.path.basename(full),
                fs=SAMPLE_RATE_100,
                units=["mV"] * N_LEADS,
                sig_name=LEAD_NAMES,
                p_signal=sig,
                fmt=["16"] * N_LEADS,
                write_dir=os.path.dirname(full),
            )
            sc = ["NORM","MI","STTC"][rec % 3]
            rows.append({"ecg_id": rec_id, "patient_id": pid,
                         "filename_lr": fname,
                         "scp_codes": str({sc: 100.0})})

    with open(os.path.join(tmp_dir, "ptbxl_database.csv"), "w", newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return tmp_dir


if __name__ == "__main__":
    import tempfile, shutil
    print("=== Smoke test with synthetic data ===")
    tmp = tempfile.mkdtemp()
    try:
        fake_dir = _make_fake_ptbxl(tmp)
        meta, clients = load_ptbxl(fake_dir)
        print(f"  Clients: {meta['n_clients']}  Records: {meta['n_records']}")
        print(f"  Excluded: {meta['n_excluded']}  Failed: {meta['n_failed']}")
        print(f"  Label dist: {meta['label_dist']}")
        print(f"  Signal shape per record: {clients[0]['X'].shape}")
        assert meta['n_clients'] == 5
        assert meta['n_records'] == 15
        assert clients[0]['X'].shape == (3, 12, 1000)
        print("  PASS")
    finally:
        shutil.rmtree(tmp)
