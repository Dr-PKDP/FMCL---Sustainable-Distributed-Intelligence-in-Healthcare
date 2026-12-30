"""
Icentia11k loader: one patient per client, single-lead beat windows in the dataset's four classes
(N, S, V, Q).
"""
import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

ICENTIA_BEAT_MAP = {"N": 0, "S": 1, "V": 2, "Q": 3}
ICENTIA_CLASSES = ["N", "S", "V", "Q"]


def _find_patient_dirs(base_dir: str) -> List[Tuple[int, str]]:
    """Patient folders present under base_dir."""
    found = []
    pat = re.compile(r"^p(\d{5})$")
    for group_name in os.listdir(base_dir):
        group_path = os.path.join(base_dir, group_name)
        if not os.path.isdir(group_path):
            continue
        for entry in os.listdir(group_path):
            m = pat.match(entry)
            if m:
                found.append((int(m.group(1)), os.path.join(group_path, entry)))
    return sorted(found)


def _find_segments(patient_dir: str, patient_id: int) -> List[str]:
    """Record stems of the downloaded segments of one patient."""
    pat = re.compile(rf"^p{patient_id:05d}_s(\d{{2}})\.hea$")
    stems = []
    for fname in os.listdir(patient_dir):
        m = pat.match(fname)
        if m:
            stems.append(os.path.join(patient_dir, f"p{patient_id:05d}_s{m.group(1)}"))
    return sorted(stems)


def load_icentia11k(base_dir: str,
                    window_before: int = 90,
                    window_after: int = 110,
                    max_patients: Optional[int] = None) -> Tuple[Dict, List]:
    """Return (metadata, clients) with beats pooled over each patient's segments."""
    import wfdb

    patient_dirs = _find_patient_dirs(base_dir)
    if max_patients:
        patient_dirs = patient_dirs[:max_patients]

    clients = []
    n_excluded_symbol = 0
    n_excluded_edge = 0
    n_segments_read = 0

    for patient_id, patient_dir in patient_dirs:
        stems = _find_segments(patient_dir, patient_id)
        if not stems:
            continue

        windows, labels = [], []
        for stem in stems:
            try:
                record = wfdb.rdrecord(stem)
                ann = wfdb.rdann(stem, "atr")
            except Exception:
                continue
            n_segments_read += 1

            sig = record.p_signal.astype(np.float32)
            n_samples = sig.shape[0]

            for sample_idx, symbol in zip(ann.sample, ann.symbol):
                cls = ICENTIA_BEAT_MAP.get(symbol)
                if cls is None:
                    n_excluded_symbol += 1
                    continue
                lo, hi = sample_idx - window_before, sample_idx + window_after
                if lo < 0 or hi > n_samples:
                    n_excluded_edge += 1
                    continue
                windows.append(sig[lo:hi, :].T)
                labels.append(cls)

        if not windows:
            continue

        X = np.stack(windows).astype(np.float32)
        y = np.array(labels, dtype=np.int64)
        clients.append({
            "patient_id": f"p{patient_id:05d}",
            "X": X, "y": y,
            "n_records": len(stems),
        })

    total_beats = sum(c["X"].shape[0] for c in clients)
    all_labels = np.concatenate([c["y"] for c in clients]) if clients else np.array([], dtype=np.int64)
    class_counts = np.bincount(all_labels, minlength=4).tolist() if len(all_labels) else [0, 0, 0, 0]

    meta = {
        "n_clients": len(clients),
        "n_records": sum(c["n_records"] for c in clients),
        "n_segments_read": n_segments_read,
        "n_beats": total_beats,
        "n_excluded_symbol": n_excluded_symbol,
        "n_excluded_edge": n_excluded_edge,
        "n_classes": 4,
        "class_names": ICENTIA_CLASSES,
        "class_counts": class_counts,
        "sampling_rate_hz": 250,
        "window_len": window_before + window_after,
    }
    return meta, clients
