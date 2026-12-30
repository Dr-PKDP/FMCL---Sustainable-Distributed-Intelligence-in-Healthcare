"""
MIT-BIH Arrhythmia Database loader: one record per client, beat windows labelled with the five AAMI
EC57 classes (N, S, V, F, Q).
"""
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

AAMI_MAP = {
    'N': 0, 'L': 0, 'R': 0, 'e': 0, 'j': 0,
    'A': 1, 'a': 1, 'J': 1, 'S': 1,
    'V': 2, 'E': 2,
    'F': 3,
    '/': 4, 'f': 4, 'Q': 4,
}
AAMI_CLASSES = ["N", "S", "V", "F", "Q"]

PACED_RECORDS = {"102", "104", "107", "217"}
ALL_RECORD_IDS = [
    "100", "101", "103", "105", "106", "107", "108", "109", "111", "112",
    "113", "114", "115", "116", "117", "118", "119", "121", "122", "123",
    "124", "200", "201", "202", "203", "205", "207", "208", "209", "210",
    "212", "213", "214", "215", "217", "219", "220", "221", "222", "223",
    "228", "230", "231", "232", "233", "234",
]


def load_mitbih(base_dir: str,
                window_before: int = 130,
                window_after: int = 170,
                exclude_paced: bool = True,
                record_ids: Optional[List[str]] = None) -> Tuple[Dict, List]:
    """Return (metadata, clients) with two-channel beat windows and AAMI labels."""
    import wfdb

    ids = record_ids if record_ids is not None else list(ALL_RECORD_IDS)
    if exclude_paced:
        ids = [r for r in ids if r not in PACED_RECORDS]

    clients = []
    n_excluded_symbol = 0
    n_excluded_edge = 0

    for rid in ids:
        rec_path = os.path.join(base_dir, rid)
        if not os.path.exists(rec_path + ".hea"):
            continue

        record = wfdb.rdrecord(rec_path)
        ann = wfdb.rdann(rec_path, "atr")

        sig = record.p_signal.astype(np.float32)
        n_samples, n_channels = sig.shape

        windows, labels = [], []
        for sample_idx, symbol in zip(ann.sample, ann.symbol):
            cls = AAMI_MAP.get(symbol)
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
            "patient_id": rid,
            "X": X, "y": y,
            "n_records": 1,
        })

    total_beats = sum(c["X"].shape[0] for c in clients)
    meta = {
        "n_clients": len(clients),
        "n_records": len(clients),
        "n_beats": total_beats,
        "n_excluded_symbol": n_excluded_symbol,
        "n_excluded_edge": n_excluded_edge,
        "n_classes": 5,
        "class_names": AAMI_CLASSES,
        "sampling_rate_hz": 360,
        "window_len": window_before + window_after,
    }
    return meta, clients
