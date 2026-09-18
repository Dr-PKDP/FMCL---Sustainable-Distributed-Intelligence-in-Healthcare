"""
data_icentia11k.py -- loads a downloaded Icentia11k subset into the same
(meta, clients) interface used by load_ptbxl/load_femnist_auto/
load_mitbih, so it plugs into study_runner.py without changes.

Each patient becomes one client. A patient's data may span multiple
downloaded segments (each ~70 minutes); beats from all downloaded
segments for a patient are pooled into that one client's (X, y) arrays.

Beat labels use Icentia11k's own 4-class scheme (documented on the
dataset's PhysioNet page, not assumed): N (Normal), S (premature
supraventricular/PAC), V (premature ventricular/PVC), Q (undefined).
This is a different label set from PTB-XL/MIT-BIH's 5-class AAMI scheme
-- no fusion ('F') class exists in Icentia11k's own beat annotations, so
this loader does not attempt to force a 5-class mapping that doesn't
match the source data.

Aggregate class shares reported in the dataset documentation: N 74.3%,
Q 24.4%, S 0.7%, V 0.6%. This is dataset-wide; the actual balance within
any given small patient subset should be checked directly (see the
`class_counts` field in this loader's returned metadata) rather than
assumed, since patients in this dataset are enriched for arrhythmia
cases (per-patient class mix can differ substantially from the
population aggregate); a client population selected on richer per-patient
records is not guaranteed to have worse class balance than the full
population, and should not be assumed to without checking.
"""
import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

ICENTIA_BEAT_MAP = {"N": 0, "S": 1, "V": 2, "Q": 3}
ICENTIA_CLASSES = ["N", "S", "V", "Q"]


def _find_patient_dirs(base_dir: str) -> List[Tuple[int, str]]:
    """Scans base_dir for pXX/pNNNNN patient folders actually present."""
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
    """Returns record stems (without extension) for every segment actually
    downloaded for this patient, discovered from the .hea files present
    rather than assumed from a fixed segment count."""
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
    """
    Returns (metadata, client_list), matching the interface used by the
    other domain loaders in this repository.

    window_before/window_after: sample counts either side of each
    annotated R-peak at Icentia11k's native 250 Hz rate. Default gives a
    200-sample (0.8s) window, comparable in duration to MIT-BIH's window
    at that domain's 360 Hz rate (300 samples / 0.83s).

    Only beats with a symbol in {N, S, V, Q} are used; the '+' symbol
    documented as marking a rhythm-annotation boundary (not a beat) is
    skipped, as are beats whose window would run past a segment's edge.
    """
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
                continue  # a corrupted or partially-downloaded segment; skip it
            n_segments_read += 1

            sig = record.p_signal.astype(np.float32)  # (n_samples, 1) -- single lead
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
                windows.append(sig[lo:hi, :].T)  # (1, window_len)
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


# ---------------------------------------------------------------------
# Synthetic fixture builder for testing without network access, same
# approach used successfully for MIT-BIH: real WFDB files constructed
# locally, not mocked parsing.
# ---------------------------------------------------------------------
def _build_synthetic_fixture(base_dir: str, patient_id: int = 100,
                             n_segments: int = 2, beats_per_segment: int = 50,
                             fs: int = 250, seed: int = 0) -> None:
    import wfdb
    rng = np.random.RandomState(seed)
    group = patient_id // 1000
    patient_dir = os.path.join(base_dir, f"p{group:02d}", f"p{patient_id:05d}")
    os.makedirs(patient_dir, exist_ok=True)

    symbols_cycle = ['N', 'N', 'N', 'N', 'S', 'N', 'N', 'V', 'N', 'Q']
    for seg in range(n_segments):
        beat_gap = 250
        n_samples = beats_per_segment * beat_gap + 1000
        sig = (0.05 * rng.randn(n_samples, 1)).astype(np.float64)
        r_positions, r_symbols = [], []
        for i in range(beats_per_segment):
            pos = 500 + i * beat_gap
            sym = symbols_cycle[i % len(symbols_cycle)]
            sig[pos:pos + 15, 0] += 1.5
            r_positions.append(pos)
            r_symbols.append(sym)

        stem = f"p{patient_id:05d}_s{seg:02d}"
        wfdb.wrsamp(record_name=stem, fs=fs, units=['mV'], sig_name=['CS'],
                   p_signal=sig, fmt=['16'], write_dir=patient_dir)
        ann = wfdb.Annotation(record_name=stem, extension='atr',
                              sample=np.array(r_positions), symbol=r_symbols)
        ann.wrann(write_dir=patient_dir)


if __name__ == "__main__":
    import tempfile, shutil
    print("Running self-test with a synthetic Icentia11k-format fixture "
          "(no network access used) ...")
    tmp = tempfile.mkdtemp()
    try:
        _build_synthetic_fixture(tmp, patient_id=9000, n_segments=2, beats_per_segment=50)
        meta, clients = load_icentia11k(tmp)
        print(f"  Clients: {meta['n_clients']}")
        print(f"  Segments read: {meta['n_segments_read']}")
        print(f"  Total beats: {meta['n_beats']}")
        print(f"  Class counts: {meta['class_counts']} (names: {meta['class_names']})")
        assert meta['n_clients'] == 1
        assert meta['n_segments_read'] == 2
        c = clients[0]
        print(f"  Client X shape: {c['X'].shape}, patient_id: {c['patient_id']}")
        # 10 beats/cycle N,N,N,N,S,N,N,V,N,Q -> per 10: N=7,S=1,V=1,Q=1
        # 100 beats total (2 segments x 50) = 10 cycles -> N=70,S=10,V=10,Q=10
        expected = [70, 10, 10, 10]
        assert meta['class_counts'] == expected, f"got {meta['class_counts']}, expected {expected}"
        print("  Label mapping verified correct against known synthetic pattern.")
        print("\nSelf-test PASSED.")
    finally:
        shutil.rmtree(tmp)
