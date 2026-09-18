"""
download_icentia11k.py -- fetches a SUBSET of the Icentia11k dataset
directly from PhysioNet's open file server. Run this on your own machine;
it needs network access to physionet.org, which this development
environment does not have.

Icentia11k's full dataset is 1.1 TB uncompressed -- not something to
download in full. This script fetches only a chosen number of patients,
each with a chosen number of ~70-minute segments, which is enough for a
genuinely large, richly-populated federated learning study without the
multi-terabyte cost.

File layout on PhysioNet (confirmed against the dataset's own
documentation and example code, not guessed):
    https://physionet.org/files/icentia11k-continuous-ecg/1.0/
        p{group:02d}/p{patient_id:05d}/p{patient_id:05d}_s{segment:02d}.hea
        p{group:02d}/p{patient_id:05d}/p{patient_id:05d}_s{segment:02d}.dat
        p{group:02d}/p{patient_id:05d}/p{patient_id:05d}_s{segment:02d}.atr
where group = patient_id // 1000 (patients 0-999 -> p00, 1000-1999 -> p01,
..., 10000-10999 -> p10; 11 groups total, matching the 11 folders p00-p10
actually listed on the PhysioNet page).

Recommended first run: a SMALL subset (a handful of patients, 2-3
segments each) to verify the pipeline end-to-end before committing to a
larger download -- exactly the discipline that would have saved
considerable time earlier in this project. See the __main__ block below
for the staged recommendation.

Usage:
    python download_icentia11k.py --out_dir icentia11k_subset \
        --n_patients 5 --n_segments 2          # small verification run
    python download_icentia11k.py --out_dir icentia11k_subset \
        --n_patients 300 --n_segments 3         # real study-scale run
"""
import argparse
import os
import random
import time
import urllib.request
import urllib.error

BASE_URL = "https://physionet.org/files/icentia11k-continuous-ecg/1.0"


def patient_group(patient_id: int) -> int:
    return patient_id // 1000


def file_urls(patient_id: int, segment: int):
    group = patient_group(patient_id)
    stem = f"p{patient_id:05d}_s{segment:02d}"
    base = f"{BASE_URL}/p{group:02d}/p{patient_id:05d}/{stem}"
    return {ext: f"{base}.{ext}" for ext in ("hea", "dat", "atr")}


def download_one(url: str, dest_path: str, max_retries: int = 3) -> bool:
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
        return True  # already downloaded, skip
    for attempt in range(max_retries):
        try:
            urllib.request.urlretrieve(url, dest_path)
            return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False  # this file genuinely doesn't exist, not a transient error
            time.sleep(2 * (attempt + 1))
        except Exception:
            time.sleep(2 * (attempt + 1))
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_patients", type=int, default=5,
                    help="Number of patients to fetch. Start small (5) to "
                         "verify before committing to a large download.")
    ap.add_argument("--n_segments", type=int, default=2,
                    help="Segments per patient (each ~70 minutes of "
                         "continuous ECG). 2-3 gives substantial "
                         "per-client richness without excessive size.")
    ap.add_argument("--patient_start", type=int, default=0,
                    help="Starting patient ID. Patient IDs run 0-10999.")
    ap.add_argument("--seed", type=int, default=42,
                    help="If randomizing patient selection (see --random).")
    ap.add_argument("--random", action="store_true",
                    help="Pick patients randomly from 0-10999 instead of "
                         "sequentially from --patient_start.")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.random:
        rng = random.Random(args.seed)
        patient_ids = rng.sample(range(11000), args.n_patients)
    else:
        patient_ids = list(range(args.patient_start,
                                 args.patient_start + args.n_patients))

    print(f"Fetching {len(patient_ids)} patients, {args.n_segments} "
          f"segments each, into {args.out_dir}")
    print(f"Patient IDs: {patient_ids[:10]}"
          f"{'...' if len(patient_ids) > 10 else ''}")

    n_ok, n_missing, n_failed = 0, 0, 0
    for pid in patient_ids:
        group = patient_group(pid)
        patient_dir = os.path.join(args.out_dir, f"p{group:02d}", f"p{pid:05d}")
        os.makedirs(patient_dir, exist_ok=True)
        got_any_segment = False
        for seg in range(args.n_segments):
            urls = file_urls(pid, seg)
            stem = f"p{pid:05d}_s{seg:02d}"
            all_ok = True
            for ext, url in urls.items():
                dest = os.path.join(patient_dir, f"{stem}.{ext}")
                ok = download_one(url, dest)
                if not ok:
                    all_ok = False
            if all_ok:
                got_any_segment = True
                n_ok += 1
            else:
                n_missing += 1
        if not got_any_segment:
            print(f"  WARNING: patient {pid} had no downloadable segments "
                  f"(may not have {args.n_segments} segments available, or "
                  f"the patient ID does not exist in this range)")
        else:
            print(f"  patient {pid}: OK")

    print(f"\nDone. Segments downloaded: {n_ok}, missing/skipped: {n_missing}")
    print(f"Data written to: {os.path.abspath(args.out_dir)}")
    print("\nNext step: pass this directory as --data_dir to "
          "run_icentia11k_study.py.")


if __name__ == "__main__":
    main()
