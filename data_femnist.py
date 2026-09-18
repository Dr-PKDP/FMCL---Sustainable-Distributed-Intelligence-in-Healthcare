"""
FMCL Paper 3 — FEMNIST loader and model architectures.

FEMNIST: 805,263 28×28 grayscale images from 3,550 writers.
One writer = one natural FL client. 62 classes (0-9, a-z, A-Z).

The architecture choices:
  - CompactCNN_FEMNIST: ~100k params, for FEMNIST
  - ResNet1D_PTB: ~300k params, for PTB-XL

Both deliberately small — they are the regime the reuse argument is scoped to,
plus one oversized PTB-XL variant (~5M params) to locate where the
communication term overwhelms the advantage.
"""
import os
import json
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================================================
# FEMNIST loader
# ==========================================================================
def load_femnist(base_dir: str,
                 max_clients: Optional[int] = None) -> Tuple[Dict, List]:
    """
    Loads the LEAF/FedScale FEMNIST partition.

    Looks for:
      base_dir/all_data/*.json   (LEAF format, one file per writer shard)
    or
      base_dir/train/*.json  +  base_dir/test/*.json  (split format)

    Each JSON file has the structure:
      {"users": [...], "num_samples": [...], "user_data": {user_id: {"x": [...], "y": [...]}}}
    """
    # find JSON files
    candidates = []
    for sub in ("all_data", "train", ""):
        d = os.path.join(base_dir, sub)
        if os.path.isdir(d):
            candidates = [os.path.join(d, f)
                          for f in sorted(os.listdir(d)) if f.endswith(".json")]
            if candidates:
                break

    if not candidates:
        raise FileNotFoundError(
            f"No FEMNIST JSON files found under {base_dir}.\n"
            "Expected structure: all_data/*.json or train/*.json")

    clients_data: Dict[str, dict] = {}
    for fpath in candidates:
        with open(fpath, encoding="utf-8") as f:
            shard = json.load(f)
        for uid, udata in shard.get("user_data", {}).items():
            if uid not in clients_data:
                clients_data[uid] = {"x": [], "y": []}
            clients_data[uid]["x"].extend(udata["x"])
            clients_data[uid]["y"].extend(udata["y"])
        if max_clients and len(clients_data) >= max_clients:
            break

    clients = []
    for uid in sorted(clients_data.keys()):
        d = clients_data[uid]
        X = np.array(d["x"], dtype=np.float32).reshape(-1, 1, 28, 28)
        y = np.array(d["y"], dtype=np.int64)
        clients.append({"writer_id": uid, "X": X, "y": y, "n_samples": len(y)})

    meta = {
        "n_clients": len(clients),
        "n_samples": sum(c["n_samples"] for c in clients),
        "n_classes": 62,
        "image_shape": (1, 28, 28),
    }
    return meta, clients


# ==========================================================================
# Models
# ==========================================================================

class CompactCNN_FEMNIST(nn.Module):
    """
    Two convolutional blocks + two fully-connected layers for FEMNIST.
    ~100k parameters. Standard in the FL literature for this dataset.
    """
    def __init__(self, n_classes: int = 62):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 14x14
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), # 7x7
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * 7 * 7, 128), nn.ReLU(),
            nn.Linear(128, n_classes)
        )

    def forward(self, x):
        return self.fc(self.conv(x).flatten(1))


def norm2d(ch: int) -> "nn.Module":
    """
    GroupNorm, not BatchNorm, for the 2D FEMNIST large model, for the same
    reason norm1d exists for the ECG models: FEMNIST averages ~22.8
    samples/writer, so per-client batches can be small, and BatchNorm's
    running statistics are unreliable in that regime (this was the
    diagnosed, confirmed cause of PTB-XL's original convergence failure
    before GroupNorm fixed it there). Verified directly on a batch of 1.
    """
    for g in (8, 4, 2, 1):
        if ch % g == 0:
            return nn.GroupNorm(g, ch)
    return nn.GroupNorm(1, ch)


class ResBlock2D(nn.Module):
    def __init__(self, ch: int, kernel: int = 3):
        super().__init__()
        pad = kernel // 2
        self.conv1 = nn.Conv2d(ch, ch, kernel, padding=pad, bias=False)
        self.norm1 = norm2d(ch)
        self.conv2 = nn.Conv2d(ch, ch, kernel, padding=pad, bias=False)
        self.norm2 = norm2d(ch)
        self.relu = nn.ReLU()

    def forward(self, x):
        identity = x
        out = self.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.relu(out + identity)


class ResNet2D_FEMNIST(nn.Module):
    """
    Higher-capacity FEMNIST model, same role as ResNet1D_PTB plays for the
    ECG domains: tests whether the capacity-rescues-class-imbalance-driven-
    non-convergence effect confirmed on MIT-BIH (TinyCNN fails, ResNet1D_PTB
    succeeds, same 89.5%-majority data) generalises to FEMNIST's different
    failure mode -- 62 classes under per-client label partiality, not
    global majority-class dominance -- rather than being specific to
    majority-class imbalance. Channel width and block count (192, 8) match
    the style of ResNet1D_PTB_Large's scaling for consistency across
    domains, giving 5,328,638 parameters against CompactCNN_FEMNIST's
    428,350 (12.4x). Verified to run correctly at both normal batch sizes
    and a batch of 1 (the small-per-client-batch case GroupNorm exists to
    handle).
    """
    def __init__(self, n_classes: int = 62, ch: int = 192, n_blocks: int = 8):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, ch, 3, padding=1, bias=False),
            norm2d(ch), nn.ReLU(),
        )
        self.blocks = nn.Sequential(*[ResBlock2D(ch) for _ in range(n_blocks)])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(ch, n_classes)

    def forward(self, x):
        h = self.stem(x)
        h = self.blocks(h)
        h = self.pool(h).flatten(1)
        return self.fc(h)


def norm1d(ch: int) -> "nn.Module":
    """
    GroupNorm in place of BatchNorm1d for the 1D ECG models.

    BatchNorm1d computes running statistics that update on every forward
    pass during training and get frozen for use at evaluation time. With
    PTB-XL subsampled to ~500 clients drawing from ~551 total records,
    most clients hold a single ECG record, so a local training round runs
    on a batch of size 1: BatchNorm's running mean/variance drift on that
    one unrepresentative example every round, and by evaluation time those
    frozen statistics are close to noise regardless of how well the
    underlying convolutional weights actually learned, which is why
    federated accuracy can stick at the majority-class baseline even with
    correct aggregation and a stable learning rate: a centralized
    (non-federated) control with the same architecture and data reaches
    well above baseline, isolating BatchNorm's small-batch behaviour
    rather than the model or the data as the cause. GroupNorm normalises
    each example independently over its own
    channels, with no batch-size or cross-round running-statistic
    dependency, and is the standard fix for BatchNorm's known incompatibility
    with small per-client batches in federated learning.
    """
    for g in (8, 4, 2, 1):
        if ch % g == 0:
            return nn.GroupNorm(g, ch)
    return nn.GroupNorm(1, ch)


class ResBlock1D(nn.Module):
    def __init__(self, ch: int, kernel: int = 7):
        super().__init__()
        pad = (kernel - 1) // 2
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, kernel, padding=pad, bias=False),
            norm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, kernel, padding=pad, bias=False),
            norm1d(ch),
        )

    def forward(self, x):
        return F.relu(x + self.net(x))


class ResNet1D_PTB(nn.Module):
    """
    1D residual CNN for PTB-XL 12-lead ECG classification.
    Compact variant ~300k params: 4 residual blocks, 32 channels.
    """
    def __init__(self, n_leads: int = 12, n_classes: int = 5,
                 n_blocks: int = 6, base_ch: int = 64, kernel: int = 7):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(n_leads, base_ch, 15, padding=7, bias=False),
            norm1d(base_ch), nn.ReLU(),
        )
        self.blocks = nn.Sequential(*[ResBlock1D(base_ch, kernel)
                                      for _ in range(n_blocks)])
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(base_ch, n_classes)

    def forward(self, x):
        # x: (B, n_leads, signal_length)
        z = self.stem(x)
        z = self.blocks(z)
        return self.fc(self.pool(z).squeeze(-1))


class TinyCNN_PTB(nn.Module):
    """
    Minimal 1D CNN for PTB-XL, deliberately far smaller than ResNet1D_PTB
    (~2k parameters against ~358k). Added specifically to test whether
    federated non-convergence on PTB-XL is a property of the extreme
    single-record-per-client data regime itself (in which case this model
    should collapse too) or a consequence of ResNet1D_PTB's parameter
    count relative to that regime (in which case this model, with far
    fewer dimensions for a single-example gradient step to wander across,
    should show visibly different behaviour). No residual connections, no
    normalisation layers at all, two conv layers and a linear head.
    """
    def __init__(self, n_leads: int = 12, n_classes: int = 5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_leads, 8, 15, padding=7, stride=4), nn.ReLU(),
            nn.Conv1d(8, 8, 7, padding=3, stride=4), nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(8, n_classes)

    def forward(self, x):
        z = self.net(x)
        return self.fc(self.pool(z).squeeze(-1))


class ResNet1D_PTB_Large(nn.Module):
    """
    Oversized variant ~5M params, used to locate the boundary: where does the
    communication term overwhelm the reuse advantage?
    """
    def __init__(self, n_leads: int = 12, n_classes: int = 5):
        super().__init__()
        ch = 196
        self.stem = nn.Sequential(
            nn.Conv1d(n_leads, ch, 15, padding=7, bias=False),
            norm1d(ch), nn.ReLU(),
        )
        self.blocks = nn.Sequential(*[ResBlock1D(ch, 7) for _ in range(8)])
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(ch, n_classes)

    def forward(self, x):
        return self.fc(self.pool(self.blocks(self.stem(x))).squeeze(-1))


# ==========================================================================
# Fake FEMNIST for smoke testing (no real data needed)
# ==========================================================================
def _make_fake_femnist(tmp_dir: str, n_writers: int = 8,
                       samples_per_writer: int = 20) -> str:
    import random
    os.makedirs(os.path.join(tmp_dir, "all_data"), exist_ok=True)
    rng = random.Random(0)
    shard: dict = {"users": [], "num_samples": [], "user_data": {}}
    for i in range(n_writers):
        uid = f"f{i:04d}"
        xs = [[rng.gauss(0,1) for _ in range(784)] for _ in range(samples_per_writer)]
        ys = [rng.randint(0, 61) for _ in range(samples_per_writer)]
        shard["users"].append(uid)
        shard["num_samples"].append(samples_per_writer)
        shard["user_data"][uid] = {"x": xs, "y": ys}
    with open(os.path.join(tmp_dir, "all_data", "shard_0.json"), "w") as f:
        json.dump(shard, f)
    return tmp_dir


if __name__ == "__main__":
    import tempfile, shutil
    from fl_harness import count_forward_flops, model_bytes

    print("=== Architecture parameter and FLOP counts ===")
    for name, Model, inp in [
        ("CompactCNN_FEMNIST",  lambda: CompactCNN_FEMNIST(), (1, 28, 28)),
        ("ResNet1D_PTB (compact)", lambda: ResNet1D_PTB(),    (12, 1000)),
        ("ResNet1D_PTB (large)",   lambda: ResNet1D_PTB_Large(), (12, 1000)),
    ]:
        m = Model()
        params = sum(p.numel() for p in m.parameters())
        flops = count_forward_flops(m, inp)
        size_MB = params * 4 / 1e6
        print(f"  {name:30s} {params:>10,} params  {size_MB:6.2f} MB"
              f"  {flops/1e6:8.2f} MFLOPs/sample")

    print()
    print("=== FEMNIST loader smoke test ===")
    tmp = tempfile.mkdtemp()
    try:
        _make_fake_femnist(tmp)
        meta, clients = load_femnist(tmp)
        print(f"  Clients: {meta['n_clients']}  Samples: {meta['n_samples']}")
        print(f"  Image shape: {clients[0]['X'].shape}")
        assert meta['n_clients'] == 8
        assert clients[0]['X'].shape == (20, 1, 28, 28)
        print("  PASS")
    finally:
        shutil.rmtree(tmp)


# ==========================================================================
# TFF format loader (fed_emnist.tar.bz2 from Google)
# The TFF format uses HDF5 files: train/test split, keyed by client_id
# ==========================================================================
def load_femnist_tff(base_dir: str,
                     max_clients: Optional[int] = None) -> Tuple[Dict, List]:
    """
    Loads the TFF/Google format of FEMNIST (fed_emnist.tar.bz2).
    Looks for .h5 files under base_dir.
    Falls back to trying base_dir itself if no subdirectory found.
    """
    try:
        import h5py
    except ImportError:
        raise ImportError("pip install h5py  -- needed for TFF format FEMNIST")

    # Find the h5 file. TFF's standard distribution ships fed_emnist_train.h5
    # AND fed_emnist_test.h5 side by side -- for federated TRAINING we need
    # the train file specifically. os.walk() order is not guaranteed
    # alphabetical, so picking "whichever .h5 turns up first" risks silently
    # training on the held-out test set instead. Prefer a filename containing
    # "train" explicitly; only fall back to an arbitrary .h5 if none does,
    # and warn loudly when falling back so this is never silent.
    all_h5 = []
    for root, dirs, files in os.walk(base_dir):
        for f in files:
            if f.endswith('.h5') or f.endswith('.hdf5'):
                all_h5.append(os.path.join(root, f))

    if not all_h5:
        raise FileNotFoundError(
            f"No .h5 file found under {base_dir}. "
            "Extract fed_emnist.tar.bz2 first:\n"
            "  tar -xf femnist_full.tar.bz2 -C femnist_tff")

    train_matches = [p for p in all_h5 if 'train' in os.path.basename(p).lower()]
    if train_matches:
        h5_path = train_matches[0]
        if len(train_matches) > 1:
            print(f"  WARNING: multiple files matched 'train' under {base_dir}: "
                  f"{train_matches}. Using {h5_path}.")
    else:
        h5_path = all_h5[0]
        print(f"  WARNING: no filename containing 'train' found among {len(all_h5)} "
              f".h5 file(s) under {base_dir}: {all_h5}. Falling back to {h5_path} "
              f"-- VERIFY this is the training split, not a held-out test/eval file, "
              f"before trusting any results from this run.")
    print(f"  Using FEMNIST TFF file: {h5_path}")

    clients = []
    with h5py.File(h5_path, 'r') as f:
        # TFF structure: f['examples'][client_id] with 'pixels' and 'label'
        examples = f.get('examples', f)
        client_ids = list(examples.keys())
        if max_clients:
            client_ids = client_ids[:max_clients]
        for cid in client_ids:
            grp = examples[cid]
            X = np.array(grp['pixels'], dtype=np.float32)  # (N,28,28)
            y = np.array(grp['label'], dtype=np.int64)
            X = X.reshape(-1, 1, 28, 28)                   # add channel dim
            clients.append({"writer_id": cid, "X": X, "y": y,
                            "n_samples": len(y)})

    n_classes = int(max(c["y"].max() for c in clients)) + 1
    meta = {
        "n_clients": len(clients),
        "n_samples": sum(c["n_samples"] for c in clients),
        "n_classes": n_classes,
        "image_shape": (1, 28, 28),
    }
    return meta, clients


def load_femnist_auto(base_dir: str,
                      max_clients: Optional[int] = None) -> Tuple[Dict, List]:
    """
    Auto-detects the FEMNIST format and calls the right loader.
    Tries JSON (LEAF) first, then HDF5 (TFF).
    """
    # Check for JSON files
    for sub in ("all_data", "train", ""):
        d = os.path.join(base_dir, sub)
        if os.path.isdir(d):
            jsons = [f for f in os.listdir(d) if f.endswith(".json")]
            if jsons:
                print(f"  Detected LEAF JSON format ({len(jsons)} files)")
                return load_femnist(base_dir, max_clients)

    # Check for HDF5
    for root, dirs, files in os.walk(base_dir):
        for f in files:
            if f.endswith('.h5') or f.endswith('.hdf5'):
                print(f"  Detected TFF HDF5 format: {f}")
                return load_femnist_tff(base_dir, max_clients)

    raise FileNotFoundError(
        f"Could not find FEMNIST data under {base_dir}.\n"
        "Expected either JSON files (LEAF format) or .h5 files (TFF format).")
