"""
run_study.py

Federated and centralised training on four domains with subject-disjoint
held-out evaluation. One invocation runs one (domain, model, mode, seed)
job and writes one JSON file.

Evaluation design
  * Subjects (patients, or writers for FEMNIST) are assigned to five folds
    with a fixed seed. MIT-BIH records 201 and 202 come from the same
    subject and are always placed in the same fold.
  * Seed s trains on the subjects outside fold (s mod 5) and is evaluated
    only on the subjects inside it, so every reported metric is computed on
    subjects never seen in training.
  * The held-out set is evaluated after every round (federated) or every
    tenth of an epoch (centralised). Above EVAL_CAP samples a fixed
    class-floored subsample of the held-out set is used; the full held-out
    set is evaluated at the round budget and at the final round.
  * Each evaluation stores the confusion matrix, from which accuracy,
    balanced accuracy and macro-F1 are derived. Macro one-vs-rest AUROC is
    computed on the full held-out evaluations.

Accounting inputs recorded per run
  * participants actually trained in every round;
  * samples actually processed per client-round (partial batches included);
  * training FLOPs = forward FLOPs per sample x 3 x samples processed;
  * dense update bytes (what is aggregated) and top-k sparse-encoding bytes.

Usage
  python run_study.py --domain mitbih --model tiny --mode fl \
      --seed 0 --data_dir /path/to/mitbih --out_dir results
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from fl_harness import (Candidate, POLICIES, TIER_ENERGY_MULT, count_forward_flops,
                        fedavg, model_bytes, sparse_payload_bytes,
                        TRAIN_FLOP_MULTIPLIER)
from data_femnist import (CompactCNN_FEMNIST, ResNet2D_FEMNIST, ResNet1D_PTB,
                          TinyCNN_PTB, load_femnist_auto)

N_FOLDS = 5
FOLD_SEED = 1234
EVAL_CAP = 20000
EVAL_CLASS_FLOOR = 200
SPARSE_FRAC = 0.3
PARTICIPATION_P = 0.1
POLICY = "energy_aware"

# Exact training configuration of every domain-model pair. "budget" is the
# fixed campaign length reported in the fixed-budget table; "rounds" is the
# ceiling used for the quality-target analysis.
CONFIG = {
    ("ptbxl", "resnet"):   dict(rounds=300, budget=300, K=50, lr=0.01,  bs=32,  epochs=2, mu=0.01,
                                central_epochs=60),
    ("mitbih", "tiny"):    dict(rounds=400, budget=100, K=6,  lr=0.001, bs=32,  epochs=2, mu=0.01,
                                central_epochs=20),
    ("mitbih", "resnet"):  dict(rounds=100, budget=100, K=6,  lr=0.01,  bs=32,  epochs=2, mu=0.01,
                                central_epochs=20),
    ("icentia11k", "tiny"):   dict(rounds=400, budget=100, K=30, lr=0.001, bs=256, epochs=2, mu=0.01,
                                   central_epochs=5),
    ("icentia11k", "resnet"): dict(rounds=100, budget=100, K=30, lr=0.01,  bs=256, epochs=2, mu=0.01,
                                   central_epochs=5),
    ("femnist", "compact"): dict(rounds=300, budget=300, K=50, lr=0.01,  bs=32,  epochs=2, mu=0.01,
                                 central_epochs=10),
    ("femnist", "resnet"):  dict(rounds=600, budget=600, K=50, lr=0.001, bs=32,  epochs=2, mu=0.01,
                                 central_epochs=10),
}


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_domain(domain, data_dir):
    """Returns (clients, n_classes, input_shape, model_builders)."""
    if domain == "ptbxl":
        from data_ptbxl import load_ptbxl
        _, clients = load_ptbxl(data_dir, max_records=None)
        clients = [c for c in clients if c["n_records"] >= 2]
        if len(clients) > 2000:
            clients = random.Random(42).sample(clients, 2000)
        for c in clients:
            c["group"] = str(c["patient_id"])
        n_classes, shape = 5, (12, 1000)
        models = {"resnet": lambda: ResNet1D_PTB(n_leads=12, n_classes=5)}
    elif domain == "mitbih":
        from data_mitbih import load_mitbih
        meta, clients = load_mitbih(data_dir)
        for c in clients:
            rid = str(c["patient_id"])
            c["group"] = "201+202" if rid in ("201", "202") else rid
        n_classes, shape = 5, (2, meta["window_len"])
        models = {"tiny": lambda: TinyCNN_PTB(n_leads=2, n_classes=5),
                  "resnet": lambda: ResNet1D_PTB(n_leads=2, n_classes=5)}
    elif domain == "icentia11k":
        from data_icentia11k import load_icentia11k
        meta, clients = load_icentia11k(data_dir)
        for c in clients:
            c["group"] = str(c["patient_id"])
        n_classes, shape = 4, (1, meta["window_len"])
        models = {"tiny": lambda: TinyCNN_PTB(n_leads=1, n_classes=4),
                  "resnet": lambda: ResNet1D_PTB(n_leads=1, n_classes=4)}
    elif domain == "femnist":
        _, clients = load_femnist_auto(data_dir)
        for c in clients:
            c["group"] = str(c["writer_id"])
        n_classes, shape = 62, (1, 28, 28)
        models = {"compact": lambda: CompactCNN_FEMNIST(n_classes=62),
                  "resnet": lambda: ResNet2D_FEMNIST(n_classes=62)}
    else:
        raise ValueError(domain)
    clients = [c for c in clients if len(c["y"]) > 0]
    for c in clients:
        c["X"] = torch.as_tensor(np.asarray(c["X"]), dtype=torch.float32)
        c["y"] = torch.as_tensor(np.asarray(c["y"]), dtype=torch.long)
    return clients, n_classes, shape, models


def fold_of_groups(groups):
    """Deterministic assignment of subject groups to N_FOLDS folds."""
    uniq = sorted(set(groups))
    random.Random(FOLD_SEED).shuffle(uniq)
    return {g: i % N_FOLDS for i, g in enumerate(uniq)}


def split_clients(clients, fold):
    fmap = fold_of_groups([c["group"] for c in clients])
    train = [c for c in clients if fmap[c["group"]] != fold]
    test = [c for c in clients if fmap[c["group"]] == fold]
    return train, test


def eval_subsample(X, y, n_classes, seed):
    """Fixed, class-floored subsample of at most EVAL_CAP held-out samples."""
    n = len(y)
    if n <= EVAL_CAP:
        return torch.arange(n)
    g = torch.Generator().manual_seed(seed)
    chosen = []
    for k in range(n_classes):
        idx = torch.nonzero(y == k).flatten()
        if len(idx):
            take = min(len(idx), EVAL_CLASS_FLOOR)
            chosen.append(idx[torch.randperm(len(idx), generator=g)[:take]])
    floor_idx = torch.cat(chosen) if chosen else torch.empty(0, dtype=torch.long)
    mask = torch.ones(n, dtype=torch.bool)
    mask[floor_idx] = False
    rest = torch.nonzero(mask).flatten()
    need = max(0, EVAL_CAP - len(floor_idx))
    extra = rest[torch.randperm(len(rest), generator=g)[:need]]
    return torch.sort(torch.cat([floor_idx, extra])).values


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
@torch.no_grad()
def predict(model, X, device, batch=1024):
    model.eval()
    outs = []
    for i in range(0, len(X), batch):
        outs.append(model(X[i:i + batch].to(device, non_blocking=True)).float().cpu())
    return torch.cat(outs)


def confusion(logits, y, n_classes):
    pred = logits.argmax(1)
    cm = torch.zeros(n_classes, n_classes, dtype=torch.long)
    cm.index_put_((y, pred), torch.ones_like(y), accumulate=True)
    return cm


def summarise(cm):
    cm = cm.double()
    support = cm.sum(1)
    present = support > 0
    tp = torch.diag(cm)
    recall = torch.where(present, tp / support.clamp(min=1), torch.zeros_like(tp))
    predicted = cm.sum(0)
    precision = torch.where(predicted > 0, tp / predicted.clamp(min=1), torch.zeros_like(tp))
    f1 = torch.where(precision + recall > 0, 2 * precision * recall / (precision + recall),
                     torch.zeros_like(tp))
    return {
        "acc": float(tp.sum() / cm.sum()),
        "balanced_acc": float(recall[present].mean()),
        "macro_f1": float(f1[present].mean()),
        "n_classes_present": int(present.sum()),
    }


def macro_auroc(logits, y):
    try:
        from sklearn.metrics import roc_auc_score
    except ImportError:
        return None
    probs = torch.softmax(logits, 1).numpy()
    yy = y.numpy()
    present = np.unique(yy)
    if len(present) < 2:
        return None
    aucs = []
    for k in present:
        pos = (yy == k).astype(int)
        if 0 < pos.sum() < len(pos):
            aucs.append(roc_auc_score(pos, probs[:, k]))
    return float(np.mean(aucs)) if aucs else None


def full_eval(model, X, y, n_classes, device):
    logits = predict(model, X, device)
    out = summarise(confusion(logits, y, n_classes))
    out["auroc_macro_ovr"] = macro_auroc(logits, y)
    out["confusion"] = confusion(logits, y, n_classes).tolist()
    return out


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def local_train(model, X, y, global_state, mu, epochs, lr, bs, device):
    """FedProx local update. Returns (state_dict on CPU, samples processed)."""
    model.load_state_dict(global_state)
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    anchor = [p.detach().clone() for p in model.parameters()]
    n = len(y)
    processed = 0
    for _ in range(epochs):
        perm = torch.randperm(n, device=X.device)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            xb = X[idx].to(device, non_blocking=True)
            yb = y[idx].to(device, non_blocking=True)
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            if mu > 0:
                loss = loss + (mu / 2.0) * sum(((p - a) ** 2).sum()
                                               for p, a in zip(model.parameters(), anchor))
            loss.backward()
            opt.step()
            processed += len(idx)
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}, processed


def run_fl(cfg, train, n_classes, shape, model_fn, Xe, ye, Xf, yf, Xtr, ytr, seed, device):
    rng = random.Random(seed)
    torch.manual_seed(seed)
    model = model_fn().to(device)
    global_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    fwd = count_forward_flops(model, shape)            # per sample
    tiers = [["low", "medium", "high"][i % 3] for i in range(len(train))]
    n_params = sum(p.numel() for p in model.parameters())
    # Elements kept by per-tensor top-k at SPARSE_FRAC (same rule as
    # fl_harness.topk_sparsify, ties aside).
    sparse_nnz = sum(min(v.numel(), max(1, int(v.numel() * SPARSE_FRAC)))
                     for v in global_state.values())

    history, full = [], {}
    tot_cr, tot_samples, tot_sparse = 0, 0, 0
    for t in range(cfg["rounds"]):
        available = [i for i in range(len(train)) if rng.random() < PARTICIPATION_P]
        cands = []
        model.load_state_dict(global_state)
        model.eval()
        with torch.no_grad():
            for i in available:
                xb = train[i]["X"][:8].to(device)
                yb = train[i]["y"][:8].to(device)
                du = float(F.cross_entropy(model(xb), yb))
                cands.append(Candidate(cid=i, data_utility=du,
                                       system_utility=1.0 / TIER_ENERGY_MULT[tiers[i]],
                                       marginal_energy_J=TIER_ENERGY_MULT[tiers[i]],
                                       grid_intensity=0.156,
                                       label=int(train[i]["y"][0])))
        chosen = POLICIES[POLICY](cands, min(cfg["K"], len(cands)), rng) if cands else []
        states, weights, samples_round = [], [], []
        for i in chosen:
            st, proc = local_train(model, train[i]["X"], train[i]["y"], global_state,
                                   cfg["mu"], cfg["epochs"], cfg["lr"], cfg["bs"], device)
            states.append(st)
            weights.append(len(train[i]["y"]))
            samples_round.append(proc)
            tot_sparse += sparse_payload_bytes(sparse_nnz)
        if states:
            global_state = fedavg(states, weights)
        tot_cr += len(states)
        tot_samples += sum(samples_round)

        model.load_state_dict(global_state)
        rec = summarise(confusion(predict(model, Xe, device), ye, n_classes))
        rec.update(round=t + 1, n_available=len(available), n_trained=len(states),
                   samples=int(sum(samples_round)))
        history.append(rec)
        if t + 1 in (cfg["budget"], cfg["rounds"]):
            full[str(t + 1)] = full_eval(model, Xf, yf, n_classes, device)
            full[str(t + 1)]["train_pool"] = summarise(
                confusion(predict(model, Xtr, device), ytr, n_classes))

    return {
        "history": history, "full_eval": full,
        "accounting": {
            "rounds": cfg["rounds"], "budget": cfg["budget"],
            "client_rounds": tot_cr,
            "mean_participants": tot_cr / cfg["rounds"],
            "participants_by_round": [h["n_trained"] for h in history],
            "fwd_flops_per_sample": fwd,
            "train_flops_per_client_round": TRAIN_FLOP_MULTIPLIER * fwd * tot_samples / max(tot_cr, 1),
            "samples_per_client_round": tot_samples / max(tot_cr, 1),
            "n_params": n_params,
            "dense_update_MB": model_bytes(global_state) / 1e6,
            "sparse_update_MB": tot_sparse / max(tot_cr, 1) / 1e6,
        },
    }


def gpu_energy_mJ():
    try:
        import pynvml
        pynvml.nvmlInit()
        idx = int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0])
        h = pynvml.nvmlDeviceGetHandleByIndex(idx)
        return int(pynvml.nvmlDeviceGetTotalEnergyConsumption(h))
    except Exception:
        return None


def run_central(cfg, train, n_classes, shape, model_fn, Xe, ye, Xf, yf, seed, device):
    torch.manual_seed(seed)
    X = torch.cat([c["X"] for c in train])
    y = torch.cat([c["y"] for c in train])
    if device.type == "cuda":
        X, y = X.to(device), y.to(device)
    model = model_fn().to(device)
    fwd = count_forward_flops(model, shape)
    opt = torch.optim.SGD(model.parameters(), lr=cfg["lr"])
    n = len(y)
    steps_per_epoch = math.ceil(n / cfg["bs"])
    eval_every = max(1, steps_per_epoch // 10)
    history, processed, step = [], 0, 0
    e0, t0 = gpu_energy_mJ(), time.time()
    for ep in range(cfg["central_epochs"]):
        perm = torch.randperm(n, device=X.device)
        for i in range(0, n, cfg["bs"]):
            model.train()
            idx = perm[i:i + cfg["bs"]]
            opt.zero_grad()
            F.cross_entropy(model(X[idx]), y[idx]).backward()
            opt.step()
            processed += len(idx)
            step += 1
            if cfg.get("smoke_steps") and step >= cfg["smoke_steps"]:
                break
            if step % eval_every == 0 or (ep == cfg["central_epochs"] - 1 and i + cfg["bs"] >= n):
                rec = summarise(confusion(predict(model, Xe, device), ye, n_classes))
                e = gpu_energy_mJ()
                rec.update(step=step, epoch=step / steps_per_epoch, samples=processed,
                           train_flops=TRAIN_FLOP_MULTIPLIER * fwd * processed,
                           wall_s=time.time() - t0,
                           gpu_energy_J=(e - e0) / 1000.0 if (e is not None and e0 is not None) else None)
                history.append(rec)
    if not history:
        rec = summarise(confusion(predict(model, Xe, device), ye, n_classes))
        rec.update(step=step, epoch=step / steps_per_epoch, samples=processed,
                   train_flops=TRAIN_FLOP_MULTIPLIER * fwd * processed,
                   wall_s=time.time() - t0, gpu_energy_J=None)
        history.append(rec)
    return {"history": history,
            "full_eval": {"final": full_eval(model, Xf, yf, n_classes, device)},
            "accounting": {"fwd_flops_per_sample": fwd, "train_samples": n,
                           "steps_per_epoch": steps_per_epoch, "eval_every_steps": eval_every,
                           "n_params": sum(p.numel() for p in model.parameters())}}


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=["ptbxl", "mitbih", "icentia11k", "femnist"])
    ap.add_argument("--model", required=True, choices=["tiny", "resnet", "compact"])
    ap.add_argument("--mode", required=True, choices=["fl", "central"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--smoke", action="store_true",
                    help="two rounds / a few centralised steps, for a pre-flight check")
    args = ap.parse_args()

    cfg = dict(CONFIG[(args.domain, args.model)])
    if args.smoke:
        cfg.update(rounds=2, budget=2, central_epochs=1, smoke_steps=20)
    fold = args.seed % N_FOLDS
    out = os.path.join(args.out_dir, args.domain, args.model, args.mode)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"seed{args.seed:02d}.json")
    if os.path.exists(path):
        print(f"exists, skipping: {path}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    clients, n_classes, shape, models = load_domain(args.domain, args.data_dir)
    train, test = split_clients(clients, fold)
    Xf = torch.cat([c["X"] for c in test])
    yf = torch.cat([c["y"] for c in test])
    sub = eval_subsample(Xf, yf, n_classes, seed=99 + fold)
    Xe, ye = Xf[sub], yf[sub]
    ytr_all = torch.cat([c["y"] for c in train])
    tsub = eval_subsample(None, ytr_all, n_classes, seed=199 + fold)
    offsets = np.cumsum([0] + [len(c["y"]) for c in train])
    owner = np.searchsorted(offsets, tsub.numpy(), side="right") - 1
    Xtr = torch.stack([train[o]["X"][int(i - offsets[o])] for o, i in zip(owner, tsub.numpy())])
    ytr = ytr_all[tsub]
    if device.type == "cuda":
        for c in train:
            c["X"], c["y"] = c["X"].to(device), c["y"].to(device)

    test_counts = torch.bincount(yf, minlength=n_classes)
    train_counts = torch.bincount(ytr_all, minlength=n_classes)
    t0 = time.time()
    if args.mode == "fl":
        res = run_fl(cfg, train, n_classes, shape, models[args.model],
                     Xe, ye, Xf, yf, Xtr, ytr, args.seed, device)
    else:
        res = run_central(cfg, train, n_classes, shape, models[args.model],
                          Xe, ye, Xf, yf, args.seed, device)
    res.update({
        "domain": args.domain, "model": args.model, "mode": args.mode,
        "seed": args.seed, "fold": fold, "config": cfg, "policy": POLICY,
        "participation_p": PARTICIPATION_P, "sparse_frac": SPARSE_FRAC,
        "split": {"n_train_clients": len(train), "n_test_clients": len(test),
                  "train_groups": sorted({c["group"] for c in train}),
                  "test_groups": sorted({c["group"] for c in test}),
                  "n_test_samples": int(len(yf)), "n_eval_subsample": int(len(ye))},
        "class_counts_test": test_counts.tolist(),
        "class_counts_train": train_counts.tolist(),
        "majority_baseline_test": float(test_counts.max() / test_counts.sum()),
        "chance_balanced_acc": 1.0 / int((test_counts > 0).sum()),
        "elapsed_s": time.time() - t0,
        "software": {"torch": torch.__version__,
                     "cuda": torch.version.cuda,
                     "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"},
    })
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f)
    os.replace(tmp, path)
    print(f"wrote {path}  ({res['elapsed_s']:.0f}s)")


if __name__ == "__main__":
    main()
