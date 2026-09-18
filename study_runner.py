"""
study_runner.py -- the shared, domain-agnostic federated training engine
(fl_run, run_study). This is the ONE file every per-dataset script depends
on; it changes rarely, since it contains no dataset-specific logic at all.

Each dataset has its own self-contained entry-point script instead of a
shared multi-domain runner with a --domain flag:
    run_ptbxl_study.py, run_femnist_study.py, run_mitbih_study.py,
    run_icentia11k_study.py

This keeps each dataset's launch configuration self-contained and avoids
version drift between a dataset's runner script and the shared engine it
calls into. Only this file (study_runner.py) and fl_harness.py (the FL
algorithm itself: local_train, fedavg, evaluate, selection policies) are
genuinely shared, and both change only when the underlying algorithm
changes, not when a dataset is added.
"""
import json
import os
import random
import time

import torch
import torch.nn.functional as F

from fl_harness import (
    ClientState, local_train, fedavg, evaluate,
    Candidate, POLICIES,
    count_forward_flops, model_bytes, topk_sparsify, sparse_payload_bytes,
    TRAIN_FLOP_MULTIPLIER, TIER_ENERGY_MULT,
)
from engine import Params, account_all


# --------------------------------------------------------------------------
# One federated run, producing training history + lifecycle accounting
# --------------------------------------------------------------------------
def fl_run(clients, model_fn, input_shape,
           rounds, K, mu, policy_name, seed,
           sparsify_frac=0.3, epochs=2, lr=0.01, batch_size=32,
           participation_p=0.1, server_momentum=0.0,
           device=None, max_batches_per_client=None):
    # device=None auto-detects: CUDA if available, else CPU. Explicit
    # override accepted for testing/forcing CPU. This parameter did not
    # exist until the pipeline was moved to a GPU server and it was
    # discovered NO device-placement code existed anywhere in it -- every
    # prior run, on any machine, silently executed on CPU only.
    # (epochs default kept in signature for backward compatibility;
    """
    Returns {"history": [...], "lifecycle": {...}, "measured": {...}}
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = random.Random(seed)
    torch.manual_seed(seed)
    model = model_fn()
    global_state = {k: v.clone() for k, v in model.state_dict().items()}
    velocity = {k: torch.zeros_like(v) for k, v in global_state.items()}

    n_clients = len(clients)
    tiers = [["low", "medium", "high"][i % 3] for i in range(n_clients)]

    # Assemble tensors (done once per run to avoid repeated conversion)
    Xs, ys = [], []
    for c in clients:
        X = c["X"] if isinstance(c["X"], torch.Tensor) else torch.from_numpy(c["X"])
        y = c["y"] if isinstance(c["y"], torch.Tensor) else torch.from_numpy(c["y"])
        Xs.append(X); ys.append(y)

    # For large datasets, keep x_all as a list and cat lazily in evaluate
    # to avoid pre-allocating the full dataset tensor (OOM on PTB-XL)
    x_all = torch.cat(Xs[:min(len(Xs), 200)])   # cap at 200 clients for eval pool
    y_all = torch.cat(ys[:min(len(ys), 200)])

    # Build ClientState objects for the harness
    from fl_harness import ClientState
    cstates = [ClientState(cid=i, x=Xs[i], y=ys[i], device_tier=tiers[i])
               for i in range(n_clients)]

    # FLOPs and bytes measured from the first round, then held constant
    # (the model and batch size don't change)
    fwd_flops_per_sample = count_forward_flops(model, input_shape)
    dense_bytes = model_bytes(global_state)

    history = []
    total_client_rounds = 0
    total_flops = 0
    total_bytes = 0

    for t in range(rounds):
        available = [c for c in cstates if rng.random() < participation_p]
        if len(available) < 2:
            available = cstates[:2]

        cands = []
        for c in available:
            with torch.no_grad():
                model.load_state_dict(global_state)
                model.to(device)
                if c.x.shape[0] == 0:
                    du = 0.0
                else:
                    xb = c.x[:min(8, c.x.shape[0])].to(device, non_blocking=True)
                    out = model(xb)
                    yb = c.y[:min(8, c.y.shape[0])].to(device, non_blocking=True)
                    du = float(F.cross_entropy(out, yb))
            su = 1.0 / TIER_ENERGY_MULT[c.device_tier]
            me = TIER_ENERGY_MULT[c.device_tier]
            lab = int(c.y[0].item()) if c.y.shape[0] > 0 else -1
            cands.append(Candidate(cid=c.cid, data_utility=du, system_utility=su,
                                   marginal_energy_J=me, grid_intensity=0.156,
                                   label=lab))

        k = min(K, len(cands))
        selected_ids = set(POLICIES[policy_name](cands, k, rng))
        selected = [c for c in available if c.cid in selected_ids]

        states, weights = [], []
        for c in selected:
            if c.x.shape[0] == 0:
                continue
            new_state, _, fwd_fl, _ = local_train(
                model, c, global_state, mu=mu, epochs=epochs,
                lr=lr, batch_size=batch_size, device=device,
                max_batches_per_client=max_batches_per_client)
            # Sparsify ONLY to count what a real sparse encoding would
            # transmit (bytes/energy accounting). The dense, un-sparsified
            # new_state is what actually gets aggregated and carried
            # forward as the next round's global model -- feeding the
            # zeroed sparse_state into fedavg() here previously destroyed
            # ~70% of the model's weights every single round and was the
            # root cause of every non-convergence result in this study.
            _, nnz = topk_sparsify(new_state, sparsify_frac)
            states.append(new_state)
            weights.append(int(c.x.shape[0]))
            n_batches = max(1, c.x.shape[0] // batch_size) * epochs
            total_flops += fwd_fl * TRAIN_FLOP_MULTIPLIER * n_batches
            total_bytes += sparse_payload_bytes(nnz) * 2
            total_client_rounds += 1

        if states:
            new_global = fedavg(states, weights)
            if server_momentum > 0:
                # FedAvgM: carry inertia across rounds at the server, so a
                # single round's plurality-vote-like aggregate cannot fully
                # determine the model on its own -- added specifically to
                # counter observed round-to-round oscillation between
                # single-class-collapse predictions under extreme
                # per-client label skew.
                for k in global_state:
                    if global_state[k].dtype.is_floating_point:
                        delta = new_global[k] - global_state[k]
                        velocity[k] = server_momentum * velocity[k] + delta
                        global_state[k] = global_state[k] + velocity[k]
                    else:
                        global_state[k] = new_global[k]
            else:
                global_state = new_global

        # Evaluate every 5 rounds to save time on large datasets
        if t % 5 == 0 or t == rounds - 1:
            loss, acc = evaluate(model, global_state, x_all, y_all, device=device)
        else:
            loss, acc = history[-1]["loss"], history[-1]["acc"]

        history.append({"round": t, "loss": loss, "acc": acc,
                        "n_selected": len(selected)})

    # Measured quantities for the engine
    fpc = total_flops / max(total_client_rounds, 1)
    upload_mb = (total_bytes / max(total_client_rounds, 1) / 2) / 1e6

    p_eng = Params(
        rounds=rounds,
        clients_per_round=K,
        flops_per_client_round=fpc,
        upload_MB=upload_mb,
        download_MB=upload_mb,
    )
    lifecycle = {arch: {k: float(v) for k, v in r.items()}
                 for arch, r in account_all(p_eng).items()}

    return {
        "history": history,
        "lifecycle": lifecycle,
        "measured": {
            "flops_per_client_round": fpc,
            "upload_MB": upload_mb,
            "total_client_rounds": total_client_rounds,
            "dense_model_MB": dense_bytes / 1e6,
            "sparsify_frac": sparsify_frac,
        },
        "config": {
            "rounds": rounds, "K": K, "mu": mu, "policy": policy_name,
            "seed": seed, "epochs": epochs, "lr": lr,
        },
    }


# --------------------------------------------------------------------------
# Study runner
# --------------------------------------------------------------------------
def run_study(domain, clients, model_fn, input_shape,
              out_dir, n_seeds=20, rounds=100, K=50,
              study="A", config_tag="",
              policy="energy_aware", mu=0.01, lr=0.01,
              server_momentum=0.0, epochs=2,
              min_records=1, max_clients=None, model_name="resnet",
              max_batches_per_client=None, batch_size=32):
    """
    Generic study runner shared across all domains. Every domain-specific
    entry point script (run_ptbxl_study.py, run_femnist_study.py,
    run_mitbih_study.py, ...) calls this with its own parsed arguments
    passed explicitly, rather than this function reaching into a global
    `args` object. Explicit parameters make the dependency visible and
    keep each entry-point script fully self-contained.
    """
    os.makedirs(out_dir, exist_ok=True)
    results = []

    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if _device.type == "cuda":
        print(f"Device: CUDA ({torch.cuda.get_device_name(0)}, "
              f"{torch.cuda.device_count()} GPU(s) visible)")
    else:
        print("Device: CPU (no CUDA GPU detected)")

    if study == "A":
        # Fixed policy (energy_aware = best sustainability policy from plan)
        # Repeated across seeds to get distributions
        configs = [{"policy": policy, "mu": mu}]
    else:
        # Study B: all 4 policies, fewer seeds to keep runtime manageable
        n_seeds = min(n_seeds, 5)
        configs = [
            {"policy": "random",       "mu": 0.0},
            {"policy": "oort_lite",    "mu": 0.0},
            {"policy": "energy_aware", "mu": 0.01},
            {"policy": "carbon_aware", "mu": 0.0},
        ]

    for cfg in configs:
        policy = cfg["policy"]
        print(f"\n  Policy: {policy}  (mu={cfg['mu']})")
        for seed in range(n_seeds):
            fname = f"study{study}_{domain}_{policy}_seed{seed:02d}.json"
            fpath = os.path.join(out_dir, fname)
            if os.path.exists(fpath):
                # Skip seeds already completed in an earlier session, so
                # multi-session accumulation (running the same command again
                # later to add more seeds) does not redo already-paid-for
                # GPU time. A restart previously redid every seed from 0 and
                # silently overwrote existing results with a (deterministic,
                # so identical, but wasted) recomputation.
                try:
                    with open(fpath) as f:
                        existing = json.load(f)
                    acc = existing["history"][-1]["acc"]
                    print(f"    seed {seed:2d}  [already complete, skipping] acc={acc:.3f}")
                    results.append(existing)
                except Exception:
                    print(f"    seed {seed:2d}  [existing file unreadable, rerunning]")
                else:
                    continue
            t0 = time.time()
            result = fl_run(
                clients, model_fn, input_shape,
                rounds=rounds, K=K, mu=cfg["mu"],
                policy_name=policy, seed=seed,
                server_momentum=server_momentum,
                epochs=epochs, lr=lr,
                max_batches_per_client=max_batches_per_client,
                batch_size=batch_size,
            )
            result["domain"] = domain
            result["study"] = study
            result["config_tag"] = config_tag
            result["run_args"] = {
                "rounds": rounds, "K": K, "min_records": min_records,
                "max_clients": max_clients,
                "model": model_name,
                "epochs": epochs,
                "server_momentum": server_momentum,
            }
            elapsed = time.time() - t0
            final = result["history"][-1]
            fmcl_gwp = result["lifecycle"]["FMCL"]["GWP100_kg_CO2e"]
            edge_gwp = result["lifecycle"]["EDGE"]["GWP100_kg_CO2e"]
            print(f"    seed {seed:2d}  acc={final['acc']:.3f}  "
                  f"FMCL={fmcl_gwp:.3f} kg  EDGE={edge_gwp:.1f} kg  "
                  f"({elapsed:.0f}s)")
            results.append(result)

            fname = f"study{study}_{domain}_{policy}_seed{seed:02d}.json"
            with open(os.path.join(out_dir, fname), "w") as f:
                json.dump(result, f)

    return results


