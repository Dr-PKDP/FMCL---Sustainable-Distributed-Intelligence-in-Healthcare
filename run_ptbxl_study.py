"""
run_ptbxl_study.py -- self-contained entry point for PTB-XL federated
studies. Depends only on study_runner.py (shared engine), fl_harness.py
(shared FL algorithm), data_ptbxl.py, and data_femnist.py (for the model
classes). Never needs to change when support for another dataset is added
or changed -- see study_runner.py's docstring for why this split exists.

Usage:
    python run_ptbxl_study.py --data_dir PATH --n_seeds 3 --rounds 300 \
        --K 50 --min_records 2 --max_clients 2000 --study A

For the confirmed-converged configuration (as of 2026-08-02), use:
    --rounds 300 --K 50 --min_records 2 --max_clients 2000
"""
import argparse
import os

from data_ptbxl import load_ptbxl
from data_femnist import ResNet1D_PTB, ResNet1D_PTB_Large, TinyCNN_PTB
from study_runner import run_study


def build_ptbxl_domain(data_dir, compact=True, max_clients=500, model="resnet",
                       min_records=1):
    print(f"  Loading PTB-XL from {data_dir} (max {max_clients} patients, "
          f"min_records={min_records})...")
    meta, clients = load_ptbxl(data_dir, max_records=None)
    if min_records > 1:
        n_before = len(clients)
        clients = [c for c in clients if c["n_records"] >= min_records]
        print(f"  Filtered to patients with >={min_records} records: "
              f"{n_before} -> {len(clients)}")
    else:
        print(f"  {meta['n_clients']} patients, {meta['n_records']} records")
    if max_clients and len(clients) > max_clients:
        import random
        rng = random.Random(42)
        clients = rng.sample(clients, max_clients)
        print(f"  Subsampled to {len(clients)} patients")

    if model == "tiny":
        ModelClass = TinyCNN_PTB
    elif model == "large":
        ModelClass = ResNet1D_PTB_Large
    else:
        ModelClass = ResNet1D_PTB
    model_fn = lambda: ModelClass(n_leads=12, n_classes=5)
    n_params = sum(p.numel() for p in model_fn().parameters())
    print(f"  Model: {ModelClass.__name__} ({n_params} parameters)")
    meta["domain"] = "ptbxl"
    return meta, clients, model_fn, (12, 1000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--study", choices=["A", "B", "both"], default="A")
    parser.add_argument("--n_seeds", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--K", type=int, default=20)
    parser.add_argument("--max_clients", type=int, default=500)
    parser.add_argument("--min_records", type=int, default=1,
                        help="Only include patients with at least this many "
                             "records. 1 = no filter. 2 is the configuration "
                             "that resolved federated non-convergence; see "
                             "DATASET_EXPLORATION_RECORD.md.")
    parser.add_argument("--model", choices=["resnet", "tiny", "large"], default="resnet")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--policy",
                        choices=["random", "oort_lite", "energy_aware",
                                 "carbon_aware", "class_balanced"],
                        default="energy_aware")
    parser.add_argument("--mu", type=float, default=0.01)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--server_momentum", type=float, default=0.0)
    args = parser.parse_args()

    print("Domain: ptbxl")
    meta, clients, model_fn, inp = build_ptbxl_domain(
        args.data_dir, compact=(args.model != "large"),
        max_clients=args.max_clients, model=args.model,
        min_records=args.min_records)
    print(f"Clients: {len(clients)}  Input shape: {inp}")

    tag_parts = [f"r{args.rounds}", f"K{args.K}", f"model-{args.model}",
                f"minrec{args.min_records}", f"maxcl{args.max_clients}"]
    if args.mu != 0.01:
        tag_parts.append(f"mu{args.mu}")
    if args.lr != 0.01:
        tag_parts.append(f"lr{args.lr}")
    if args.epochs != 2:
        tag_parts.append(f"ep{args.epochs}")
    if args.server_momentum > 0:
        tag_parts.append(f"mom{args.server_momentum}")
    config_tag = "_".join(tag_parts)
    out_dir = os.path.join(args.out_dir, "ptbxl", config_tag)
    print(f"\nConfig tag: {config_tag}")
    print(f"Output directory: {out_dir}")

    for study in (["A", "B"] if args.study == "both" else [args.study]):
        print(f"\n=== Study {study} ===")
        run_study(
            domain="ptbxl", clients=clients, model_fn=model_fn, input_shape=inp,
            out_dir=out_dir, n_seeds=args.n_seeds, rounds=args.rounds, K=args.K,
            study=study, config_tag=config_tag,
            policy=args.policy, mu=args.mu, lr=args.lr,
            server_momentum=args.server_momentum, epochs=args.epochs,
            min_records=args.min_records, max_clients=args.max_clients,
            model_name=args.model,
        )
    print("\nDone. Results saved to", out_dir)
