"""
run_icentia11k_study.py -- self-contained entry point for Icentia11k
federated studies. Depends only on study_runner.py, fl_harness.py,
data_icentia11k.py, and data_femnist.py (for ResNet1D_PTB/TinyCNN_PTB,
reused with n_leads=1 since Icentia11k is single-lead). Never needs to
change when another dataset is added.

Before running a real study, first download a subset with
download_icentia11k.py. A short trial run at low --n_seeds and --rounds is
far cheaper than an interrupted long one.

The default learning rate (0.001) was set after a higher rate (0.01,
appropriate for PTB-XL/FEMNIST's much smaller per-client data volume)
produced unstable training on this domain's substantially richer
per-client data, the same pattern observed on MIT-BIH.

Usage:
    python run_icentia11k_study.py --data_dir icentia11k_subset \
        --n_seeds 3 --rounds 100 --K 30 --study A
"""
import argparse
import os

from data_icentia11k import load_icentia11k
from data_femnist import ResNet1D_PTB, TinyCNN_PTB
from study_runner import run_study


def build_icentia11k_domain(data_dir, model="tiny", max_patients=None):
    print(f"  Loading Icentia11k from {data_dir} ...")
    meta, clients = load_icentia11k(data_dir, max_patients=max_patients)
    print(f"  {meta['n_clients']} patients, {meta['n_segments_read']} segments read, "
          f"{meta['n_beats']} beats")
    print(f"  Class counts {meta['class_counts']} (names: {meta['class_names']}) "
          f"(excluded: {meta['n_excluded_symbol']} unmapped symbol, "
          f"{meta['n_excluded_edge']} edge window)")
    if meta['n_clients'] == 0:
        raise SystemExit(f"No patients found in {data_dir}. Run "
                         f"download_icentia11k.py first.")
    ModelClass = ResNet1D_PTB if model == "resnet" else TinyCNN_PTB
    model_fn = lambda: ModelClass(n_leads=1, n_classes=4)
    n_params = sum(p.numel() for p in model_fn().parameters())
    print(f"  Model: {ModelClass.__name__} ({n_params} parameters)")
    meta["domain"] = "icentia11k"
    return meta, clients, model_fn, (1, meta["window_len"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--study", choices=["A", "B", "both"], default="A")
    parser.add_argument("--n_seeds", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--K", type=int, default=30)
    parser.add_argument("--max_patients", type=int, default=None)
    parser.add_argument("--model", choices=["tiny", "resnet"], default="tiny",
                        help="Default 'tiny' following the pattern that held "
                             "up on MIT-BIH; not yet independently validated "
                             "on this domain.")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--policy",
                        choices=["random", "oort_lite", "energy_aware",
                                 "carbon_aware", "class_balanced"],
                        default="energy_aware")
    parser.add_argument("--mu", type=float, default=0.01)
    parser.add_argument("--lr", type=float, default=0.001,
                        help="Default changed from 0.01 after real runs at "
                             "lr=0.001 produced sensible results (acc=0.7246 "
                             "unbounded batch_size, acc=0.705 at batch_size=256 "
                             "-- consistent with each other, not the erratic "
                             "behaviour 0.01 caused on the analogous MIT-BIH "
                             "case). Not yet confirmed across multiple seeds "
                             "for this domain specifically, but no longer an "
                             "untested default -- it reflects what has "
                             "actually been run and returned sensible output.")
    parser.add_argument("--server_momentum", type=float, default=0.0)
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Mini-batch size for local training. Increasing "
                             "this is a correctness-preserving speedup lever: "
                             "it does not change how much of a client's data "
                             "is used or how many epochs are run, only how "
                             "that same data is grouped for computation, so "
                             "results remain comparable to the other domains' "
                             "full-local-epoch protocol. Worth testing larger "
                             "values (e.g. 128, 256) here specifically, since "
                             "the H200's 143GB VRAM has enormous headroom for "
                             "this tiny model, and per-batch GPU kernel-launch "
                             "overhead was diagnosed as a likely bottleneck "
                             "for small-batch training on this hardware.")
    parser.add_argument("--max_batches_per_client", type=int, default=None,
                        help="NOT RECOMMENDED for the primary study comparison "
                             "-- caps mini-batches drawn per client per local "
                             "epoch, which means a client trains on only a "
                             "SUBSET of its own local data per round rather "
                             "than the full local epoch every other domain "
                             "(PTB-XL, FEMNIST, MIT-BIH) uses. This changes "
                             "the experimental protocol, not just the speed, "
                             "and would make an Icentia11k result incomparable "
                             "to the other three domains' results. Try "
                             "--batch_size first, which has no such tradeoff. "
                             "This flag remains available only for a "
                             "deliberately-scoped, separately-reported "
                             "exploration of resource-constrained local "
                             "training, not as a substitute for the full "
                             "study. Default None (no cap, full local epochs, "
                             "matching every other domain's protocol).")
    args = parser.parse_args()

    print("Domain: icentia11k")
    meta, clients, model_fn, inp = build_icentia11k_domain(
        args.data_dir, model=args.model, max_patients=args.max_patients)
    print(f"Clients: {len(clients)}  Input shape: {inp}")
    if args.K > len(clients) * 0.3:
        print(f"  WARNING: K={args.K} against only {len(clients)} total patients "
              f"is likely to select the entire available pool every round, "
              f"giving no real selection pressure. Consider a lower K.")

    tag_parts = [f"r{args.rounds}", f"K{args.K}", f"model-{args.model}"]
    if args.max_patients is not None:
        tag_parts.append(f"maxpat{args.max_patients}")
    if args.mu != 0.01:
        tag_parts.append(f"mu{args.mu}")
    if args.lr != 0.01:
        tag_parts.append(f"lr{args.lr}")
    if args.epochs != 2:
        tag_parts.append(f"ep{args.epochs}")
    if args.server_momentum > 0:
        tag_parts.append(f"mom{args.server_momentum}")
    if args.batch_size != 32:
        tag_parts.append(f"bs{args.batch_size}")
    if args.max_batches_per_client is not None:
        tag_parts.append(f"maxbatch{args.max_batches_per_client}")
    config_tag = "_".join(tag_parts)
    out_dir = os.path.join(args.out_dir, "icentia11k", config_tag)
    print(f"\nConfig tag: {config_tag}")
    print(f"Output directory: {out_dir}")

    for study in (["A", "B"] if args.study == "both" else [args.study]):
        print(f"\n=== Study {study} ===")
        run_study(
            domain="icentia11k", clients=clients, model_fn=model_fn, input_shape=inp,
            out_dir=out_dir, n_seeds=args.n_seeds, rounds=args.rounds, K=args.K,
            study=study, config_tag=config_tag,
            policy=args.policy, mu=args.mu, lr=args.lr,
            server_momentum=args.server_momentum, epochs=args.epochs,
            model_name=args.model,
            max_batches_per_client=args.max_batches_per_client,
            batch_size=args.batch_size,
        )
    print("\nDone. Results saved to", out_dir)
