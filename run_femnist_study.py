"""
run_femnist_study.py -- self-contained entry point for FEMNIST federated
studies. Depends only on study_runner.py, fl_harness.py, and
data_femnist.py. Never needs to change when another dataset is added.

Usage:
    python run_femnist_study.py --data_dir femnist_tff --n_seeds 3 \
        --rounds 300 --K 50 --epochs 5 --study A
"""
import argparse
import os

from data_femnist import load_femnist_auto, CompactCNN_FEMNIST, ResNet2D_FEMNIST
from study_runner import run_study


def build_femnist_domain(data_dir, model="compact"):
    print(f"  Loading FEMNIST from {data_dir} ...")
    meta, clients = load_femnist_auto(data_dir)
    print(f"  {meta['n_clients']} writers, {meta['n_samples']} samples")
    if model == "resnet":
        model_fn = lambda: ResNet2D_FEMNIST(n_classes=62)
    else:
        model_fn = lambda: CompactCNN_FEMNIST(n_classes=62)
    meta["domain"] = "femnist"
    return meta, clients, model_fn, (1, 28, 28)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--study", choices=["A", "B", "both"], default="A")
    parser.add_argument("--n_seeds", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--K", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--model", choices=["compact", "resnet"], default="compact",
                        help="'compact' = CompactCNN_FEMNIST (428,350 params). "
                             "'resnet' = ResNet2D_FEMNIST (5,328,638 params). "
                             "CONFIRMED: at the default --lr, compact converges well "
                             "(0.516 mean, 3 seeds) but resnet fails badly (0.072, "
                             "one seed) -- loss plateaus/oscillates rather than "
                             "descending, the signature of a learning rate too "
                             "aggressive for a 12.4x larger model. Lowering to "
                             "--lr 0.001 and extending to --rounds 600 (the model "
                             "needs ~200 rounds before real descent begins, then "
                             "continues improving past round 300) recovers strong "
                             "convergence (0.546 mean, 3 seeds) -- statistically "
                             "indistinguishable from compact's result (t=1.21, not "
                             "significant) despite double the round budget, i.e. "
                             "capacity adds nothing further here once richness has "
                             "already resolved this domain's failure mode. If "
                             "reusing --model resnet for a NEW domain or dataset, "
                             "do not assume the default --lr/--rounds are adequate "
                             "-- this was learned the expensive way (a wasted ~90 "
                             "minute run) and a short timing/convergence probe "
                             "before committing to a full run is cheap insurance.")
    parser.add_argument("--policy",
                        choices=["random", "oort_lite", "energy_aware",
                                 "carbon_aware", "class_balanced"],
                        default="energy_aware")
    parser.add_argument("--mu", type=float, default=0.01)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--server_momentum", type=float, default=0.0)
    args = parser.parse_args()

    if args.model == "resnet" and args.lr >= 0.005:
        print(f"  WARNING: --model resnet with --lr {args.lr} -- this combination "
              f"is CONFIRMED to fail (0.072 acc at the 0.01 default, loss "
              f"plateaus rather than descending). --lr 0.001 is the confirmed "
              f"working value. Proceeding anyway, but expect a poor result "
              f"unless this is intentional (e.g. deliberately reproducing the "
              f"failure mode for the paper's record).")

    print("Domain: femnist")
    meta, clients, model_fn, inp = build_femnist_domain(args.data_dir, model=args.model)
    print(f"Clients: {len(clients)}  Input shape: {inp}")

    tag_parts = [f"r{args.rounds}", f"K{args.K}", f"model-{args.model}"]
    if args.mu != 0.01:
        tag_parts.append(f"mu{args.mu}")
    if args.lr != 0.01:
        tag_parts.append(f"lr{args.lr}")
    if args.epochs != 2:
        tag_parts.append(f"ep{args.epochs}")
    if args.server_momentum > 0:
        tag_parts.append(f"mom{args.server_momentum}")
    config_tag = "_".join(tag_parts)
    out_dir = os.path.join(args.out_dir, "femnist", config_tag)
    print(f"\nConfig tag: {config_tag}")
    print(f"Output directory: {out_dir}")

    for study in (["A", "B"] if args.study == "both" else [args.study]):
        print(f"\n=== Study {study} ===")
        run_study(
            domain="femnist", clients=clients, model_fn=model_fn, input_shape=inp,
            out_dir=out_dir, n_seeds=args.n_seeds, rounds=args.rounds, K=args.K,
            study=study, config_tag=config_tag,
            policy=args.policy, mu=args.mu, lr=args.lr,
            server_momentum=args.server_momentum, epochs=args.epochs,
            model_name=args.model,
        )
    print("\nDone. Results saved to", out_dir)
