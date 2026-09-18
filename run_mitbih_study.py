"""
run_mitbih_study.py -- self-contained entry point for MIT-BIH federated
studies. Depends only on study_runner.py, fl_harness.py, data_mitbih.py,
and data_femnist.py (for the ResNet1D_PTB model class, reused with
n_leads=2). Never needs to change when another dataset is added.

MIT-BIH has only ~44-47 total patients (far fewer than PTB-XL or FEMNIST),
so --K should be set much lower than the 50 typically used elsewhere --
something in the 4-10 range, or K will simply select the entire available
pool every round with no real selection pressure, given the default
participation_p=0.1 makes only ~4-5 patients available per round at this
population size.

Usage:
    python run_mitbih_study.py --data_dir PATH_TO_MITBIH --n_seeds 3 \
        --rounds 100 --K 6 --study A
"""
import argparse
import os

from data_mitbih import load_mitbih
from data_femnist import ResNet1D_PTB, TinyCNN_PTB
from study_runner import run_study


def build_mitbih_domain(data_dir, model="tiny"):
    print(f"  Loading MIT-BIH from {data_dir} ...")
    meta, clients = load_mitbih(data_dir)
    print(f"  {meta['n_clients']} patients, {meta['n_beats']} beats "
          f"(excluded: {meta['n_excluded_symbol']} unmapped symbol, "
          f"{meta['n_excluded_edge']} edge window)")
    if meta['n_clients'] < 44:
        print(f"  NOTE: expected up to 44-47 patients (48 records minus paced "
              f"exclusions); found {meta['n_clients']}. If this is far below "
              f"44, some record files may be missing from {data_dir} -- check "
              f"the download before treating results as representative.")
    # Default is "tiny": confirmed stable (holds above baseline every
    # checkpoint from round 5 onward) at lr=0.001 during diagnostics.
    # ResNet at the same lr was not tested to convergence; at lr=0.01 it
    # showed periodic catastrophic collapse (round 25, round 95 in the
    # diagnostic trajectory). Available via --model resnet if wanted.
    ModelClass = ResNet1D_PTB if model == "resnet" else TinyCNN_PTB
    model_fn = lambda: ModelClass(n_leads=2, n_classes=5)
    n_params = sum(p.numel() for p in model_fn().parameters())
    print(f"  Model: {ModelClass.__name__} ({n_params} parameters)")
    meta["domain"] = "mitbih"
    return meta, clients, model_fn, (2, meta["window_len"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--out_dir", default="results")
    parser.add_argument("--study", choices=["A", "B", "both"], default="A")
    parser.add_argument("--n_seeds", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--K", type=int, default=6,
                        help="Keep this low -- see module docstring. "
                             "Default 6, appropriate for a ~44-patient pool.")
    parser.add_argument("--model", choices=["tiny", "resnet"], default="tiny",
                        help="Default 'tiny' -- the confirmed-stable choice at "
                             "lr=0.001. 'resnet' is available but was not "
                             "validated to convergence; expect possible "
                             "instability if selected.")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--policy",
                        choices=["random", "oort_lite", "energy_aware",
                                 "carbon_aware", "class_balanced"],
                        default="energy_aware")
    parser.add_argument("--mu", type=float, default=0.01)
    parser.add_argument("--lr", type=float, default=0.001,
                        help="Default changed from the 0.01 used for PTB-XL/"
                             "FEMNIST after diagnostics showed MIT-BIH's much "
                             "richer per-client data (~2,300 beats/patient vs "
                             "PTB-XL's ~1) causes training instability and "
                             "periodic collapse at 0.01. Confirmed stable "
                             "convergence at 0.001 across a full trajectory "
                             "check before this became the default.")
    parser.add_argument("--server_momentum", type=float, default=0.0)
    args = parser.parse_args()

    print("Domain: mitbih")
    meta, clients, model_fn, inp = build_mitbih_domain(args.data_dir, model=args.model)
    print(f"Clients: {len(clients)}  Input shape: {inp}")
    if args.K > len(clients) * 0.3:
        print(f"  WARNING: K={args.K} against only {len(clients)} total patients "
              f"is likely to select the entire available pool every round, "
              f"giving no real selection pressure. Consider a lower K.")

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
    out_dir = os.path.join(args.out_dir, "mitbih", config_tag)
    print(f"\nConfig tag: {config_tag}")
    print(f"Output directory: {out_dir}")

    for study in (["A", "B"] if args.study == "both" else [args.study]):
        print(f"\n=== Study {study} ===")
        run_study(
            domain="mitbih", clients=clients, model_fn=model_fn, input_shape=inp,
            out_dir=out_dir, n_seeds=args.n_seeds, rounds=args.rounds, K=args.K,
            study=study, config_tag=config_tag,
            policy=args.policy, mu=args.mu, lr=args.lr,
            server_momentum=args.server_momentum, epochs=args.epochs,
            model_name=args.model,
        )
    print("\nDone. Results saved to", out_dir)
