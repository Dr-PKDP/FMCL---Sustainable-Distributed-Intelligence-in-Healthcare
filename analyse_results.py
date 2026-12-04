"""
Builds every number, table and figure of the revised results from the
per-run JSON files written by run_study.py.

  python analyse_results.py --results results --out analysis

Without --results, campaign descriptors are computed analytically from the
dataset statistics and only the accounting outputs are produced.
"""
import argparse, glob, json, math, os
from dataclasses import replace
import numpy as np
from scipy import stats

from accounting import Campaign, Params, account_all, account_fmcl, account_edge, account_cloud, crossover_rounds
from uncertainty import PRIORS, NAMES, mc, params_from

ORDER = [("ptbxl", "resnet"), ("mitbih", "tiny"), ("mitbih", "resnet"), ("icentia11k", "tiny"),
         ("icentia11k", "resnet"), ("femnist", "compact"), ("femnist", "resnet")]
LABEL = {("ptbxl", "resnet"): ("PTB-XL", "ResNet1D_PTB"), ("mitbih", "tiny"): ("MIT-BIH", "TinyCNN"),
         ("mitbih", "resnet"): ("MIT-BIH", "ResNet1D_PTB"), ("icentia11k", "tiny"): ("Icentia11k", "TinyCNN"),
         ("icentia11k", "resnet"): ("Icentia11k", "ResNet1D_PTB"), ("femnist", "compact"): ("FEMNIST", "CompactCNN"),
         ("femnist", "resnet"): ("FEMNIST", "ResNet2D_FEMNIST")}
INPUT_SIZE = {"ptbxl": 12 * 1000, "mitbih": 2 * 300, "icentia11k": 200, "femnist": 784}
BS = {"icentia11k": 256}
EPOCHS = 2
TARGET_FRACTION = 0.9
WINDOW = 5


# --------------------------------------------------------------------------- campaigns
def analytic_campaigns():
    from scipy.stats import binom
    def e_min(K, N, p=0.1):
        return sum(min(K, x) * binom.pmf(x, N, p) for x in range(N + 1))
    spec = {  # T, K, N clients, mean samples/client, fwd/sample, params, total samples
        ("ptbxl", "resnet"): (300, 50, 2000, 2.4, 711.17e6, 357573, 4800),
        ("mitbih", "tiny"): (100, 6, 44, 2288, 53104, 749, 100688),
        ("mitbih", "resnet"): (100, 6, 44, 2288, 207.59e6, 347973, 100688),
        ("icentia11k", "tiny"): (100, 30, 300, 16360, 23712, 620, 4908000),
        ("icentia11k", "resnet"): (100, 30, 300, 16360, 138.01e6, 346948, 4908000),
        ("femnist", "compact"): (300, 50, 3400, 197.5, 8.4956e6, 428350, 671585),
        ("femnist", "resnet"): (600, 50, 3400, 197.5, 8.3263e9, 5328638, 671585)}
    out = {}
    for key, (T, K, N, n, fwd, P, S) in spec.items():
        bs = BS.get(key[0], 32)
        out[key] = Campaign(" ".join(LABEL[key]), T, T * e_min(K, N), n * EPOCHS,
                            math.ceil(n / bs) * EPOCHS, fwd, P * 4 / 1e6,
                            0.3 * P * 8 / 1e6, S * INPUT_SIZE[key[0]] * 4 / 1e9, P)
    return out


def load_runs(root):
    runs = {}
    for f in glob.glob(os.path.join(root, "*", "*", "*", "seed*.json")):
        r = json.load(open(f))
        runs.setdefault((r["domain"], r["model"], r["mode"]), []).append(r)
    for v in runs.values():
        v.sort(key=lambda r: r["seed"])
    return runs


def run_campaigns(runs):
    out = {}
    for key in ORDER:
        fl = runs.get(key + ("fl",), [])
        if not fl:
            continue
        a = [r["accounting"] for r in fl]
        budget = a[0]["budget"]
        pr = np.mean([sum(x["participants_by_round"][:budget]) for x in a])
        spc = np.mean([x["samples_per_client_round"] for x in a])
        bs = fl[0]["config"]["bs"]
        n_client = spc / EPOCHS
        train_samples = np.mean([sum(r["class_counts_train"]) for r in fl])
        out[key] = Campaign(" ".join(LABEL[key]), budget, pr, spc, math.ceil(n_client / bs) * EPOCHS,
                            a[0]["fwd_flops_per_sample"], a[0]["dense_update_MB"],
                            np.mean([x["sparse_update_MB"] for x in a]),
                            train_samples * INPUT_SIZE[key[0]] * 4 / 1e9, a[0]["n_params"])
    return out


# --------------------------------------------------------------------------- model quality
def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (float("nan"),) * 2
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
    return x.mean() - h, x.mean() + h


def holm(pvals):
    order = np.argsort(pvals); m = len(pvals); adj = np.empty(m); run = 0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i]); adj[i] = min(1.0, run)
    return adj


def quality_table(runs):
    rows = []
    for key in ORDER:
        fl = runs.get(key + ("fl",), [])
        if not fl:
            continue
        b = str(fl[0]["accounting"]["budget"])
        ev = [r["full_eval"][b] for r in fl]
        ba = [e["balanced_acc"] for e in ev]
        # chance level of each run is 1 / (classes present in its held-out fold); the test is on the
        # per-run excess of balanced accuracy over that level
        ch = [r["chance_balanced_acc"] for r in fl]
        chance = np.mean(ch)
        t, p = stats.ttest_1samp(np.array(ba) - np.array(ch), 0.0)
        n_cls = len(fl[0]["class_counts_train"])
        t_nom, p_nom = stats.ttest_1samp(ba, 1.0 / n_cls)
        rows.append(dict(key=key, n=len(fl), ba=np.mean(ba), ba_sd=np.std(ba, ddof=1), ba_ci=ci95(ba),
                         f1=np.mean([e["macro_f1"] for e in ev]),
                         auroc=np.mean([e["auroc_macro_ovr"] for e in ev if e["auroc_macro_ovr"] is not None]),
                         acc=np.mean([e["acc"] for e in ev]),
                         majority=np.mean([r["majority_baseline_test"] for r in fl]),
                         chance=chance, t=t, p=p, chance_nominal=1.0 / n_cls, p_nominal=p_nom,
                         excess=float(np.mean(np.array(ba) - np.array(ch))),
                         train_pool_acc=np.mean([e["train_pool"]["acc"] for e in ev]),
                         train_pool_ba=np.mean([e["train_pool"]["balanced_acc"] for e in ev]),
                         ba_ceiling=(float(np.mean([r["full_eval"][str(r["config"]["rounds"])]["balanced_acc"] for r in fl]))
                                     if all(str(r["config"]["rounds"]) in r["full_eval"] for r in fl) else None),
                         rounds_ceiling=int(fl[0]["config"]["rounds"]),
                         top_share=np.mean([np.array(e["confusion"]).sum(0).max() / np.array(e["confusion"]).sum() for e in ev]),
                         rising=np.mean([np.mean([h["balanced_acc"] for h in r["history"][int(b) - 10:int(b)]])
                                         - np.mean([h["balanced_acc"] for h in r["history"][int(b) - 30:int(b) - 20]])
                                         for r in fl])))
    adj = holm(np.array([r["p"] for r in rows]))
    for r, a in zip(rows, adj):
        r["p_holm"] = a
    return rows


def first_hold(values, target, window=WINDOW):
    run = 0
    for i, v in enumerate(values):
        run = run + 1 if v >= target else 0
        if run == window:
            return i
    return None


def target_table(runs, camps, base):
    rows = []
    for key in ORDER:
        fl = runs.get(key + ("fl",), []); ce = runs.get(key + ("central",), [])
        if not fl or not ce:
            continue
        ref = {}
        for r in ce:
            v = np.array([h["balanced_acc"] for h in r["history"]])
            roll = np.convolve(v, np.ones(WINDOW) / WINDOW, mode="valid") if len(v) >= WINDOW else v
            ref.setdefault(r["fold"], []).append(roll.max())
        res = []
        for r in fl:
            fold = r["fold"]
            if fold not in ref:
                continue
            chance = r["chance_balanced_acc"]
            target = chance + TARGET_FRACTION * (np.mean(ref[fold]) - chance)
            hist = r["history"]
            i = first_hold([h["balanced_acc"] for h in hist], target)
            cen = [c for c in ce if c["fold"] == fold]
            cen_i = [first_hold([h["balanced_acc"] for h in c["history"]], target) for c in cen]
            cen_flops = [c["history"][j]["train_flops"] for c, j in zip(cen, cen_i) if j is not None]
            cen_J = [c["history"][j]["gpu_energy_J"] for c, j in zip(cen, cen_i)
                     if j is not None and c["history"][j]["gpu_energy_J"] is not None]
            item = dict(target=target, reached=i is not None)
            if i is not None:
                rounds = hist[i]["round"]
                pr = sum(h["n_trained"] for h in hist[:i + 1])
                c = replace(camps[key], rounds=rounds, participant_rounds=pr)
                acc = account_all(c, base)
                item.update(rounds=rounds, fmcl=acc["FMCL"]["total"], edge=acc["EDGE"]["total"])
            if cen_flops:
                cc = account_cloud(camps[key], base, flops=float(np.mean(cen_flops)))
                item.update(cloud=cc["total"], cloud_flops=float(np.mean(cen_flops)),
                            cloud_gpu_J=float(np.mean(cen_J)) if cen_J else None)
            res.append(item)
        if not res:
            continue
        reached = [x for x in res if x["reached"]]
        rows.append(dict(key=key, n=len(res), n_reached=len(reached),
                         target=np.mean([x["target"] for x in res]),
                         rounds=np.mean([x["rounds"] for x in reached]) if reached else None,
                         rounds_range=(min(x["rounds"] for x in reached), max(x["rounds"] for x in reached)) if reached else None,
                         fmcl=np.mean([x["fmcl"] for x in reached]) if reached else None,
                         edge=np.mean([x["edge"] for x in reached]) if reached else None,
                         cloud=np.mean([x["cloud"] for x in res if "cloud" in x]) if any("cloud" in x for x in res) else None,
                         cloud_gpu_J=np.mean([x["cloud_gpu_J"] for x in res if x.get("cloud_gpu_J")]) if any(x.get("cloud_gpu_J") for x in res) else None))
    return rows


MIN_MARGIN = 0.05   # centralised margin over chance below which a configuration carries no quality comparison


def moving(v, w=WINDOW):
    v = np.asarray(v, float)
    return np.convolve(v, np.ones(w) / w, mode="valid") if len(v) >= w else v


def match_table(runs, camps, base):
    """Margin over chance closed by each federated campaign, and the centralised work needed to match its quality."""
    rows = []
    for key in ORDER:
        fl = runs.get(key + ("fl",), []); ce = runs.get(key + ("central",), [])
        if not fl or not ce:
            continue
        b = fl[0]["accounting"]["budget"]
        ref = {}; fin = {}
        for r in ce:
            ref.setdefault(r["fold"], []).append(moving([h["balanced_acc"] for h in r["history"]]).max())
            fin.setdefault(r["fold"], []).append(r["full_eval"]["final"]["balanced_acc"])
        items = []
        for r in fl:
            fold = r["fold"]
            if fold not in ref:
                continue
            chance = r["chance_balanced_acc"]; hist = r["history"]
            q = float(np.mean([h["balanced_acc"] for h in hist[b - WINDOW:b]]))
            cf = float(np.mean(fin[fold])); flf = r["full_eval"][str(b)]["balanced_acc"]
            item = dict(q=q, chance=chance, ref=cf, margin=cf - chance, fl_final=flf,
                        closed=(flf - chance) / (cf - chance) if cf > chance else float("nan"), central_final=cf)
            fl_ok = []
            for c in [c for c in ce if c["fold"] == fold]:
                m = moving([h["balanced_acc"] for h in c["history"]])
                idx = next((i for i, v in enumerate(m) if v >= q), None)
                if idx is None:
                    continue
                j = idx + WINDOW - 1; h = c["history"][j]
                fl_ok.append((h["train_flops"], h.get("gpu_energy_J"), h.get("epoch", None)))
            if fl_ok:
                item.update(flops=float(np.mean([x[0] for x in fl_ok])),
                            gpu_J=float(np.mean([x[1] for x in fl_ok if x[1]])) if any(x[1] for x in fl_ok) else None,
                            matched=True)
            else:
                item["matched"] = False
            items.append(item)
        margin = float(np.mean([x["margin"] for x in items]))
        eligible = margin >= MIN_MARGIN
        row = dict(key=key, n=len(items), eligible=eligible, margin=margin,
                   fl_q=float(np.mean([x["q"] for x in items])), fl_final=float(np.mean([x["fl_final"] for x in items])),
                   central_ref=float(np.mean([x["ref"] for x in items])),
                   central_final=float(np.mean([x["central_final"] for x in items])),
                   closed=((float(np.mean([x["fl_final"] for x in items])) - float(np.mean([x["chance"] for x in items])))
                           / (float(np.mean([x["central_final"] for x in items])) - float(np.mean([x["chance"] for x in items])))
                           if float(np.mean([x["central_final"] for x in items])) > float(np.mean([x["chance"] for x in items])) else float("nan")),
                   closed_range=(float(np.nanmin([x["closed"] for x in items])), float(np.nanmax([x["closed"] for x in items]))),
                   n_matched=sum(x["matched"] for x in items))
        if eligible and row["n_matched"]:
            ok = [x for x in items if x["matched"]]
            cl = [account_cloud(camps[key], base, flops=x["flops"])["total"] for x in ok]
            full = [account_cloud(camps[key], base, flops=float(c["history"][-1]["train_flops"]))["total"] for c in ce]
            row.update(cloud_full=float(np.mean(full)),
                       cloud=float(np.mean(cl)), cloud_flops=float(np.mean([x["flops"] for x in ok])),
                       cloud_gpu_J=float(np.mean([x["gpu_J"] for x in ok if x["gpu_J"]])) if any(x["gpu_J"] for x in ok) else None,
                       cloud_over_fl_flops=float(np.mean([x["flops"] for x in ok]) / camps[key].total_flops))
        rows.append(row)
    return rows

# --------------------------------------------------------------------------- accounting outputs
def accounting(camps, n_mc=20000):
    base = Params()
    out = {"breakdown": {}, "scenarios": {}, "mc": {}, "mc_battery": {}, "mc_shared_grid": {}, "crossover": {}}
    for key, c in camps.items():
        a = account_all(c, base)
        out["breakdown"][key] = {arm: {k: float(v) for k, v in d.items()} for arm, d in a.items()}
        f = a["FMCL"]["total"]
        sc = {
            "fmcl_theta_med": account_fmcl(c, replace(base, theta=math.sqrt(50)))["total"],
            "fmcl_theta_max": account_fmcl(c, replace(base, theta=50))["total"],
            "fmcl_battery": account_fmcl(c, replace(base, wear_allocation="battery"))["total"],
            "fmcl_sparse": account_fmcl(c, replace(base, use_sparse_uplink=True))["total"],
            "fmcl_lte": account_fmcl(c, replace(base, link="LTE"))["total"],
            "fmcl_US": account_fmcl(c, replace(base, I_dev=0.367, I_edge=0.367))["total"],
            "edge_350": account_edge(c, replace(base, srv_embodied_kg=350))["total"],
            "edge_910": account_edge(c, replace(base, srv_embodied_kg=910))["total"],
            "edge_shared": account_edge(c, replace(base, edge_mode="shared"))["total"],
            "edge_US": account_edge(c, replace(base, I_dev=0.367, I_edge=0.367))["total"],
            "cloud_flat_perround": account_cloud(c, replace(base, cloud_embodied_mode="flat", cloud_data_mode="per_round"))["total"],
            "cloud_flat": account_cloud(c, replace(base, cloud_embodied_mode="flat"))["total"],
        }
        out["scenarios"][key] = {k: float(v) for k, v in sc.items()}
        out["crossover"][key] = crossover_rounds(c, base)
        for tag, b, kw in (("mc", base, {}), ("mc_battery", replace(base, wear_allocation="battery"), {}),
                           ("mc_shared_grid", base, {"shared_grid": True})):
            r = mc(c, b, n=n_mc, **kw)
            out[tag][key] = {k: (v.tolist() if isinstance(v, np.ndarray) else float(v)) for k, v in r.items()}
    return out


def sobol(c, n_base=1024, arm="EDGE", allocation="device"):
    from SALib.sample import sobol as ss
    from SALib.analyze import sobol as sa
    problem = {"num_vars": len(PRIORS), "names": NAMES, "bounds": [[0, 1]] * len(PRIORS)}
    X = ss.sample(problem, n_base, calc_second_order=False, seed=20260730)
    base = Params(wear_allocation=allocation)
    def ratio(u):
        a = account_all(c, params_from(u, base))
        return math.log10(a[arm]["total"] / a["FMCL"]["total"])
    Y = np.array([ratio(u) for u in X])
    S = sa.analyze(problem, Y, calc_second_order=False, seed=20260730)
    return {n: (float(s1), float(st)) for n, s1, st in zip(NAMES, S["S1"], S["ST"])}, float(np.sum(S["S1"]))


# --------------------------------------------------------------------------- figures
def figures(camps, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "text.color": "black",
                         "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
                         "svg.fonttype": "path"})
    base = Params(); ref = camps.get(("ptbxl", "resnet"), next(iter(camps.values())))
    # Fig. 2: lifecycle GWP against campaign size (participant-rounds), PTB-XL workload per participant-round
    P = np.logspace(2, 6, 60)
    arms = {"Reuse (FMCL)": [], "Dedicated edge": [], "Shared hospital server": [], "Cloud": []}
    for x in P:
        c = replace(ref, participant_rounds=x, rounds=max(1, int(x / max(1, ref.participant_rounds / ref.rounds))))
        arms["Reuse (FMCL)"].append(account_fmcl(c, base)["total"])
        arms["Dedicated edge"].append(account_edge(c, base)["total"])
        arms["Shared hospital server"].append(account_edge(c, replace(base, edge_mode="shared"))["total"])
        arms["Cloud"].append(account_cloud(c, base)["total"])
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    styles = {"Reuse (FMCL)": "-", "Dedicated edge": "--", "Shared hospital server": "-.", "Cloud": ":"}
    for k, v in arms.items():
        ax.loglog(P, v, styles[k], color="black", lw=1.1, label=k)
    ax.set_xlabel("Campaign size (participant-rounds)"); ax.set_ylabel("Lifecycle GWP (kg CO$_2$e)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    fig.tight_layout(pad=0.3)
    for ext in ("svg", "png"):
        fig.savefig(os.path.join(out_dir, f"fig2_campaign_scaling.{ext}"), dpi=600, bbox_inches="tight")
    plt.close(fig)
    # Fig. 3: edge / FMCL ratio against training frequency
    R = np.logspace(1, 5, 60)
    per_round = ref.participant_rounds / ref.rounds
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for th, ls, lab in ((1.0, "-", r"$\theta$ = 1"), (math.sqrt(50), "--", r"$\theta$ = 7.1 (prior median)"),
                        (50.0, ":", r"$\theta$ = 50")):
        y = []
        for r in R:
            c = replace(ref, rounds=int(r), participant_rounds=per_round * r)
            p = replace(base, theta=th)
            y.append(account_edge(c, p)["total"] / account_fmcl(c, p)["total"])
        ax.loglog(R, y, ls, color="black", lw=1.1, label=lab)
    ax.axhline(1, color="black", lw=0.6)
    ax.set_xlabel("Training rounds per year"); ax.set_ylabel("Edge / reuse lifecycle GWP")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    fig.tight_layout(pad=0.3)
    for ext in ("svg", "png"):
        fig.savefig(os.path.join(out_dir, f"fig3_frequency.{ext}"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=None)
    ap.add_argument("--out", default="analysis")
    ap.add_argument("--n_mc", type=int, default=20000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    runs = load_runs(args.results) if args.results else {}
    camps = run_campaigns(runs) if runs else analytic_campaigns()
    res = {"provisional": not bool(runs),
           "campaigns": {"|".join(k): vars(c) | {"flops_per_client_round": c.flops_per_client_round,
                                                 "total_flops": c.total_flops} for k, c in camps.items()}}
    acc = accounting(camps, args.n_mc)
    res.update({k: {"|".join(kk): vv for kk, vv in v.items()} for k, v in acc.items()})
    sob = {}
    for key in (("ptbxl", "resnet"), ("femnist", "resnet")):
        if key not in camps:
            continue
        for arm in ("EDGE", "CLOUD"):
            s, tot = sobol(camps[key], arm=arm)
            sob[f"{'|'.join(key)}|{arm}"] = {"indices": s, "sum_S1": tot}
    res["sobol"] = sob
    if runs:
        res["quality"] = [dict(r, key="|".join(r["key"])) for r in quality_table(runs)]
        res["match"] = [dict(r, key="|".join(r["key"])) for r in match_table(runs, camps, Params())]
    figures(camps, args.out)
    json.dump(res, open(os.path.join(args.out, "results.json"), "w"), indent=1, default=float)
    print("wrote", os.path.join(args.out, "results.json"))


if __name__ == "__main__":
    main()
