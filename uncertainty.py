"""
FMCL Paper 3 — uncertainty layer.

Report verdicts as probabilities under propagated input uncertainty, with
variance attributed to specific inputs, rather than as point estimates.

Two analyses:

  Monte Carlo  -> P(architecture a is lowest-impact on indicator m)
  Sobol        -> which inputs actually decide the answer

Every distribution below is justified from a calibration finding, and the
justification is carried in the table so it can be audited. Where a quantity
is poorly identified (alpha) the prior is deliberately wide; where it is well
measured (beta, the Dell power curve) the prior is narrow. Inventing narrow
priors for unmeasured quantities would manufacture false confidence, which is
the specific failure this layer exists to prevent.
"""
import math
import numpy as np
from engine import Params, account_all, _copy_with, OversubscribedCampaign

RNG = np.random.default_rng(20260730)

# --------------------------------------------------------------------------
# Priors. (name, low, high, kind, justification)
# 'log' = log-uniform, appropriate when the scale itself is uncertain.
# --------------------------------------------------------------------------
PRIORS = [
    ("alpha_J_per_FLOP", 3.0e-12, 4.0e-11, "log",
     "NOT identifiable from published data (LOO error to 1069%, see "
     "fit_energy_model.py). Wide log-uniform spanning ~13x around the fit."),
    ("beta_W", 5.4, 6.7, "lin",
     "Well identified, 2-4% error from modest data (see fit_energy_model.py). "
     "Range covers the measured CPU spread across reconstructions."),
    ("round_seconds", 45.0, 180.0, "lin",
     "Local training duration on a consumer device; spans device tiers "
     "(low tier 2.67x slower than high, see analyse_www24.py)."),
    ("flops_per_client_round", 5.0e10, 2.0e12, "log",
     "Compact model to oversized model; spans the model-size range tested."),
    ("upload_MB", 0.1, 15.0, "log",
     "Compressed update through to uncompressed; the payload range over "
     "which the LTE penalty moves from 104x to 5x (see analyse_comms.py)."),
    ("edge_embodied_kg_CO2e", 910.0, 6000.0, "log",
     "Measured bounds 910 (storage-light) to 4288 (as configured), see "
     "analyse_server_lca.py, extended upward by the authors' own ~40% "
     "die/package uncertainty."),
    ("edge_idle_attribution", 0.0, 1.0, "lin",
     "rho. No empirical basis for any particular value; full range."),
    ("edge_throughput_FLOPs", 2.0e11, 2.0e12, "log",
     "Realised FP32 throughput of a 2-socket server. ESTIMATED, not measured "
     "- a recorded weakness of the engine."),
    ("cloud_throughput_FLOPs", 1.0e12, 2.0e13, "log",
     "Realised GPU throughput. ESTIMATED, not measured."),
    ("edge_PUE", 1.2, 2.0, "lin",
     "On-premises / hospital server room range."),
    ("intensity_device", 0.02, 0.70, "lin",
     "France 0.054 to Australia 0.656 (Qiu et al., verified). NOTE: a live UK "
     "reading on 2026-07-30 was 0.090, against Qiu's 2021 UK annual mean of "
     "0.281 - grids have decarbonised, so the low end is now more probable "
     "than these 2021-era figures suggest."),
    ("intensity_edge", 0.02, 0.70, "lin", "Same grid range as devices."),
    ("thermal_wear_multiplier", 1.0, 50.0, "log",
     "Wear is now DERIVED from campaign energy and measured battery cycle "
     "life (see wear.py). Only the thermal pathway remains free: sustained load "
     "raises temperature, which accelerates calendar ageing independently of "
     "cycling, and no study measures this under federated training. 1 = "
     "cycling only; 50 is a deliberately pessimistic ceiling."),
    ("edge_servers", 1.0, 8.0, "lin",
     "One node to a small clinical cluster."),
    ("clients_per_round", 20.0, 500.0, "log",
     "Round participation budget K."),
    ("participation_rate", 0.005, 0.20, "log",
     "K/N, the fraction of the fleet recruited per round. Fleet size is set "
     "as N = K / rate rather than sampled independently, because sampling "
     "both produced fleets smaller than the round budget - up to 50% of "
     "devices training every round, which no cross-device deployment does. "
     "FedScale FEMNIST sits near 0.03 (K~100 of ~3400 clients)."),
    ("cloud_embodied_kg_CO2e", 0.5, 50.0, "log",
     "Per-task share of hyperscale infrastructure. Small but NOT zero; "
     "fixing it at zero would hand cloud the comparison by construction."),
]

NAMES = [p[0] for p in PRIORS]


def sample_prior(n):
    """Draw n parameter vectors."""
    cols = []
    for name, lo, hi, kind, _ in PRIORS:
        if kind == "log":
            cols.append(np.exp(RNG.uniform(math.log(lo), math.log(hi), n)))
        else:
            cols.append(RNG.uniform(lo, hi, n))
    return np.column_stack(cols)


def build_params(vec, rounds, link):
    p = Params(rounds=rounds, link=link)
    rate = None
    for name, val in zip(NAMES, vec):
        if name == "participation_rate":
            rate = float(val)
            continue
        if name in ("edge_servers", "clients_per_round"):
            setattr(p, name, int(round(val)))
        else:
            setattr(p, name, float(val))
    # Fleet size is DERIVED from the round budget and the participation rate,
    # so the fleet is always larger than the round budget by construction.
    p.device_population = max(int(round(p.clients_per_round / rate)),
                              p.clients_per_round)
    p.intensity_cloud = p.intensity_edge * 0.4    # hyperscale siting advantage
    return p


def evaluate(vec, rounds, link, indicator="GWP100_kg_CO2e"):
    """Returns dict of architecture -> impact, or None if infeasible."""
    try:
        res = account_all(build_params(vec, rounds, link))
    except OversubscribedCampaign:
        return None
    return {k: v[indicator] for k, v in res.items()}


# ==========================================================================
if __name__ == "__main__":
    N = 20000
    print("=" * 76)
    print(f"MONTE CARLO  (N = {N:,} draws)")
    print("=" * 76)
    print("  Priors, and why each is what it is:\n")
    for name, lo, hi, kind, why in PRIORS:
        print(f"  {name:26s} [{lo:9.3g}, {hi:9.3g}] {kind}")
        for line in [why[i:i+68] for i in range(0, len(why), 68)]:
            print(f"  {'':26s}   {line}")
    print()

    for link in ("WiFi", "LTE"):
        for rounds in (200, 2000):
            X = sample_prior(N)
            wins = {"FMCL": 0, "EDGE": 0, "CLOUD": 0}
            infeasible = 0
            ratios = []
            for i in range(N):
                out = evaluate(X[i], rounds, link)
                if out is None:
                    infeasible += 1
                    continue
                wins[min(out, key=out.get)] += 1
                ratios.append(out["EDGE"] / out["FMCL"])
            valid = N - infeasible
            print(f"  link={link:5s} rounds={rounds:5d}   "
                  f"({infeasible:,} infeasible draws discarded)")
            for k, v in wins.items():
                print(f"      P({k:5s} lowest GWP) = {v/valid:6.3f}")
            r = np.array(ratios)
            print(f"      EDGE/FMCL ratio  median {np.median(r):9.1f}x"
                  f"   5th {np.percentile(r,5):8.1f}x   95th {np.percentile(r,95):10.1f}x")
            print(f"      P(EDGE/FMCL < 1, i.e. edge wins) = "
                  f"{(r < 1).mean():.4f}")
            print()

    # ----------------------------------------------------------------------
    print("=" * 76)
    print("SOBOL SENSITIVITY  (variance in log10 of the EDGE/FMCL GWP ratio)")
    print("=" * 76)
    from SALib.sample import sobol as sobol_sample
    from SALib.analyze import sobol as sobol_analyze

    problem = {
        "num_vars": len(PRIORS),
        "names": NAMES,
        "bounds": [[math.log(lo), math.log(hi)] if kind == "log" else [lo, hi]
                   for _, lo, hi, kind, _ in PRIORS],
    }
    # Seeded explicitly. SALib's default (scramble=True, seed=None) draws a
    # fresh random scrambling on every call, so unseeded S1/ST indices drift
    # by a few thousandths between runs of otherwise-identical code -- small,
    # non-substantive to the ranking, but not exactly reproducible. Fixing
    # the seed makes the reported indices reproducible run to run. Uses the
    # same seed as RNG above for consistency, not because the specific choice
    # of seed matters.
    Xs = sobol_sample.sample(problem, 1024, calc_second_order=False, seed=20260730)
    Y = np.empty(len(Xs))
    for i, row in enumerate(Xs):
        vec = [math.exp(v) if PRIORS[j][3] == "log" else v
               for j, v in enumerate(row)]
        out = evaluate(np.array(vec), 200, "WiFi")
        Y[i] = math.log10(out["EDGE"] / out["FMCL"]) if out else np.nan
    ok = ~np.isnan(Y)
    print(f"  {len(Xs):,} model evaluations, {(~ok).sum()} infeasible "
          f"(imputed at the median to keep the Sobol design balanced)")
    Y[~ok] = np.nanmedian(Y)

    Si = sobol_analyze.analyze(problem, Y, calc_second_order=False,
                               print_to_console=False)
    order = np.argsort(-Si["ST"])
    print(f"\n  {'parameter':28s} {'S1':>8s} {'ST':>8s}")
    for i in order:
        print(f"  {NAMES[i]:28s} {Si['S1'][i]:8.3f} {Si['ST'][i]:8.3f}")
    print(f"\n  sum of first-order indices: {Si['S1'].sum():.3f}"
          f"   (shortfall indicates interaction effects)")
