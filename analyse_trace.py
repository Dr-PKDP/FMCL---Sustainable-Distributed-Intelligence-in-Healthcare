"""
Device-availability analysis of the 1,000-device FedScale/Yang et al. trace.

  python analyse_trace.py state_traces.json grid_uk.json

A device is available in a half-hour slot when its latest events place it in
the screen-off, charging and Wi-Fi states. Only devices logged throughout the
analysis window are used. Prints availability statistics, the average pairwise
availability correlation with a device bootstrap, correlations after removing
daily profiles, random-subsample stability, effective cohort sizes, a positive
control on synthetic data, and availability-weighted grid intensity over every
alignment of the trace clock with UTC.
"""
import json, re, sys
from datetime import datetime, timedelta
import numpy as np

LINE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\s*\t(.+)$")
SLOT = 1800


def events(msgs):
    for line in msgs.split("\n"):
        m = LINE.match(line.strip())
        if m:
            yield datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"), m.group(2).strip()


def availability(evs, start, n_slots):
    vec = np.zeros(n_slots); screen = charging = net = None; i = 0
    for s in range(n_slots):
        end = start + timedelta(seconds=(s + 1) * SLOT)
        while i < len(evs) and evs[i][0] <= end:
            e = evs[i][1]
            if e == "screen_on": screen = True
            elif e == "screen_off": screen = False
            elif e == "battery_charged_on": charging = True
            elif e == "battery_charged_off": charging = False
            elif e in ("wifi", "2G", "3G", "4G", "5G", "Unknown"): net = e
            i += 1
        vec[s] = screen is False and charging is True and net == "wifi"
    return vec


def mean_pairwise(M):
    M = M[M.std(1) > 0]
    C = np.corrcoef(M)
    return C[np.triu_indices(len(M), 1)].mean(), C


def window(raw, start, days):
    n = days * 48; end = start + timedelta(days=days); rows = []; wifi = 0
    for d in raw.values():
        evs = sorted(events(d.get("messages", "")))
        if not evs or evs[0][0] > start or evs[-1][0] < end:
            continue
        rows.append(availability(evs, start, n))
        wifi += any(e == "wifi" and start <= t < end for t, e in evs)
    return np.array(rows), wifi


def main(trace_path, grid_path):
    raw = json.load(open(trace_path))
    rng = np.random.default_rng(1)
    start = datetime(2020, 1, 30)
    for days in (4, 3, 5):
        A, wifi = window(raw, start, days)
        rho, C = mean_pairwise(A)
        print(f"\n== {days}-day window from {start}: {len(A)} devices logged throughout, {wifi} seen on Wi-Fi")
        if days != 4:
            print(f"   rho_A = {rho:.4f}"); continue
        p = A.mean(1)
        print(f"   availability mean {100*p.mean():.2f}%  median {100*np.median(p):.2f}%  max {100*p.max():.2f}%"
              f"  ever available {int((p > 0).sum())} ({100*(p > 0).mean():.1f}%)")
        k = C.shape[0]; boots = []
        for _ in range(2000):
            idx = rng.integers(0, k, k); I, J = np.meshgrid(idx, idx, indexing="ij")
            m = np.triu(np.ones((k, k), bool), 1) & (I != J)
            boots.append(C[I[m], J[m]].mean())
        lo, hi = np.percentile(boots, [2.5, 97.5])
        print(f"   rho_A = {rho:.4f}  bootstrap 95% [{lo:.4f}, {hi:.4f}]")
        U = A[A.std(1) > 0]; sod = np.arange(A.shape[1]) % 48
        own = U.copy()
        for s in range(48):
            own[:, sod == s] -= U[:, sod == s].mean(1, keepdims=True)
        prof = np.array([U[:, sod == s].mean() for s in range(48)])
        print(f"   own daily profile removed {mean_pairwise(own)[0]:.4f}   population profile removed "
              f"{mean_pairwise(U - prof[sod][None, :])[0]:.4f}")
        for n in (50, 100, 200):
            v, ks = [], []
            for _ in range(500):
                S = A[rng.choice(len(A), n, replace=False)]; ks.append((S.std(1) > 0).sum()); v.append(mean_pairwise(S)[0])
            print(f"   N={n}: eligible {100*np.mean(ks)/n:.1f}%  median {np.median(v):.4f}  "
                  f"[{np.percentile(v, 2.5):.4f}, {np.percentile(v, 97.5):.4f}]")
        for K in (6, 30, 50, 1000):
            print(f"   K={K}: inflation {1+(K-1)*rho:.2f}  K_eff {K/(1+(K-1)*rho):.1f}")
        hod = (np.arange(A.shape[1]) * 0.5) % 24
        prof_h = [100 * A[:, (hod >= h) & (hod < h + 1)].mean() for h in range(24)]
        print("   hourly availability % (trace clock):", " ".join(f"{h}:{x:.1f}" for h, x in enumerate(prof_h)))
        # positive control: per-device rates plus a shared on-off signal of known strength
        pi = 0.3
        for g in (0.0, 0.25, 0.5, 1.0, 2.0):
            a = np.clip(p * (1 + g), 0, 1); b = np.clip(p * (1 - g * pi / (1 - pi)), 0, 1)
            pm = pi * a + (1 - pi) * b; sd = np.sqrt(pm * (1 - pm)); c = (a - b)
            est, tru = [], []
            for _ in range(30):
                S = rng.random(A.shape[1]) < pi
                M = (rng.random(A.shape) < np.where(S[None, :], a[:, None], b[:, None])).astype(float)
                keep = M.std(1) > 0; est.append(mean_pairwise(M)[0])
                kk = keep & (sd > 0)
                cc = pi * (1 - pi) * np.outer(c[kk], c[kk]) / np.outer(sd[kk], sd[kk])
                tru.append(cc[np.triu_indices(kk.sum(), 1)].mean())
            print(f"   control g={g}: true {np.mean(tru):.4f}  estimated {np.mean(est):.4f} ± {np.std(est):.4f}")
        # grid weighting over all clock alignments
        g_ = json.load(open(grid_path))["data"]
        vals = [(datetime.strptime(x["from"], "%Y-%m-%dT%H:%MZ"), x["intensity"]["actual"]) for x in g_
                if x["intensity"]["actual"] is not None]
        I = np.array([v for _, v in vals], float); hh = np.array([t.hour * 2 + t.minute // 30 for t, _ in vals])
        gp = np.array([I[hh == s].mean() for s in range(48)])
        av = np.array([A[:, sod == s].mean() for s in range(48)])
        w = [(np.roll(av, -o) * gp).sum() / av.sum() for o in range(48)]
        print(f"   availability-weighted grid intensity {min(w):.1f}–{max(w):.1f} g/kWh vs uniform {gp.mean():.1f}")
    # window starting at the earliest logged event
    raw_start = min(min(t for t, _ in events(d["messages"])) for d in raw.values() if d.get("messages"))
    s0 = raw_start.replace(minute=0, second=0)
    A0 = np.array([availability(sorted(events(d.get("messages", ""))), s0, 336) for d in raw.values()])
    per_day = [int(sum(any(s0 + timedelta(days=k) <= t < s0 + timedelta(days=k + 1) for t, _ in events(d.get("messages", "")))
                       for d in raw.values())) for k in range(7)]
    print(f"\n== window from earliest event {s0}: devices logging per day {per_day}; rho = {mean_pairwise(A0)[0]:.4f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
