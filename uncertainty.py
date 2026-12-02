import math, numpy as np
from dataclasses import replace
from accounting import *
PRIORS = [  # name, low, high, kind
 ("alpha_J_per_FLOP",3e-12,4e-11,"log"),("beta_W",5.4,6.7,"lin"),("device_slowdown",0.76,2.04,"log"),
 ("theta",1.0,50.0,"log"),("battery_cycles",850,1000,"lin"),("srv_embodied_kg",910,6000,"log"),
 ("psi",0.0,1.0,"lin"),("srv_FLOPs",2e11,2e12,"log"),("srv_PUE",1.2,2.0,"lin"),("M",1,8,"int"),
 ("I_dev",0.02,0.70,"lin"),("I_edge",0.02,0.70,"lin"),("cloud_FLOPs",1e12,2e13,"log"),
 ("cloud_PUE",1.08,1.2,"lin"),("I_cloud",0.02,0.2,"lin"),("cloud_srv_embodied_kg",2000,15000,"log"),
 ("net_kWh_per_GB",0.006,0.06,"log")]
NAMES=[x[0] for x in PRIORS]
def to_val(u,lo,hi,kind):
    if kind=="log": return math.exp(math.log(lo)+u*(math.log(hi)-math.log(lo)))
    if kind=="int": return int(math.floor(lo+u*(hi-lo+1-1e-9)))
    return lo+u*(hi-lo)
def params_from(u, base, shared_grid=False):
    kw={n:to_val(x,lo,hi,k) for x,(n,lo,hi,k) in zip(u,PRIORS)}
    if shared_grid: kw["I_edge"]=kw["I_dev"]
    return replace(base,**kw)
def mc(c, base, n=20000, seed=20260730, shared_grid=False):
    rng=np.random.default_rng(seed); U=rng.random((n,len(PRIORS)))
    ef=[];cf=[];ce=[];bad=0
    for u in U:
        p=params_from(u,base,shared_grid)
        try: a=account_all(c,p)
        except OverflowError: bad+=1; continue
        f,e,cl=a["FMCL"]["total"],a["EDGE"]["total"],a["CLOUD"]["total"]
        ef.append(e/f); cf.append(cl/f); ce.append(cl/e)
    ef,cf,ce=map(np.array,(ef,cf,ce))
    return dict(P_edge_gt_fmcl=(ef>1).mean(), P_cloud_lt_fmcl=(cf<1).mean(), P_cloud_lt_edge=(ce<1).mean(),
                ef=np.percentile(ef,[50,5,95]), cf=np.percentile(cf,[50,5,95]), infeasible=bad)
if __name__=="__main__":
    from provisional import C
    for alloc in ("device","battery"):
        print("== wear allocation:",alloc)
        for c in C:
            r=mc(c,Params(wear_allocation=alloc),n=5000)
            print(f"{c.name:20s} P(E>F)={r['P_edge_gt_fmcl']:.3f} P(C<F)={r['P_cloud_lt_fmcl']:.3f} P(C<E)={r['P_cloud_lt_edge']:.3f}  E/F med {r['ef'][0]:.0f} [{r['ef'][1]:.0f},{r['ef'][2]:.0f}]  C/F med {r['cf'][0]:.3f} [{r['cf'][1]:.4f},{r['cf'][2]:.3f}] bad {r['infeasible']}")
