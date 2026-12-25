"""Sensitivity to inventory cost and dispersion. One paired seed per market.

Keep the same channels and learning constants as in the main comparisons.
The nominal score reuses the first of the two main runs from each market.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
import sys
import time
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from run_experiments import PRIMAL, test_seeds, method_params
from algorithms import run, theory_dual
from budget_scenarios import FAMILIES, build
from instances import Instance, make_channel
from check_markets import check_instance, check_lp

OUT=HERE.parent/"results"
T=200000
WIDTH=.20
BASE=.02
METHODS=("kewlin","ucb")
TEST=tuple(test_seeds("dense",10))


def spread(seed):
    original=build("dense",seed)
    weights=np.random.default_rng(seed).uniform(.90,1.10,original.M)
    centers=original.rho*weights/weights.sum()
    channels=[]
    for center,ch in zip(centers,original.channels):
        # All 16 premium auctions precede all 84 low-return auctions.
        assert ch.ratios[:,15].min()>1.3 and ch.ratios[:,16].max()<.02
        high=ch.cumcost[:,16]
        assert (abs(high/center-1.)<=BASE+1e-12).all()
        target=center+(high-center)*(WIDTH/BASE)
        costs=np.diff(ch.cumcost,axis=1)
        values=np.diff(ch.cumval,axis=1)
        tail=ch.cumcost[:,-1]-high
        costs[:,:16]*=(target/high)[:,None]
        costs[:,16:]*=((ch.cumcost[:,-1]-target)/tail)[:,None]
        values[:,16:]=costs[:,16:]*ch.ratios[:,16:]
        # Preserve premium total conversions, low-return ratios, and total cost.
        new=make_channel(values,costs,ch.probs)
        assert np.allclose(new.cumval[:,16],ch.cumval[:,16])
        assert np.allclose(new.cumcost[:,16],target)
        assert np.allclose(new.cumcost[:,-1],ch.cumcost[:,-1])
        channels.append(new)
    return Instance(channels,original.rho,original.R,original.gamma,name=f"dense-wide-{seed}")



def filename(f,mode):
    return OUT/("wide_dense.jsonl" if mode=="width" else f"sensitivity_{f}.jsonl")


def load(path):
    if not path.exists():
        return []
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines() if s.strip()]


@lru_cache(maxsize=1)
def market(f,s,scale,mode):
    x=spread(s) if mode=="width" else build(f,s,supply=scale)
    o=check_instance(x,f)
    return x,o["opt"]


def worker(job):
    f,s,scale,mode,m,params=job
    inst,opt=market(f,s,scale,mode)
    start=time.perf_counter()
    cap,_=theory_dual(inst)
    result=run(inst,PRIMAL.get(m,m),T,seed=100*s,opt=opt,dual_cap=cap,dual="theory",**params)
    result.update(family=f,inst_seed=s,run_seed=100*s,method=m,params=params,opt=opt,
                  time=time.perf_counter()-start,supply=scale)
    if mode=="width":
        result["width"]=WIDTH
    return result


def index(rows, f, mode, params):
    by={}
    for r in rows:
        s,m,scale=r["inst_seed"],r["method"],r.get("supply",1.)
        assert r["family"]==f and r["T"]==T and r["seed"]==r["run_seed"]==100*s
        assert s in TEST and m in METHODS and r["params"]==params[f][m]
        assert r["spend"]<=r["budget_total"]+1.e-7 and r["roi_balance"]>=-1.e-7
        assert r["curve_r"][-1]==r["regret"]
        assert r["curve_t"][-1]==T and np.isfinite(r["regret"])
        assert (mode=="width" and r["width"]==WIDTH) or (mode!="width" and "width" not in r)
        k=(s,scale,m)
        assert k not in by
        by[k]=r
    return by


def summarize(by,scale):
    a=np.array([[by[s,scale,m]["regret"]/by[s,scale,m]["opt"] for m in METHODS] for s in TEST])
    means=a.mean(axis=0)
    idx=np.random.default_rng(0).integers(len(TEST),size=(2000,len(TEST)))
    b=a[idx].mean(axis=1)
    return dict(kewlin=means[0],ucb=means[1],reduction_pct=100*(1-means[0]/means[1]),
                instances_lower=int((a[:,0]<a[:,1]).sum()),
                interval_pct=np.percentile(100*(1-b[:,0]/b[:,1]),[2.5,97.5]).tolist())


def main(nworkers,verify_only=False):
    assert __debug__
    params={f:{m:method_params(None,f,m) for m in METHODS} for f in FAMILIES}
    sets=[(f,"supply",(.95,1.05)) for f in FAMILIES]+[("dense","width",(1.,))]
    queue=[]
    for f,mode,levels in sets:
        by=index(load(filename(f,mode)),f,mode,params)
        for s in TEST:
            for scale in levels:
                for m in METHODS:
                    if (s,scale,m) not in by:
                        queue.append((f,s,scale,mode,m,params[f][m]))
    print(len(queue),"sensitivity runs pending",flush=True)
    if verify_only and queue:
        raise ValueError("The sensitivity checks are incomplete")
    if queue:
        with ProcessPoolExecutor(nworkers) as pool:
            futures={pool.submit(worker,job):job for job in queue}
            for future in as_completed(futures):
                f,_,_,mode,_,_=futures[future]
                result=future.result()
                with filename(f,mode).open("a",encoding="utf8") as fp:
                    fp.write(json.dumps(result,allow_nan=False)+"\n")
    report={}
    for f,mode,levels in sets:
        by=index(load(filename(f,mode)),f,mode,params)
        assert set(by)=={(s,v,m) for s in TEST for v in levels for m in METHODS}
        nominal=index([r for r in load(OUT/f"main_{f}.jsonl") if r["T"]==T and
                       r["run_seed"]==100*r["inst_seed"] and r["method"] in METHODS],
                      f,"supply",params)
        comparison={"reference":summarize(nominal,1.)}
        for v in levels:
            for s in TEST:
                x,opt=market(f,s,v,mode)
                assert abs(check_lp(x)-opt)<2e-6
                for m in METHODS:
                    assert abs(by[s,v,m]["opt"]-opt)<1e-7
            comparison[str(WIDTH if mode=="width" else v)]=summarize(by,v)
        report[f+"_"+mode]=comparison
        print(f,mode,[(c,round(a["reduction_pct"],2)) for c,a in comparison.items()],flush=True)
    (OUT/"sensitivity.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--verify-only",action="store_true")
    args=p.parse_args()
    main(args.workers,args.verify_only)
