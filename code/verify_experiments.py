"""Integrity checks and a single seven-family export using the paper's metric.

Use the maximum over positions for Kink-shift, the worse mean for LB pair,
and the mean over runs and markets for the remaining five families.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from run_experiments import method_params, test_seeds, tuning_jobs, TEN_CHANNEL
from stats import cube, stat, fit, ORDER
from analyze import tune_summary

OUT=HERE.parent/"results"
LABELS={"kink":"Kink","kinkshift":"Kink-shift","kinkadv":"Kink-adv","lb":"LB pair",
        "sparse":"Sparse","roi":"ROI","dense":"Dense"}
M={f:ORDER for f in LABELS}
M["kinkadv"]=["kewlin","ucb"]
M["lb"]=["kewlin","ucb","fkm"]
T0=(1000,3000,10000,30000,100000)
H={f:T0+((300000,1000000) if f in ("kink","kinkadv") else
         (300000,) if f in ("kinkshift","lb") else (200000,)) for f in LABELS}
COUNT={"kink":(1,20),"kinkshift":(16,2),"kinkadv":(1,10),"lb":(2,10),
       "sparse":(10,2),"roi":(10,2),"dense":(10,2)}
GAMMA={"sparse":1.5,"roi":1.5,"dense":1.3}


def read(name):
    with (OUT/name).open(encoding="utf8") as stream:
        return [json.loads(s) for s in stream if s.strip()]


def save(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")


def write_csv(name,rows):
    with (OUT/name).open("w",encoding="utf8",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate(rows, f, checks):
    for r in rows:
        assert r["family"]==f and r["run_seed"]==r["seed"]
        assert r["curve_t"][-1]==r["T"] and r["curve_r"][-1]==r["regret"]
        assert len(r["curve_t"])==len(r["curve_r"])
        assert np.all(np.diff(r["curve_t"])>0) and np.isfinite(r["curve_r"]).all()
        assert r["time"]>0 and 0<=r["stopped_at"]<=r["T"]
        assert r["spend"]<=r["budget_total"]+1e-7 and r["roi_balance"]>=-1e-7
        assert r["opt"]>0
        gamma=0.25 if f.startswith("m") else GAMMA.get(f,1.)
        assert abs(r["conversion"]-gamma*r["spend"]-r["roi_balance"])<=1e-6+1e-8*abs(r["conversion"])
        if f in TEN_CHANNEL:
            market=checks[f,r["inst_seed"]]
            assert np.isclose(r["opt"],market["opt"],rtol=1e-11,atol=1e-8)
            assert r["budget_total"]==market["rho"]*r["T"]
            assert r.get("supply",1.)==1.
            assert r["dual_cap"]>0 and r["eta"]>0
    return dict(count=len(rows),min_budget_slack=min(r["budget_total"]-r["spend"] for r in rows),
                min_roi_balance=min(r["roi_balance"] for r in rows))


def expected(f,methods,times,instances,runs):
    return {(m,t,s,100*s+i) for m in methods for s in test_seeds(f,instances)
            for i in range(runs) for t in times}


def verify_batch(f,tag,methods,times,instances,runs,params,checks):
    rows=read("main_"+f+tag+".jsonl")
    keys=[(r["method"],r["T"],r["inst_seed"],r["run_seed"]) for r in rows]
    wanted=expected(f,methods,times,instances,runs)
    assert len(keys)==len(set(keys)) and set(keys)==wanted, (f,tag,len(keys),len(wanted))
    for r in rows:
        kw=method_params(params,f,r["method"])
        if tag=="_theory":
            kw["dual"]="theory"
        assert kw==r["params"], (f,tag,kw,r["params"])
    return validate(rows,f,checks)


def validate_tuning(f,params,checks):
    rows=read("tune_"+f+".jsonl")
    def encoded(p):
        return json.dumps(p,sort_keys=True)
    methods=list(ORDER)+(["kewiw","kewbase","kewbasex"] if f=="sparse" else [])
    expected={(s,r,m,encoded(kw),t) for _,s,r,m,kw,t in tuning_jobs(f,methods)}
    observed={(r["inst_seed"],r["run_seed"],r["method"],encoded(r["params"]),r["T"]) for r in rows}
    assert len(rows)==len(observed) and observed==expected
    _,best=tune_summary(f)
    assert params[f]=={k:v[0] for k,v in best.items()}
    return validate(rows,f,checks)


def export():
    table,series,summary=[],[],{}
    for f,label in LABELS.items():
        mode="max" if f in ("kinkshift","lb") else "mean"
        summary[f]={}
        for m in M[f]:
            raw,ts,_=cube(f,m,1000)
            vals=stat(raw,mode)
            assert list(ts)==list(H[f])
            summary[f][m]=dict(T=ts,mean=vals.tolist(),slope=fit(ts[1:],vals[1:]),
                               aggregation=mode,instances=raw.shape[0],runs=raw.shape[1])
        for i,t in enumerate(H[f]):
            vals={m:float(summary[f][m]["mean"][i]) for m in M[f]}
            row={"Family":label,"Periods":t,"SGD-KEW":vals["kewlin"],"SGD-UCB":vals["ucb"],
                 "UCB-fine":vals.get("ucbfine",""),"SGD-FKM":vals.get("fkm",""),
                 "Reduction_vs_SGD-UCB_pct":100*(1.-vals["kewlin"]/vals["ucb"])}
            series.append(row)
        terminal=series[-1].copy()
        for m,tag in zip(ORDER,("SGD-KEW","SGD-UCB","UCB-fine","SGD-FKM")):
            terminal[tag+"_slope"]=summary[f].get(m,{}).get("slope","")
        table.append(terminal)
        print(label, "T",terminal["Periods"],"KEW %.3f UCB %.3f reduction %.2f%%"%
              (terminal["SGD-KEW"],terminal["SGD-UCB"],terminal["Reduction_vs_SGD-UCB_pct"]))
    save("summary_main.json",summary)
    write_csv("table1.csv",table)
    write_csv("horizons.csv",series)


def main(main_only=False):
    assert __debug__, "Enable the consistency checks"
    params=None
    markets=json.loads((OUT/"market_checks.json").read_text())
    checks={(a["family"],a["seed"]):a for a in markets}
    assert len(checks)==39 and max(a["lp_abs_error"] for a in markets)<2e-6
    batches={}
    for f in LABELS:
        batches["main_"+f]=verify_batch(f,"",M[f],H[f],*COUNT[f],params,checks)
    export()
    if not main_only:
        for family in ("sparse","dense"):
            rows=read("scaling_"+family+".jsonl")
            keys=[(r["M"],r["inst_seed"],r["method"]) for r in rows]
            wanted={(M,s,m) for M in (2,4,8,16,32) for s in range(10) for m in ("kewlin","ucb","fkm")}
            assert len(keys)==len(set(keys)) and set(keys)==wanted, (family,len(keys))
            for r in rows:
                assert r["params"]==method_params(None,family,r["method"]) and r["T"]==100000
                assert r["spend"]<=r["budget_total"]+1e-7
                assert r["realized_roi"]>=(1.5 if family=="sparse" else 1.3)-1e-9
            batches[family+"_scaling"]=dict(count=len(rows))
        batches["kink_theory"]=verify_batch("kink","_theory",("kewth","kewlin","ucbth"),
                                            T0+(300000,),1,10,params,checks)
        batches["kink_ablation"]=verify_batch("kink","_ablation2",("kewiw","kewbase"),
                                              T0+(300000,),1,10,params,checks)
        for f in TEN_CHANNEL:
            ts,n=(T0,5) if f=="sparse" else ((10000,100000),3)
            batches[f+"_theory"]=verify_batch(f,"_theory",("kewth","kewlin","ucbth"),ts,n,1,params,checks)
        batches["sparse_ablation"]=verify_batch("sparse","_ablation2",("kewiw","kewbase"),
                                                 T0[1:],5,1,params,checks)
        save("verification.json",batches)
    print("Main runs checked", sum(v["count"] for k,v in batches.items() if k.startswith("main_")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--main-only",action="store_true")
    main(p.parse_args().main_only)
