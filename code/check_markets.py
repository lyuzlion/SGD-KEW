"""Check the ten-channel markets and verify the optimum with a separate LP."""
from pathlib import Path
import sys, json
import numpy as np
from scipy.optimize import linprog
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from algorithms import theory_dual, UCBPrimal, KEWPrimal
from budget_scenarios import build, FAMILIES
from run_experiments import test_seeds

OUT=HERE.parent/"results"
TRAIN=(8100,8101,8102)
TEST=tuple(test_seeds("sparse",10))

def check_instance(x,f):
    assert all(x.check_assumptions().values())
    bs,beta=x.safe_budget()
    assert 0<bs<=x.R and beta>0 and bs*x.M<x.rho
    opt=x.optimum()
    assert opt["binding"]==("roi" if f=="roi" else "budget")
    assert abs(x.expected_total(opt["alloc"])-opt["opt"])<1.e-7
    if f=="roi":
        assert opt["Bstar"]<x.rho and min(opt["alloc"])>0 and max(opt["alloc"])<x.R
        assert abs(opt["opt"]-x.gamma*opt["Bstar"])<1.e-7
    else:
        assert opt["opt"]>x.gamma*x.rho
    return opt

def check_lp(inst):
    """Solve the continuous benchmark with a cutting-plane LP in (budgets, conversions).
    Add supporting lines at the LP solution until the upper bound is tight. This
    check does not use the order in which the water-filling algorithm buys segments.
    """
    M=inst.M
    objective=np.r_[np.zeros(M),-np.ones(M)]
    mat=[np.r_[np.ones(M),np.zeros(M)],np.r_[inst.gamma*np.ones(M),-np.ones(M)]]
    rhs=[inst.rho,0.]
    added=set()
    def cut(j,b):
        c=inst.channels[j]
        k=np.searchsorted(c.bps,b,side='right')-1
        if (j,k) in added:
            return
        added.add((j,k))
        r=np.zeros(2*M)
        r[j]=-c._slopes[k]
        r[M+j]=1.
        mat.append(r)
        rhs.append(c.vals[k]+r[j]*c.bps[k])
    for j in range(M):
        for b in (0.,inst.R,inst.rho/M):
            cut(j,b)
    for _ in range(100):
        sol=linprog(objective,A_ub=np.array(mat),b_ub=np.array(rhs),bounds=[(0.,inst.R)]*M+[(0.,None)]*M,
                    method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        assert sol.success,sol.message
        b,y=sol.x[:M],sol.x[M:]
        val=np.array([ch.expected(b[j]) for j,ch in enumerate(inst.channels)])
        bad=np.flatnonzero(y-val>1.e-8)
        if len(bad)==0:
            return -sol.fun
        for j in bad:
            cut(j,b[j])
    raise RuntimeError('LP iteration limit')


def grid_value(inst,arms):
    """Expected time-sharing optimum on the given arms. Include safe fallback."""
    grid=np.unique(np.r_[arms,inst.safe_budget()[0]])
    n=len(grid)
    per=np.stack([c.expected(grid) for c in inst.channels])
    costs=np.broadcast_to(grid,per.shape)
    A=np.stack([costs.ravel(),(inst.gamma*costs-per).ravel()])
    sol=linprog(-per.ravel(),A_ub=A,b_ub=[inst.rho,0.],
                A_eq=np.kron(np.eye(inst.M),np.ones((1,n))),b_eq=np.ones(inst.M),
                bounds=(0.,1.),method='highs')
    assert sol.success
    return -sol.fun



def inspect(f,s,tuned,supply=1.,instance=None):
    x=build(f,s,supply=supply) if instance is None else instance
    o=check_instance(x,f)
    opt=o['opt']
    cap=theory_dual(x)[0]
    bs,beta=x.safe_budget()
    leaps=[]; segs=[]; slopes=[]; errors=[]
    assert x.M==10
    for j,c in enumerate(x.channels):
        assert (c.m,c.f)=={'roi':(150,200),'dense':(100,1000),'sparse':(5,3)}[f]
        assert np.isclose(c.probs.sum(),1.) and np.all(c.probs>0)
        assert np.min(np.diff(c.cumcost,axis=1))>0 and np.min(c.ratios)>0
        assert c.cumcost[:,-1].min()>=x.R and np.all(np.diff(c.ratios,axis=1)<=1e-12)
        assert c.realized(np.full(c.f,bs),np.arange(c.f)).min()>=(x.gamma+beta)*bs-1e-10
        ln,sl=c.pieces(x.R)
        assert np.all(np.diff(sl)<=1e-9) and sl.min()>0
        segs.append(len(sl))
        leaps.append(float(np.max(-np.diff(sl),initial=0.)/sl[0]))
        slopes.append([float(sl[0]),float(sl[-1])])
        for b in (bs,x.R/20,x.R/5,x.R/2,x.R,o['alloc'][j]):
            direct=c.probs@c.realized(np.full(c.f,b),np.arange(c.f))
            errors.append(np.abs(direct-c.expected(b)))
    assert max(errors)<1e-7
    if f=="sparse":
        assert max(segs)<=16 and min(leaps)>.25
    if f=="dense":
        assert min(segs)>85000 and max(leaps)<.002
    lp=check_lp(x)
    assert abs(lp-opt)<2e-6, (s,f,lp,opt)
    rec=dict(family=f,seed=s,supply=supply,
             M=x.M,m=x.channels[0].m,f=x.channels[0].f,rho=x.rho,R=x.R,gamma=x.gamma,
             safe=bs,beta=beta,theory_cap=cap,price=o["price"],vmax=x.vmax(),
             opt=opt,allocation=o["alloc"].tolist(),binding=o["binding"],spent=o["Bstar"],
             at_cap=int(np.sum(np.isclose(o["alloc"],x.R))),
             budget_used=o["Bstar"]/x.rho,roi_ratio=opt/(x.gamma*o["Bstar"]),
             pieces=segs,largest_fractional_slope_drop=leaps,initial_final_slopes=slopes,
             max_interpolation_error=float(max(errors)),lp_abs_error=float(abs(lp-opt)))
    if tuned is not None:
        T=200000
        for label,grid in (("ucb",UCBPrimal(x.M,x.R,T,None,**tuned["ucb"]).arms),
                           ("kew",KEWPrimal(x.M,x.R,T,None,W=1.).grid),
                           ("ucbfine",UCBPrimal(x.M,x.R,T,None,**tuned["ucbfine"]).arms)):
            val=grid_value(x,grid)
            assert val<=opt+1.e-7
            rec[label+"_grid_gap"]=float(T*(opt-val)/opt)
            rec[label+"_grid_levels"]=len(grid)
    return rec


if __name__=="__main__":
    assert __debug__
    rows=[]
    for f in FAMILIES:
        for s in TRAIN+TEST:
            rows.append(inspect(f,s,{"ucb":{},"ucbfine":{"rate":0.5}} if s in TEST else None))
        rs=[r for r in rows if r["family"]==f and r['seed'] in TEST]
        print(f,"pieces",np.min([r["pieces"] for r in rs]),np.max([r["pieces"] for r in rs]),
              "largest drop",np.max([r["largest_fractional_slope_drop"] for r in rs]),
              "budget share",np.mean([r["budget_used"] for r in rs]),
              "ROI/target",np.mean([r["roi_ratio"] for r in rs]),
              "LP max error",max(r["lp_abs_error"] for r in rs),
              "grid gaps",{m:float(np.mean([r[m+"_grid_gap"] for r in rs]))
                           for m in ("kew","ucb","ucbfine")},flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"market_checks.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n",encoding="utf8")
