"""Render fixed example traces after the extended benchmark (no selection by appearance)."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from threadpoolctl import threadpool_limits
from dynamics import simulate
from estimators import filtered_external
from extended import ROOT, GAIN, SCENARIOS, predict, score, sustained

def main(out):
    result=json.loads((out/"metrics_extended.json").read_text())
    chosen=result["selected"]
    old=joblib.load(ROOT/"baseline/model_seed_11.joblib")
    if chosen=="GMO+MLP V2": model=old
    elif chosen=="V3 ensemble": model=[joblib.load(out/f"model_v3_seed_{s}.joblib") for s in (11,22,33)]
    else: model=joblib.load(out/"model_v3_seed_11.joblib")
    for case in ("weak","combined_heavy","asymmetric_friction"):
        run=simulate(11000,**SCENARIOS[case])
        truth=filtered_external(run,GAIN)
        start=np.flatnonzero(run[:,9])[0]; end=start+np.flatnonzero(run[start:,9]==0)[0]
        idx=slice(start-100,end+150)
        t=(run[idx,0]-run[start,0])*1000
        fig,axs=plt.subplots(3,1,figsize=(8,6.5),sharex=True,layout="constrained",gridspec_kw={"height_ratios":[2,2,1]})
        for label,m,color in [("GMO",None,"#0070a8"),(chosen,model,"#ba472c")]:
            est=predict(run,m); s=result["settings"][label]
            alarm=sustained(score(est),s["persistence"])>s["threshold"]
            for j in range(2):axs[j].plot(t,est[idx,j],color=color,label=label,linewidth=1.1)
            axs[2].step(t,alarm[idx].astype(float)+(1.2 if label==chosen else 0),where="post",color=color,label=label)
        for j in range(2):
            axs[j].plot(t,run[idx,7+j],ls="--",color=".55",label="Injected torque")
            axs[j].plot(t,truth[idx,j],color="black",label="Filtered truth")
            axs[j].set_ylabel(f"Joint {j+1} (N m)")
        for a in axs:
            a.axvspan(0,(run[end,0]-run[start,0])*1000,color=".8",alpha=.3)
            a.grid(alpha=.2)
        axs[0].legend(ncol=2,fontsize=8);axs[2].set_yticks([0,1,1.2,2.2],["GMO off","GMO on","MLP off","MLP on"],fontsize=8);axs[2].set_xlabel("Time from impact onset (ms)")
        fig.suptitle(f"{case}: fixed first held-out rollout")
        fig.savefig(out/f"example_{case}.png",dpi=180);plt.close(fig)

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--out",type=Path,default=Path("outputs/extended"))
    with threadpool_limits(limits=1):main(parser.parse_args().out)
