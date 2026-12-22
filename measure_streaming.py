"""Repeat the timing-only part of the frozen benchmark."""
import argparse,json
from pathlib import Path
import joblib
from threadpoolctl import threadpool_limits
from dynamics import simulate
from extended import ROOT,SCENARIOS,timing

def main(out):
    path=out/"metrics_extended.json"; d=json.loads(path.read_text())
    m=[joblib.load(out/f"model_v3_seed_{i}.joblib") for i in (11,22,33)]
    models={"GMO":None,"GMO+MLP V2":joblib.load(ROOT/"baseline/model_seed_11.joblib"),"V3 seed 11":m[0],"V3 ensemble":m}
    run=simulate(11000,**SCENARIOS["combined_heavy"])
    d["timing"]={k:timing(run,v,d["settings"][k]["persistence"],d["settings"][k]["threshold"]) for k,v in models.items()}
    path.write_text(json.dumps(d,indent=2,allow_nan=False),encoding="utf8")
    print(json.dumps(d["timing"],indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=Path("outputs/extended"))
    with threadpool_limits(limits=1):main(p.parse_args().out)
