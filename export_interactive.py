"""Export an offline, interactive replay of all 14 fixed held-out scenarios."""
import argparse,json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from animate_robot import load_models, make_case, DT, SCENARIOS

def main(out,destination):
    metrics,model=load_models(out)
    cases={}
    for name in SCENARIOS:
        a,truth,gmo,mlp,active,onset,end,alarms=make_case(name,metrics,model)
        start=onset-250; stop=end+300
        sl=slice(start,stop+1)
        cases[name]={"t":(np.arange(start,stop+1)-onset).tolist(),"end":end-onset,"q":np.round(a[sl,1:3],5).tolist(),
          "raw":np.round(a[sl,7:9],4).tolist(),"truth":np.round(truth[sl],4).tolist(),
          "gmo":np.round(gmo[sl],4).tolist(),"mlp":np.round(mlp[sl],4).tolist(),
          "alarms":np.column_stack(alarms)[sl].astype(int).tolist()}
    source=Path(__file__).with_name("interactive_template.html").read_text(encoding="utf8")
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(source.replace("__SIMULATION_DATA__",json.dumps(cases,separators=(",",":"))),encoding="utf8")
    print("Interactive replay saved:",destination)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=Path("outputs/reproduksi_v3"));p.add_argument("--html",type=Path,default=Path("demo/simulator.html"))
    a=p.parse_args()
    with threadpool_limits(limits=1):main(a.out,a.html)
