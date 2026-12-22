"""Generate an MP4 from fixed held-out V3 simulations and saved checkpoints.

No retraining, threshold changes, or selection of visually favorable trajectories.
The arm shows measured angles; torque injection is at the joints, not a contact model.
Requires ffmpeg on PATH for MP4 output.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.lines import Line2D
from threadpoolctl import threadpool_limits
import joblib
from dynamics import simulate, NOMINAL, DT
from estimators import filtered_external
from extended import ROOT, GAIN, SCENARIOS, predict, score, sustained

CASES=("nominal","combined_heavy","weak")
TITLES={"nominal":"Nominal robot","combined_heavy":"Mass +15% and measurement noise ×3","weak":"Weak torque pulse"}
COLORS={"truth":"#dce2eb","raw":"#a2aebd","gmo":"#54b7f1","mlp":"#ff9e55","event":"#f97076"}
BG="#101c2c"; PANEL="#17273b"; GRID="#35465e"; FG="#edf3fb"; MUTED="#adbed2"
SEED=11000

def load_models(out):
    metrics=json.loads((out/"metrics_extended.json").read_text())
    choice=metrics["selected"]
    if choice=="V3 ensemble": model=[joblib.load(out/f"model_v3_seed_{s}.joblib") for s in (11,22,33)]
    elif choice=="GMO+MLP V2": model=joblib.load(ROOT/"baseline/model_seed_11.joblib")
    else: model=joblib.load(out/"model_v3_seed_11.joblib")
    return metrics,model

def make_case(case,metrics,model):
    a=simulate(SEED,**SCENARIOS[case]); truth=filtered_external(a,GAIN)
    gmo=predict(a,None); mlp=predict(a,model)
    active=a[:,9].astype(bool); onset=int(np.flatnonzero(active)[0]); end=onset+int(np.flatnonzero(~active[onset:])[0])
    settings=metrics["settings"]; alarms=[]
    for est,lab in ((gmo,"GMO"),(mlp,metrics["selected"])):
        s=settings[lab]; alarms.append(sustained(score(est),s["persistence"])>s["threshold"])
    return a,truth,gmo,mlp,active,onset,end,alarms

def render(out,video,preview,fps=20):
    metrics,model=load_models(out)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.labelcolor":FG,"xtick.color":MUTED,"ytick.color":MUTED,"text.color":FG})
    fig=plt.figure(figsize=(12.8,7.2),dpi=100,facecolor=BG)
    writer=FFMpegWriter(fps=fps,codec="libx264",bitrate=3200,extra_args=["-pix_fmt","yuv420p","-movflags","+faststart"])
    video.parent.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1), writer.saving(fig,str(video),100):
        for ci,case in enumerate(CASES):
            a,truth,gmo,mlp,active,onset,end,alarms=make_case(case,metrics,model)
            fig.clear()
            fig.text(.045,.947,"EL4033  /  ROBOTICS",color="#8cccf0",fontsize=12,weight="bold")
            fig.text(.045,.902,TITLES[case],fontsize=24,weight="bold")
            fig.text(.955,.947,f"SCENARIO {ci+1} / {len(CASES)}",ha="right",color=MUTED,fontsize=10)
            fig.text(.045,.865,"Held-out rollout 11000 • first injected pulse • slow-motion replay (0.08×)",color=MUTED,fontsize=10)
            robot=fig.add_axes([.045,.315,.38,.50],facecolor=PANEL)
            robot.set(xlim=(-1,1),ylim=(-1,1),aspect="equal",xlabel="x (m)",ylabel="y (m)")
            robot.set_title("Planar 2R robot • measured joint angles",loc="left",fontsize=13,pad=11)
            robot.grid(color=GRID,alpha=.6);robot.tick_params(labelsize=8)
            for sp in robot.spines.values():sp.set_color(GRID)
            robot.axhline(0,color=GRID,lw=.8);robot.axvline(0,color=GRID,lw=.8)
            arm,=robot.plot([],[],color="#7dc3ee",lw=13,solid_capstyle="round",zorder=3)
            joints,=robot.plot([],[],"o",ms=10,mec="#e6f2fb",mew=2,mfc="#36516d",zorder=4)
            impacts,=robot.plot([],[],"o",ms=21,mfc="none",mec=COLORS["event"],mew=2.5,zorder=5)
            robot.text(.025,.03,"Ring = injected joint torque (not contact location)",transform=robot.transAxes,fontsize=8,color=MUTED)
            start=max(0,onset-250); stop=min(len(a)-1,end+300)
            t=(np.arange(start,stop+1)-onset)*DT*1000
            graph=[]
            for j,(y,h) in enumerate(((.595,.206),(.315,.206))):
                ax=fig.add_axes([.514,y,.44,h],facecolor=PANEL)
                ax.set_title(f"Joint {j+1}  |  External torque (N·m)",loc="left",fontsize=12,pad=7)
                ax.grid(color=GRID,alpha=.55)
                ax.axvspan(0,(end-onset)*DT*1000,color=COLORS["event"],alpha=.13)
                ax.set_xlim(t[0],t[-1]);ax.tick_params(labelsize=9)
                allv=np.concatenate((a[start:stop+1,7+j],truth[start:stop+1,j],gmo[start:stop+1,j],mlp[start:stop+1,j]))
                lo,hi=float(allv.min()),float(allv.max());pad=max(.13,(hi-lo)*.14)
                ax.set_ylim(lo-pad,hi+pad)
                for sp in ax.spines.values():sp.set_color(GRID)
                raw,=ax.plot([],[],ls="--",color=COLORS["raw"],lw=1.4)
                ideal,=ax.plot([],[],color=COLORS["truth"],lw=2)
                gl,=ax.plot([],[],color=COLORS["gmo"],lw=1.6)
                ml,=ax.plot([],[],color=COLORS["mlp"],lw=2)
                cursor=ax.axvline(t[0],color="#9cb0c9",lw=1,alpha=.8)
                if j==0:ax.tick_params(labelbottom=False)
                else:ax.set_xlabel("Time relative to collision onset (ms)",fontsize=9)
                graph.append((raw,ideal,gl,ml,cursor))
            handles=[Line2D([0],[0],color=COLORS["raw"],ls="--",label="Injected"),Line2D([0],[0],color=COLORS["truth"],label="Filtered truth"),Line2D([0],[0],color=COLORS["gmo"],label="GMO"),Line2D([0],[0],color=COLORS["mlp"],label="GMO+MLP V3")]
            fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.73,.16),ncol=2,frameon=False,fontsize=10,labelcolor=FG)
            ttext=fig.text(.045,.215,"",fontsize=15,weight="bold")
            gtext=fig.text(.045,.150,"",fontsize=12,weight="bold")
            mtext=fig.text(.045,.105,"",fontsize=12,weight="bold")
            fig.text(.045,.04,"Sensorless estimation • simulation only",fontsize=9,color=MUTED)
            fig.text(.955,.04,"Shaded interval = applied torque pulse",ha="right",fontsize=9,color=MUTED)
            # All signals are drawn at the same actual sample; slowed only in playback.
            sample_ids=np.unique(np.r_[np.arange(start,stop+1,max(1,round(.08/(fps*DT)))),stop])
            for i in sample_ids:
                j0=i-start+1; q1,q2=a[i,1:3]
                x=np.array([0,NOMINAL.length1*np.cos(q1),NOMINAL.length1*np.cos(q1)+NOMINAL.length2*np.cos(q1+q2)])
                y=np.array([0,NOMINAL.length1*np.sin(q1),NOMINAL.length1*np.sin(q1)+NOMINAL.length2*np.sin(q1+q2)])
                arm.set_data(x,y);joints.set_data(x[:2],y[:2])
                mask=np.abs(a[i,7:9])>0;impacts.set_data(x[:2][mask],y[:2][mask])
                for j,(raw,ideal,gl,ml,cursor) in enumerate(graph):
                    for line,v in ((raw,a[:,7+j]),(ideal,truth[:,j]),(gl,gmo[:,j]),(ml,mlp[:,j])):
                        line.set_data(t[:j0],v[start:i+1])
                    cursor.set_xdata([t[j0-1],t[j0-1]])
                ttext.set_text(f"{t[j0-1]:+.0f} ms  |  "+("TORQUE APPLIED" if active[i] else "NO INJECTED TORQUE"))
                ttext.set_color(COLORS["event"] if active[i] else FG)
                for tx,flag,label,c in ((gtext,alarms[0][i],"GMO",COLORS["gmo"]),(mtext,alarms[1][i],"GMO+MLP",COLORS["mlp"])):
                    tx.set_text(f"{label}: "+("ALARM" if flag else "clear"));tx.set_color(c if flag else MUTED)
                if case=="combined_heavy" and i>=onset+(end-onset)//2 and i<onset+(end-onset)//2+4 and preview is not None:
                    fig.savefig(preview,dpi=100,facecolor=BG)
                writer.grab_frame(facecolor=BG)
            print("Rendered",case,flush=True)
    plt.close(fig)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("outputs/reproduksi_v3"))
    p.add_argument("--video",type=Path,default=Path("demo/animasi_robot_v3.mp4"))
    p.add_argument("--preview",type=Path,default=Path("demo/preview.png"))
    a=p.parse_args();render(a.out,a.video,a.preview)
