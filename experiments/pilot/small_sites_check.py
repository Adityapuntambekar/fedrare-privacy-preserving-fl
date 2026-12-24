"""
PILOT, run on 24 December 2026, before the AIME test plan was committed.
Exploratory: read experiments/pilot/README.md before quoting any number.

Part 1 (PBC): does a 15-patient hospital still gain from the federation when
its own model is a tougher baseline (ridge logistic regression, random forest)?
Same training patients as experiments/small_sites.py.

Part 2 (heart disease): the small-site experiment on four REAL hospitals
(Cleveland, Hungary, Switzerland, Long Beach VA; 920 patients). Same network,
rounds and early stopping as experiments/small_sites.py. The columns slope, ca
and thal are left out because they are mostly missing outside Cleveland; other
gaps get the hospital's training median. FLamby instead drops incomplete rows
and keeps 740 patients, so numbers are not comparable one to one.

The p-values printed here treat overlapping splits as independent and are too
small. Use recheck.py for the corrected ones.

Run: python experiments/pilot/small_sites_check.py 20   (about 15 min)
Outputs: results/pilot/{pbc_local_baselines,heart_small_sites}.csv
"""
import sys, os, copy, time
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from scipy.stats import wilcoxon, t as tt
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); OUT=os.path.join(ROOT,"results","pilot"); os.makedirs(OUT,exist_ok=True)
sys.path[:0]=[ROOT, ROOT+"/data", ROOT+"/server"]
import preprocess as P
torch.set_num_threads(1); t0=time.time()
def auc(y,p): return roc_auc_score(y,p) if len(np.unique(y))==2 else np.nan
def ridge(xtr,ytr,xte):
    if len(np.unique(ytr))<2: return np.full(len(xte),.5)
    k=min(5,np.bincount(ytr).min())
    m=LogisticRegressionCV(Cs=[.01,.03,.1,.3,1],cv=int(k),scoring="neg_log_loss",max_iter=2000) if k>=3 else LogisticRegression(C=.1,max_iter=2000)
    return m.fit(xtr,ytr).predict_proba(xte)[:,1]
def forest(xtr,ytr,xte):
    if len(np.unique(ytr))<2: return np.full(len(xte),.5)
    return RandomForestClassifier(300,min_samples_leaf=2,random_state=0).fit(xtr,ytr).predict_proba(xte)[:,1]
def ci(x):
    x=np.asarray(x,float); x=x[~np.isnan(x)]; h=tt.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)); return f"{x.mean():+.3f} [{x.mean()-h:+.3f},{x.mean()+h:+.3f}] n={len(x)}"
# ---- part 1: PBC, tougher local baselines on the same training patients as experiments/small_sites.py
raw,_=P.load_raw_dataset(); saved=pd.read_csv(ROOT+"/results/small_sites/runs.csv",dtype={"size":str}).set_index(["repeat","hospital","size"])
rows=[]; pooled=[]
for rep in range(20):
    seed=1000+rep; base=P.build_federation(seed,raw)
    A=pd.concat([h["train"] for h in base]); B=pd.concat([h["test"] for h in base]); F=P.FEATURE_COLUMNS
    ya=(A[P.TARGET_COLUMN]==2).astype(int).to_numpy(); yb=(B[P.TARGET_COLUMN]==2).astype(int).to_numpy()
    pooled.append(auc(yb,ridge(A[F].to_numpy(),ya,B[F].to_numpy())))
    for h in range(4):
        for size in (15,25,40,None):
            tr=base[h]["train"]
            if size: tr=tr.sample(n=min(size,len(tr)),random_state=seed)
            te=base[h]["test"]; y=(tr[P.TARGET_COLUMN]==2).astype(int).to_numpy(); yt=(te[P.TARGET_COLUMN]==2).astype(int).to_numpy(); k=(rep,h+1,str(size or "all"))
            rows.append(dict(rep=rep,h=h+1,size=k[2],mlp=saved.loc[k].auroc_alone,fed=saved.loc[k].auroc_federated,ridge=auc(yt,ridge(tr[F].to_numpy(),y,te[F].to_numpy())),forest=auc(yt,forest(tr[F].to_numpy(),y,te[F].to_numpy()))))
d=pd.DataFrame(rows); d.to_csv(OUT+"/pbc_local_baselines.csv",index=False)
print("PBC pooled ridge logistic AUROC",np.mean(pooled).round(3),np.std(pooled,ddof=1).round(3))
print(d.groupby("size",sort=False)[["mlp","ridge","forest","fed"]].mean().round(3).to_string())
for s in ("15","25","40","all"):
    q=d[d["size"]==s]
    for b in ("mlp","ridge","forest"): print("PBC size",s,"federated minus",b,ci(q.fed-q[b]),"p=%.2g"%wilcoxon((q.fed-q[b]).dropna()).pvalue)
print(round(time.time()-t0),"s",flush=True)
# ---- part 2: four real hospitals, UCI heart disease
D=ROOT+"/data/heart/processed.%s.data"
cols="age sex cp trestbps chol fbs restecg thalach exang oldpeak slope ca thal num".split()
num=["age","trestbps","chol","thalach","oldpeak"]; H=[]
for nme in ("cleveland","hungarian","switzerland","va"):
    x=pd.read_csv(D%nme,names=cols,na_values="?"); x["chol"]=x.chol.replace(0,np.nan); x["trestbps"]=x.trestbps.replace(0,np.nan)
    o=x[num+["sex","fbs","exang"]].copy()
    for c in (1,2,3): o[f"cp{c}"]=(x.cp==c).astype(float)
    for c in (1,2): o[f"ecg{c}"]=(x.restecg==c).astype(float)
    o["y"]=(x.num>0).astype(int); H.append(o); print(nme,len(o),"with disease",o.y.mean().round(2),"missing",int(o.isna().sum().sum()))
FT=[c for c in H[0].columns if c!="y"]
class Net(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.net=torch.nn.Sequential(torch.nn.Linear(len(FT),64),torch.nn.ReLU(),torch.nn.Dropout(DROP),torch.nn.Linear(64,32),torch.nn.ReLU(),torch.nn.Dropout(DROP),torch.nn.Linear(32,2))
    def forward(s,x): return s.net(x)
from hospital_node.model import CirrhosisMLP
DROP=[m.p for m in CirrhosisMLP().net if isinstance(m,torch.nn.Dropout)][0]; print("dropout",DROP)
T=lambda f:(torch.tensor(f[FT].to_numpy(np.float32)),torch.tensor(f.y.to_numpy()))
CE=torch.nn.functional.cross_entropy
def epochs(m,x,y,E,opt):
    m.train()
    for _ in range(E):
        for b in torch.randperm(len(x)).split(16): opt.zero_grad(set_to_none=True); CE(m(x[b]),y[b]).backward(); opt.step()
def ev(m,x,y):
    m.eval()
    with torch.no_grad(): return float(CE(m(x),y))
def prob(m,x):
    m.eval()
    with torch.no_grad(): return torch.softmax(m(x),1)[:,1].numpy()
def mia(m,a,b):
    m.eval(); s=[]
    with torch.no_grad():
        for x,y in (a,b): s.append(-CE(m(x),y,reduction="none").numpy())
    return roc_auc_score(np.r_[np.ones(len(s[0])),np.zeros(len(s[1]))],np.concatenate(s))
def st(y): return y if np.bincount(y,minlength=2).min()>=2 else None
rows=[]; REPS=int(sys.argv[1]) if len(sys.argv)>1 else 20
for rep in range(REPS):
    seed=1000+rep; sp=[]
    for h in H:
        a,b=train_test_split(h,test_size=.2,random_state=seed,stratify=h.y); med=a[FT].median(); sp.append((a.fillna(med),b.fillna(med)))
    al=pd.concat([a for a,_ in sp]); mu,sd=al[num].mean(),al[num].std(ddof=0)
    for a,b in sp:
        for f in (a,b): f[num]=((f[num]-mu)/sd).fillna(0.); f[FT]=f[FT].fillna(0.)
    for h in range(4):
        for size in (15,None):
            fed=[]
            for i,(a,b) in enumerate(sp):
                if i==h and size:
                    a=a.sample(n=size,random_state=seed)
                try: f,v=train_test_split(a,test_size=.2,random_state=seed,stratify=a.y)
                except ValueError: f,v=train_test_split(a,test_size=.2,random_state=seed)
                fed.append((T(f),T(v),T(b),a))
            (xf,yf),(xv,yv),(xt,yt),a=fed[h]
            torch.manual_seed(rep); m=Net(); o=torch.optim.Adam(m.parameters(),lr=.01); best=(ev(m,xv,yv),copy.deepcopy(m.state_dict()))
            for e in range(36):
                epochs(m,xf,yf,1,o); l=ev(m,xv,yv)
                if l<best[0]: best=(l,copy.deepcopy(m.state_dict()))
            m.load_state_dict(best[1]); alone=auc(yt.numpy(),prob(m,xt))
            torch.manual_seed(rep); g=Net(); n=np.array([len(q[0][1]) for q in fed],float); nv=np.array([len(q[1][1]) for q in fed],float); best=(np.inf,)
            for r in range(12):
                cw=[]
                for q in fed:
                    c=copy.deepcopy(g); epochs(c,*q[0],3,torch.optim.Adam(c.parameters(),lr=.01)); cw.append(c.state_dict())
                g.load_state_dict({k:sum(w*c[k] for w,c in zip(n/n.sum(),cw)) for k in cw[0]}); l=np.average([ev(g,*q[1]) for q in fed],weights=nv)
                if l<best[0]: best=(l,copy.deepcopy(g.state_dict()),copy.deepcopy(cw[h]))
            g.load_state_dict(best[1]); u=Net(); u.load_state_dict(best[2]); non=(torch.cat([xv,xt]),torch.cat([yv,yt]))
            rows.append(dict(rep=rep,h=h,size=size or "all",mlp=alone,ridge=auc(yt.numpy(),ridge(a[FT].to_numpy(),a.y.to_numpy(),xt.numpy())),fed=auc(yt.numpy(),prob(g,xt)),exposure=mia(u,(xf,yf),non)))
    print("rep",rep,round(time.time()-t0),"s",flush=True) if rep%5==4 else None
d=pd.DataFrame(rows); d.to_csv(OUT+"/heart_small_sites.csv",index=False)
print(d.groupby(["size"])[["mlp","ridge","fed","exposure"]].mean().round(3).to_string()); print(d.groupby(["h","size"])[["mlp","ridge","fed","exposure"]].mean().round(3).to_string())
a=d[d["size"]==15].set_index(["rep","h"]); b=d[d["size"]=="all"].set_index(["rep","h"])
for s,q in (("15",a),("all",b)):
    for k in ("mlp","ridge"): print("heart size",s,"federated minus",k,ci(q.fed-q[k]))
print("gain small-full",ci((a.fed-a.mlp)-(b.fed-b.mlp)),"p=%.2g"%wilcoxon(((a.fed-a.mlp)-(b.fed-b.mlp)).dropna(),alternative="greater").pvalue)
print("exposure small-full",ci(a.exposure-b.exposure),"p=%.2g"%wilcoxon((a.exposure-b.exposure).dropna(),alternative="greater").pvalue); print(round(time.time()-t0),"s")
