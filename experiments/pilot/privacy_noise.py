"""
PILOT, run on 24 December 2026, before the AIME test plan was committed.
Exploratory: read experiments/pilot/README.md before quoting any number.

Question: if noise (patient-level differential privacy) is added to the
encrypted training, who is protected and what does it cost?

  * PBC cohort, 4 simulated hospitals, 400 random 80/20 splits.
  * One full-batch step per round; each patient's gradient is clipped to C and
    every hospital adds a share of the Gaussian noise.
  * mode "encrypted": the server sees only the sum, so hospitals split the
    noise. It is sized so that the OTHER three hospitals' noise alone gives the
    stated epsilon, i.e. epsilon as faced by a participating hospital.
    mode "plain": no encryption, so each hospital must add all of it.
  * epsilon is stated at delta = 1e-3. recheck.py converts it to 1e-4.
  * Exposure: per-patient membership AUC from the 400 models (parametric, as in
    Knolle et al. 2026). RAW values; recheck.py applies the overlap correction.

Known limits: steps, learning rate and C were chosen on 40 other splits of the
SAME patients, and scaling and imputation use cohort statistics, which the
noise does not cover. So epsilon here is not a complete guarantee.

Run: python experiments/pilot/privacy_noise.py      (about 17 min on 2 cores)
Outputs: results/pilot/privacy_noise_{summary,patients}.csv
"""
import sys, os, itertools, math, time
import numpy as np, pandas as pd, torch
from scipy.stats import norm, rankdata
from scipy.optimize import brentq
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); OUT=os.path.join(ROOT,"results","pilot")
sys.path[:0]=[ROOT, ROOT+"/data"]
import preprocess as P
torch.set_num_threads(2)
raw=pd.read_csv(ROOT+"/data/raw/cirrhosis_uci_878.csv")
hosp=P.assign_hospitals(P.encode(raw)); off=0
for i,h in enumerate(hosp):
    h["pid"]=np.arange(off,off+len(h)); h["hosp"]=i; off+=len(h)
N=off; K=4
def split(seed):
    sp=[P.local_impute(*P.split_hospital(h,seed)) for h in hosp]
    sp=[(P.log_transform(a),P.log_transform(b)) for a,b in sp]
    tr=pd.concat([a for a,_ in sp]); te=pd.concat([b for _,b in sp])
    mu=tr[P.NUMERIC_COLUMNS].mean(); sd=tr[P.NUMERIC_COLUMNS].std(ddof=0)
    d=pd.concat([tr.assign(m=1),te.assign(m=0)]); d[P.NUMERIC_COLUMNS]=(d[P.NUMERIC_COLUMNS]-mu)/sd
    d=d.sort_values("pid"); return d[P.FEATURE_COLUMNS].to_numpy(np.float32), d.m.to_numpy(np.float32), d[P.TARGET_COLUMN].to_numpy(int)
def data(seeds):
    r=[split(s) for s in seeds]
    return torch.tensor(np.stack([a for a,_,_ in r])), torch.tensor(np.stack([b for _,b,_ in r])), r[0][2]
def sigma_for(eps,T,delta=1e-3):
    if eps is None: return 0.
    f=lambda mu: norm.cdf(-eps/mu+mu/2)-math.exp(eps)*norm.cdf(-eps/mu-mu/2)-delta
    mu=brentq(f,1e-3,20 if eps>5 else 8); return math.sqrt(T)/mu
def train(X,M,y,sizes,T,lr,C,noise_sum_std,seed):
    S=X.shape[0]; g=torch.Generator().manual_seed(seed); Y=torch.nn.functional.one_hot(torch.tensor(y),3).float()
    prm=[]
    for a,b in zip(sizes[:-1],sizes[1:]):
        bd=1/math.sqrt(a) if len(sizes)>2 else 0.
        prm+= [ (torch.rand(S,a,b,generator=g)*2-1)*bd, (torch.rand(S,1,b,generator=g)*2-1)*bd ]
    m1=[torch.zeros_like(p) for p in prm]; m2=[torch.zeros_like(p) for p in prm]; n=M.sum(1).view(S,1,1)
    L=len(sizes)-1
    def fwd():
        acts=[X]; h=X
        for l in range(L):
            z=torch.baddbmm(prm[2*l+1],h,prm[2*l]); h=torch.relu(z) if l<L-1 else z; acts.append(h)
        return acts
    for t in range(1,T+1):
        acts=fwd(); d=torch.softmax(acts[-1],2)-Y; ds=[None]*L
        for l in range(L-1,-1,-1):
            ds[l]=d
            if l: d=torch.bmm(d,prm[2*l].transpose(1,2))*(acts[l]>0)
        if C is None: w=M.unsqueeze(2)
        else:
            nsq=sum((acts[l].square().sum(2)+1)*ds[l].square().sum(2) for l in range(L))
            w=(M*torch.clamp(C/nsq.sqrt().clamp_min(1e-12),max=1.)).unsqueeze(2)
        for l in range(L):
            dw=ds[l]*w
            for j,gr in ((2*l,torch.bmm(acts[l].transpose(1,2),dw)),(2*l+1,dw.sum(1,keepdim=True))):
                if noise_sum_std: gr=gr+torch.randn(gr.shape,generator=g)*noise_sum_std
                gr=gr/n
                m1[j].mul_(.9).add_(gr,alpha=.1); m2[j].mul_(.999).addcmul_(gr,gr,value=.001)
                prm[j].addcdiv_(m1[j]/(1-.9**t),(m2[j]/(1-.999**t)).sqrt()+1e-8,value=-lr)
    return torch.softmax(fwd()[-1],2).numpy()
def auc_test(pr,M,y,c):
    out=[]
    for s in range(len(pr)):
        te=M[s].numpy()==0; yy=y[te]==c; r=rankdata(pr[s,te,c]); a=yy.sum(); b=(~yy).sum()
        out.append((r[yy].sum()-a*(a+1)/2)/(a*b) if a and b else np.nan)
    return np.array(out)
def patient_auc(pr,M,y):
    p=np.clip(pr[:,np.arange(N),y],1e-7,1-1e-7); phi=np.log(p/(1-p)); M=M.numpy()>0
    a=np.where(M,phi,np.nan); b=np.where(~M,phi,np.nan)
    return norm.cdf((np.nanmean(a,0)-np.nanmean(b,0))/np.sqrt(np.nanvar(a,0,ddof=1)+np.nanvar(b,0,ddof=1)))
def nstd(eps,T,C,mode):
    s=sigma_for(eps,T)*(C or 0)
    return s*(math.sqrt(K) if mode=="plain" else math.sqrt(K/(K-1)))   # noise std of the SUM over hospitals
if __name__=="__main__":
    t0=time.time()
    Xt,Mt,y=data(range(5000,5040)); S=400; Xe,Me,_=data(range(9000,9000+S)); print("data",round(time.time()-t0),"s", N, np.bincount(y),flush=True)
    rows=[]; keep={}
    for name,sizes in (("mlp",[17,64,32,3]),("linear",[17,3])):
        for eps,mode in [(None,"none")]+[(e,m) for e in (1,3,8) for m in ("plain","encrypted")]:
            best=(-1,)
            for T in (10,20,40,80):
                for lr in ((.003,.01,.03) if name=="mlp" else (.01,.03,.1)):
                    for C in ((None,) if eps is None else (.5,1.)):
                        a=np.nanmean(auc_test(train(Xt,Mt,y,sizes,T,lr,C,nstd(eps,T,C,mode),1),Mt,y,2))
                        if a>best[0]: best=(a,T,lr,C)
            _,T,lr,C=best
            pr=train(Xe,Me,y,sizes,T,lr,C,nstd(eps,T,C,mode),2); d=auc_test(pr,Me,y,2); tx=auc_test(pr,Me,y,1); pa=patient_auc(pr,Me,y); keep[f"{name}_{eps}_{mode}"]=pa
            rows.append(dict(model=name,eps=eps or np.inf,mode=mode,T=T,lr=lr,C=C,auroc_death=d.mean(),sd=d.std(ddof=1),auroc_transplant=np.nanmean(tx),
              **{f"mia_{k}":pa[y==c].mean() for c,k in enumerate(["alive","transplant","died"])},mia_all=pa.mean(),max_mia=pa.max(),n_over_07=int((pa>.7).sum()),n_tx_over_07=int((pa[y==1]>.7).sum())))
            print(round(time.time()-t0),"s",{k:(round(v,3) if isinstance(v,float) else v) for k,v in rows[-1].items()},flush=True)
    os.makedirs(OUT,exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT+"/privacy_noise_summary.csv",index=False)
    pd.DataFrame({"patient":np.arange(N),"outcome":np.array(P.TARGET_CLASSES)[y],**keep}).to_csv(OUT+"/privacy_noise_patients.csv",index=False)
