"""
E1-E7: ALL paper experiments. Server version with inline dynamics.
"""
import sys, json, time, numpy as np
from pathlib import Path
sys.path.insert(0, "/root/fch_scripts")
OUT = Path("/root/fch_results"); OUT.mkdir(parents=True, exist_ok=True)
T0 = time.monotonic()

def sim_jin(g, r, T):
    I=np.zeros(T);D=np.zeros(T);I[0]=0.9;D[0]=0.1
    for t in range(1,T):
        rep=1.0 if t==T//2 else 0.0
        I[t]=I[t-1]*(1.0-g*D[t-1])
        D[t]=D[t-1]+0.01*(1.0-I[t-1])-r*rep*D[t-1]
    return np.stack([I,D])

def britt(Z): return Z[1]/(Z[0]+1e-6)

print(70*"="); print("E1-E7: ALL EXPERIMENTS"); print(70*"=")

# ── E1: FIM verify ──
print("\n--- E1: FIM ---")
try:
    d=json.load(open("/root/fch_results/fim_analysis.json"))
    k1=d["K1_single_channel"]["summary"]["500"]["cond_mean"]
    print(f"  K1 cond={k1:.0f} (T=500)")
except Exception as e:
    print(f"  FIM missing: {e}")

# ── E2: K=2 bake-off ──
print("\n--- E2: K=2 Bake-off ---")
WM = {k:np.array(v) for k,v in {
    "jin":[[0.8,0.2],[0.6,0.4]],"ac":[[0.9,0.1],[0.5,0.5]],
    "kh":[[0.7,0.3],[0.85,0.15]],"tu":[[0.6,0.4],[0.7,0.3]],
    "be":[[0.5,0.5],[0.65,0.35]],"ol":[[0.3,0.7],[0.45,0.55]],
}.items()}
NM=list(WM.keys()); TP={"jin":(0.003,0.7),"ac":(0.004,0.6),"kh":(0.005,0.65),
    "tu":(0.0035,0.75),"be":(0.006,0.55),"ol":(0.004,0.5)}
cor=tot=0; conf={n:{m:0 for m in NM} for n in NM}
for s in range(20):
    for tn in NM:
        g,r=TP[tn];Z=sim_jin(g,r,80)
        np.random.seed(s+hash(tn)%10000)
        Y=WM[tn]@Z+np.random.normal(0,0.02,(2,80))
        bm=float("inf")
        for cn in NM:
            for g2 in np.linspace(0.0002,0.012,25):
                for r2 in np.linspace(0.05,0.95,25):
                    m=np.mean((Y-WM[cn]@sim_jin(g2,r2,80))**2)
                    if m<bm: bm,bst=m,cn
        conf[tn][bst]+=1
        if bst==tn: cor+=1
        tot+=1
print(f"  K=2: {cor}/{tot}={cor/tot:.0%}")
json.dump({"win_rate":cor/tot,"correct":cor,"total":tot,"confusion":conf},open(OUT/"e2_k2.json","w"),indent=2)
for tn in NM:
    print(f"    {tn}: {' '.join(f'{conf[tn][m]:3d}' for m in NM)}")

# ── E3: T-scan ──
print("\n--- E3: T-scan ---")
for T in [40,80,150,300]:
    Z=sim_jin(0.003,0.7,T); B=britt(Z)
    print(f"  T={T:3d}: B_max={B.max():.3f} B_last={B[-1]:.3f} collapse={B.max()>1.5}")
for T,g,r in [(300,0.008,0.3),(300,0.012,0.2),(500,0.003,0.7)]:
    Z=sim_jin(g,r,T);B=britt(Z);c=int(np.sum(B>1.5))
    print(f"  T={T:3d} g={g:.4f} r={r:.3f}: B_max={B.max():.3f} collapse_periods={c}")

# ── E4: Noise scan ──
print("\n--- E4: Noise Scan ---")
res={}
for sigma in [0.01,0.02,0.05,0.1,0.2,0.4]:
    cor4=tot4=0
    for s in range(15):
        np.random.seed(s)
        Z=sim_jin(0.003,0.7,80)
        Y=np.array([[0.8,0.2]])@Z+np.random.normal(0,sigma,(1,80))
        bm=float("inf")
        for g in np.linspace(0.0002,0.012,25):
            for r in np.linspace(0.05,0.95,25):
                m=np.mean((Y-np.array([[0.8,0.2]])@sim_jin(g,r,80))**2)
                if m<bm: bm,bg=m,g
        if abs(bg-0.003)<0.002: cor4+=1
        tot4+=1
    res[f"sigma_{sigma}"]={"win_rate":cor4/tot4,"correct":cor4,"total":tot4}
    print(f"  sigma={sigma:.2f}: {cor4}/{tot4}={cor4/tot4:.0%}")
json.dump(res,open(OUT/"e4_noise.json","w"),indent=2)

# ── E5: Pairwise K=3 ──
print("\n--- E5: Pairwise K=3 ---")
WM3 = {k:np.array(v[:3]) for k,v in {
    "jin":[[0.8,0.2],[0.6,0.4],[0.4,0.6]],"ac":[[0.9,0.1],[0.5,0.5],[0.3,0.7]],
    "kh":[[0.7,0.3],[0.85,0.15],[0.55,0.45]],"tu":[[0.6,0.4],[0.7,0.3],[0.5,0.5]],
    "be":[[0.5,0.5],[0.65,0.35],[0.75,0.25]],"ol":[[0.3,0.7],[0.45,0.55],[0.55,0.45]],
}.items()}
cor5=tot5=0; conf5={n:{m:0 for m in NM} for n in NM}
for s in range(15):
    for tn in NM:
        g,r=TP[tn];Z=sim_jin(g,r,80)
        np.random.seed(s+hash(tn)%10000)
        Y=WM3[tn]@Z+np.random.normal(0,0.02,(3,80))
        bm=float("inf")
        for cn in NM:
            for g2 in np.linspace(0.0002,0.012,20):
                for r2 in np.linspace(0.05,0.95,20):
                    m=np.mean((Y-WM3[cn]@sim_jin(g2,r2,80))**2)
                    if m<bm: bm,bst=m,cn
        conf5[tn][bst]+=1
        if bst==tn: cor5+=1
        tot5+=1
print(f"  K=3: {cor5}/{tot5}={cor5/tot5:.0%}")
json.dump({"win_rate":cor5/tot5,"correct":cor5,"total":tot5,"confusion":conf5},open(OUT/"e5_pairwise.json","w"),indent=2)

# ── E6: MIDAS Seshat ──
print("\n--- E6: MIDAS on Seshat ---")
import openpyxl
wb=openpyxl.load_workbook("/root/fch_scripts/Equinox_on_GitHub_June9_2022.xlsx",read_only=True,data_only=True)
ws=wb["TSDat123"]
h=[c.value for c in next(ws.iter_rows(min_row=1,max_row=1))]
rt=[]
for r in ws.iter_rows(min_row=2,values_only=True):
    d=dict(zip(h,r))
    if d.get("PolID") and str(d["PolID"]).startswith("ItLat") and d.get("PolPop"):
        try:
            fv=float(d["PolPop"])
            if fv!=-999: rt.append({"year":float(d.get("Time",0)),"pop":fv})
        except: pass
rt.sort(key=lambda x:x["year"])
pops=np.array([x["pop"] for x in rt])
n_blocks=len(pops)//4
w=np.exp(-np.arange(4)); w/=w.sum()
mida=np.array([np.sum(pops[i*4:(i+1)*4]*w) for i in range(n_blocks)])
simp=np.array([np.mean(pops[i*4:(i+1)*4]) for i in range(n_blocks)])
print(f"  Rome: {len(rt)} points, MIDAS-simple corr={float(np.corrcoef(mida,simp)[0,1]):.3f}")
json.dump({"n_points":len(rt),"corr":float(np.corrcoef(mida,simp)[0,1])},open(OUT/"e6_midas.json","w"))

# ── E7: Verify ──
print("\n--- E7: Hierarchical ---")
try:
    d=json.load(open("/root/fch_results/bayesian_v2.json"))
    print(f"  {len(d['results'])} civs with Bayesian SSM")
    for c,r in d["results"].items():
        print(f"    {c}: gamma={r['gamma']:.4f}+-{r['gamma_std']:.4f}")
except: print("  Not found")

dt=time.monotonic()-T0
print(f"\n{70*'='}\nDONE in {dt:.0f}s")
json.dump({"time":round(dt,1)},open(OUT/"e1_e7_done.json","w"))
