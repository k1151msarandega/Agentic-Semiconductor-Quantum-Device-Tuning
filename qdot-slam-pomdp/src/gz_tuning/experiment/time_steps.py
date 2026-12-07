# src/gz_tuning/experiment/time_steps.py
import sys, time; sys.path.insert(0, '/home/claude/qdot')
import numpy as np, claim1_rmse as C
from candidate_search import select_next_measurement
from qarray_env import QArrayEnv
from noise_model import GaussianReadoutNoise
N=int(sys.argv[1]); batched=sys.argv[2]=="1"
C.CHANNEL="sampled"; C.TRUTH_MODE="prior"; C.INIT="matched"; C.N_PARTICLES=N; C.PRIOR_SCALE=2.0; C.VG_RANGE=(0.0,25.0); C.RESAMPLE_RULE="tempered"
C.set_truth(3); gt=QArrayEnv(C.GROUND_TRUTH); noise=GaussianReadoutNoise(0.05); R=noise.R_matrix()
rng=np.random.default_rng(3); pf=C.build_pf(rng,C.OPTION_SETS["samp"]); ts=[]; tu=[]
for i in range(9):
    t=time.time(); s=select_next_measurement(pf,R,w_discrete=1.0,w_continuous=1.0,vg_range=C.VG_RANGE,n_candidates=C.N_CANDIDATES,T=C.T,seed_points=None,seed_fraction=0.5,seed_jitter_sigma=0.3,rng=rng,acquisition="argmax",batched=batched); a=time.time()-t
    y=C.observe(gt,s.best_vg,rng,noise); t=time.time(); pf.update(y,s.best_vg,R,T=C.T,envs=s.envs,target_ess_frac=0.5)
    if C.should_resample(pf): pf.resample(rng,mu_jitter_scale=0.1)
    b=time.time()-t
    if i>=3: ts.append(a); tu.append(b)
print(f"N={N} batched={batched}: steady-state per step: acquisition {np.mean(ts):.2f}s, filter update {np.mean(tu):.2f}s")
