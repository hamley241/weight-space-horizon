"""POST-HOC (not preregistered): action-level comparison of two Breakout networks on the frozen seeds.
Runs both policies in lockstep from identical env seed and action-RNG seed (sweep.run_episode protocol,
cap 10,000) and records, per episode, the first step at which the sampled actions differ, the number of
steps on which the argmax actions differ while trajectories are still shared, and the max |p_a - p_b|.
Usage (from the repo root, repo venv): python generation/sensitivity/action_level/compare_actions.py <net_a.npz> <net_b.npz> <episodes> <label>"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))  # repo root
from sweep import load_net, OFFSET, CHANNEL_MAP
from minatar import Environment
a_path, b_path, N, label = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
A, B = load_net(a_path), load_net(b_path)
def policy(net, grid):
    w1,b1,w2,b2,w3,b3 = net
    nz = np.flatnonzero(grid.reshape(600))
    h1 = np.tanh(w1[nz].sum(axis=0)+b1) if nz.size else np.tanh(b1)
    logits = np.tanh(h1@w2+b2)@w3+b3
    p = np.exp(logits-logits.max()); return p/p.sum()
out=[]
for ep in range(N):
    env = Environment('breakout', sticky_action_prob=0.1, difficulty_ramping=True)
    off = OFFSET['breakout']; env.seed(10_000_000+off+ep); arng = np.random.RandomState(20_000_000+off+ep)
    own = env.env.channels; srcs=[[own[n] for n in names] for names in CHANNEL_MAP['breakout']]
    env.reset(); grid=np.zeros((10,10,6),dtype=bool)
    first_diff=None; argmax_diff=0; maxdp=0.0; steps=0; cum=0.0
    for step in range(1,10_001):
        s=env.state(); grid[:]=False
        for k,idx in enumerate(srcs):
            if not idx: continue
            acc=s[:,:,idx[0]]
            for j in idx[1:]: acc=acc|s[:,:,j]
            grid[:,:,k]=acc
        pa,pb=policy(A,grid),policy(B,grid)
        maxdp=max(maxdp,float(np.max(np.abs(pa-pb))))
        if int(np.argmax(pa))!=int(np.argmax(pb)): argmax_diff+=1
        u=arng.random_sample()
        aa=min(int(np.searchsorted(np.cumsum(pa),u)),5); ab=min(int(np.searchsorted(np.cumsum(pb),u)),5)
        if aa!=ab and first_diff is None: first_diff=step
        r,done=env.act(aa)   # follow policy A's action; after first_diff the comparison is no longer on shared states
        cum+=r; steps=step
        if done or first_diff is not None: break
    out.append({'ep':ep,'shared_steps':steps,'first_action_diff':first_diff,'argmax_diffs_on_shared':argmax_diff,'max_abs_dp':maxdp,'return_A_on_shared':cum})
n_same=sum(1 for o in out if o['first_action_diff'] is None)
print(f"{label}: episodes {N}; episodes with NO sampled-action difference through termination/10k: {n_same}/{N}; "
      f"episodes with zero argmax differences on shared states: {sum(1 for o in out if o['argmax_diffs_on_shared']==0)}/{N}; "
      f"median shared steps {int(np.median([o['shared_steps'] for o in out]))}; max |dp| over all shared states {max(o['max_abs_dp'] for o in out):.3g}")
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{label}.json"), 'w'))
