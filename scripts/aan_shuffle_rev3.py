"""Exposure-timing permutation benchmarks for the coauthor model (Table 1, column 1).
Only the alters' adoption years are reassigned; the focal outcomes and the risk-set rows are kept fixed, so each draw asks
whether exposure computed from reassigned alter dates predicts the observed first mentions as well as exposure from the real dates.
Scheme "stratified": adoption years permuted among each family's adopters within strata of field and two-year entry cohort.
Scheme "feasible": the same strata, but years are exchanged only between adopters for whom both years are years in which they
published in the corpus. This is a Markov chain of reciprocal swaps started at the observed dates (burn-in rounds, then 5 rounds
between saved draws); adopters are paired at random within each stratum in every round. Successive draws are dependent, and the
chain samples only the part of the feasible assignment space that reciprocal swaps can reach from the observed dates.
Focal-alter pairs that adopted in the same original year are excluded from exposure in every draw (a fixed mask computed from
the observed dates); AAN_NOMASK=1 drops this exclusion.
python aan_shuffle_rev3.py <inputs_dir> <scheme> [n_draws] [seed] [burn_in] [tag]"""
import sys, os, gc, warnings
from itertools import combinations
import numpy as np, pandas as pd, pyfixest as pf_
warnings.filterwarnings("ignore")
IN, SCHEME = sys.argv[1], sys.argv[2]; NDRAW = int(sys.argv[3]) if len(sys.argv) > 3 else 999
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else None; BURN = int(sys.argv[5]) if len(sys.argv) > 5 else 50
TAG = sys.argv[6] if len(sys.argv) > 6 else ""; NOMASK = os.environ.get("AAN_NOMASK") == "1"
CA = os.environ.get("AAN_CACHE", "cache"); OUT = "tables_rev3"; os.makedirs(OUT, exist_ok=True)
REL = np.array([2012, 2020, 2014, 2016, 2015, 2018, 2014, 2020])
Z = np.load(f"{IN}/aan_core.npz"); ap, ar, pfor = Z["au_pub"], Z["au_res"], Z["pub_for"]
py = Z["pub_year"].astype(np.int32); pf = Z["pub_fam"].astype(np.int64); nR = int(ar.max()) + 1
ay = py[ap]; key = ar.astype(np.int64) * 64 + (ay - 2000)
ukey, inv = np.unique(key, return_inverse=True)
mask = np.zeros(len(ukey), np.int64); np.bitwise_or.at(mask, inv, pf[ap])
rr = (ukey // 64).astype(np.int32); yy = (ukey % 64 + 2000).astype(np.int32)
entry = np.full(nR, 9999, np.int32); np.minimum.at(entry, rr, yy)
adopt = np.full((nR, 8), 9999, np.int32)
for g in range(8):
    m = ((mask >> g) & 1).astype(bool) & (yy >= REL[g]); np.minimum.at(adopt[:, g], rr[m], yy[m])
def active(r, t):
    k = r.astype(np.int64) * 64 + (t - 2000); i = np.minimum(np.searchsorted(ukey, k), len(ukey) - 1); return ukey[i] == k
ent = ay == entry[ar]; divent = np.zeros((nR, 23), np.int32); bits = pfor[ap]
for b in range(23): divent[:, b] = np.bincount(ar[((bits >> b) & 1).astype(bool) & ent], minlength=nR)
field = divent.argmax(1); del divent, bits
stratum = field.astype(np.int64) * 100 + (entry - 1990) // 2
o = np.argsort(ap, kind="stable"); sp, sr = ap[o], ar[o]
starts = np.r_[0, np.flatnonzero(np.diff(sp)) + 1]; sizes = np.diff(np.r_[starts, len(sp)])
I, J, Y = [], [], []
for k in range(2, 26):
    sel = starts[sizes == k]
    if len(sel) == 0: continue
    M = sr[sel[:, None] + np.arange(k)]; yr = py[sp[sel]]; c = np.array(list(combinations(range(k), 2)))
    a, b = M[:, c[:, 0]].ravel(), M[:, c[:, 1]].ravel(); y2 = np.repeat(yr, len(c)); kp = a != b
    I += [a[kp], b[kp]]; J += [b[kp], a[kp]]; Y += [y2[kp], y2[kp]]
ek = np.concatenate(I).astype(np.int64) * nR + np.concatenate(J); Y = np.concatenate(Y).astype(np.int32); del I, J
oo = np.lexsort((Y, ek)); ek, Y = ek[oo], Y[oo]; first = np.r_[True, ek[1:] != ek[:-1]]
E_i = (ek[first] // nR).astype(np.int32); E_j = (ek[first] % nR).astype(np.int32); E_y = Y[first]; del ek, Y, oo; gc.collect()
df = pd.read_pickle(f"{CA}/panel_rev3.pkl")   
ds = df[["y", "rid", "fe_e", "l_D", "l_npap_lag", "l_cumprev", "exper", "inst_share_e"]].copy()
qi, qg, qt = df.rid.values, df.g.values, df.t.values; del df; gc.collect()
coad = [(adopt[E_i, g] == adopt[E_j, g]) & (adopt[E_j, g] < 9999) & (not NOMASK) for g in range(8)]
def ebins(am):
    tot = np.zeros(len(qi), np.int32)
    for g in range(8):
        aj = am[E_j, g]; sel = (aj < 9999) & ~coad[g]
        comp = np.sort(E_i[sel].astype(np.int64) * 64 + (np.maximum(E_y[sel], aj[sel]) + 1 - 2000))
        r = qg == g; k = qi[r].astype(np.int64) * 64
        tot[r] = np.searchsorted(comp, k + (qt[r] - 2000), "right") - np.searchsorted(comp, k, "left")
    return np.minimum(tot, 3)
def est(e):
    for b in [1, 2, 3]: ds[f"E{b}"] = (e == b).astype(np.int8)
    m = pf_.feols("y ~ E1 + E2 + E3 + l_D + l_npap_lag + l_cumprev + exper + inst_share_e | fe_e", data=ds, vcov="iid")
    c = m.coef()[["E1", "E2", "E3"]].values; del m; gc.collect(); return c
groups = []
for g in range(8):
    idx = np.flatnonzero(adopt[:, g] < 9999); st = stratum[idx]; oz = np.argsort(st, kind="stable")
    idx, st = idx[oz], st[oz]; cut = np.r_[0, np.flatnonzero(np.diff(st)) + 1, len(st)]
    groups.append((idx, cut, np.repeat(np.arange(len(cut) - 1), np.diff(cut))))
rng = np.random.default_rng(SEED if SEED is not None else (20261230 if SCHEME == "stratified" else 20261231))
# adopters that the earlier global pairing rule could never pair within their stratum (two-member strata starting at an odd
# position of the stratum-sorted list), and adopters alone in their stratum (fixed under any pairing rule)
frozen_old = singletons = 0
for idx, cut, sid in groups:
    sz = np.diff(cut); frozen_old += int(2 * ((sz == 2) & (cut[:-1] % 2 == 1)).sum()); singletons += int((sz == 1).sum())
obs = est(ebins(adopt)); perm = []; infeas = []; accr = []; disp = []; isadopt = adopt < 9999; ever = np.zeros_like(isadopt)
state = adopt.copy()
def swap_round(am):
    prop = acc = 0
    for g, (idx, cut, sid) in enumerate(groups):
        n = len(idx); pos = np.lexsort((rng.random(n), sid))          # random order within each stratum (positions stay in their stratum)
        loc = np.arange(n) - cut[sid]                                  # rank within the stratum
        size = np.diff(cut)[sid]; first = (loc % 2 == 0) & (loc + 1 < size)
        a, b = pos[np.flatnonzero(first)], pos[np.flatnonzero(first) + 1]
        ia, ib = idx[a], idx[b]; ya, yb = am[ia, g], am[ib, g]
        ok = active(ia, yb) & active(ib, ya) & (ya != yb)
        am[ia[ok], g], am[ib[ok], g] = yb[ok], ya[ok]; prop += len(a); acc += int(ok.sum())
    return acc / max(prop, 1)
if SCHEME == "feasible":
    for _ in range(BURN): swap_round(state)
for k in range(NDRAW):
    if SCHEME == "stratified":
        am = adopt.copy(); bad = 0; tot = 0
        for g, (idx, cut, sid) in enumerate(groups):
            v = adopt[idx, g].copy()
            for a, b in zip(cut[:-1], cut[1:]):
                if b - a > 1: v[a:b] = rng.permutation(v[a:b])
            am[idx, g] = v; bad += int((~active(idx, v)).sum()); tot += len(idx)
        infeas.append(bad / tot)
    else:
        accr.append(np.mean([swap_round(state) for _ in range(5)])); am = state
        disp.append(float((state != adopt)[isadopt].mean())); ever |= state != adopt
    perm.append(est(ebins(am)))
    if (k + 1) % 50 == 0:
        print(k + 1, np.array(perm).mean(0).round(4), flush=True)
perm = np.array(perm)
out = pd.DataFrame(perm, columns=["E1", "E2", "E3"]); out["kind"] = "permuted"
res = pd.concat([pd.DataFrame([obs], columns=["E1", "E2", "E3"]).assign(kind="observed"), out])
if infeas: res["infeasible_share"] = [np.nan] + infeas
if accr: res["acceptance_rate"] = [np.nan] + accr; res["displacement"] = [np.nan] + disp
name = f"t_shuffle_{SCHEME}{'_nomask' if NOMASK else ''}{TAG}"
res.to_csv(f"{OUT}/{name}.csv", index=False)
if SCHEME == "feasible":
    ac = {f"E{b}_lag{l}": float(pd.Series(perm[:, b - 1]).autocorr(l)) for b in [1, 2, 3] for l in [1, 5, 10]}
    info = dict(frozen_old_rule=frozen_old, singletons=singletons, n_adopters=int(isadopt.sum()), final_displacement=disp[-1],
                mean_displacement=float(np.mean(disp)), ever_moved=float(ever[isadopt].mean()), mean_acceptance=float(np.mean(accr)), **ac)
    pd.Series(info).to_csv(f"{OUT}/{name}_diagnostics.csv"); print(info)
pv = (1 + (perm >= obs).sum(0)) / (len(perm) + 1)
print("observed", obs.round(4), "| permuted mean", perm.mean(0).round(4), "max", perm.max(0).round(4), "p", pv,
      "| infeasible share", round(float(np.mean(infeas)), 3) if infeas else "")
