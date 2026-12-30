"""AIAdoptionNetworks, third revision.

python aan_revision3.py <inputs_dir>
env: AAN_CACHE = cache folder; AAN_STAGE = main | strat | defs | useval; AAN_SUBSET = all | epmc | use; AAN_RULE = mention | use
Inputs: aan_core.npz, orgs.csv.gz, aan_refs.npz, aan_funders.npz, aan_validation.npz
Outputs: CSV tables in ./tables_rev3 (_epmc: Europe PMC coverage universe; _use: classified full texts)
"""
import sys, os, gc, json, warnings
from itertools import combinations
import numpy as np, pandas as pd, pyfixest as pf_
warnings.filterwarnings("ignore")

IN = sys.argv[1] if len(sys.argv) > 1 else "."
STAGE = os.environ.get("AAN_STAGE", "main"); SUBSET = os.environ.get("AAN_SUBSET", "all")
RULE = os.environ.get("AAN_RULE", "mention")   # in the use universe: mention (Dimensions full text) | use (classified use)
OUT = "tables_rev3" + {"epmc": "_epmc", "use": "_use"}.get(SUBSET, "") + ("_rule_" + RULE if STAGE in ("main", "strat") and SUBSET == "use" else ""); CA = os.environ.get("AAN_CACHE", "cache")
os.makedirs(OUT, exist_ok=True); os.makedirs(CA, exist_ok=True)
FAMS = ["LSTM", "GPT", "XGBoost", "ResNet", "U-Net", "AlphaFold", "VGG", "ViT"]
# first year in which a mention counts as adoption (public release of the named model or its code)
REL = np.array([2012, 2020, 2014, 2016, 2015, 2018, 2014, 2020])
# sensitivity: AlphaFold2 (2021) and ChatGPT (2022)
REL_ALT = np.array([2012, 2022, 2014, 2016, 2015, 2021, 2014, 2020])
VINT = np.array([1997, 2022, 2014, 2015, 2015, 2021, 2014, 2020])
S = {}
import resource
def p(*a): print(*a, "| maxrss MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024, flush=True)
def save(t, name): t.to_csv(f"{OUT}/{name}.csv", index=isinstance(t.index, pd.MultiIndex) or t.index.name is not None)
def tid(m, extra=None):
    t = m.tidy()[["Estimate", "Std. Error", "Pr(>|t|)"]].copy(); t.columns = ["estimate", "se", "p"]
    t["n"] = m._N
    if extra: t = t.assign(**extra)
    return t.reset_index().rename(columns={"Coefficient": "term", "index": "term"})
def contrast(m, a, b):
    names = list(m._coefnames); V = m._vcov; i, j = names.index(a), names.index(b)
    d = m.coef()[a] - m.coef()[b]; se = float(np.sqrt(V[i, i] + V[j, j] - 2 * V[i, j]))
    from scipy.stats import norm
    return d, se, 2 * norm.sf(abs(d / se))

# ---------------------------------------------------------------- inputs
Z = np.load(f"{IN}/aan_core.npz")
ap, ar, ao = Z["au_pub"], Z["au_res"], Z["au_org"]
py = Z["pub_year"].astype(np.int32); PF = Z["pub_fam"].astype(np.int64)
pfor, nauth, tc = Z["pub_for"], Z["pub_nauth"], Z["pub_cites"]
orgs = pd.read_csv(f"{IN}/orgs.csv.gz"); opub = orgs.pubs_2015_2019.values
R = np.load(f"{IN}/aan_refs.npz"); cs, cd = R["cite_src"], R["cite_dst"]
Fz = np.load(f"{IN}/aan_funders.npz"); fund_pub = Fz["fund_pub"]
V = np.load(f"{IN}/aan_validation.npz")
nR = int(ar.max()) + 1; nP = len(py)
def fmask(pub, fam, restrict=None):
    x = np.zeros(nP, np.int64); np.bitwise_or.at(x, pub, np.left_shift(1, fam.astype(np.int64)))
    return x if restrict is None else x & restrict
PF_ABS = fmask(V["abs_pub"], V["abs_fam"])
PF_FT = fmask(V["ft_pub"], V["ft_fam"])
PF_METH = fmask(V["meth_pub"], V["meth_fam"]) & PF_FT
PF_ABS &= PF; PF_FT &= PF; PF_METH &= PF
rows = []
for g in range(8):
    b = lambda x: int(((x >> g) & 1).sum())
    rows.append([FAMS[g], b(PF), b(PF_ABS), b(PF_FT), b(PF_METH)])
save(pd.DataFrame(rows, columns=["family", "full_text_any", "title_abstract", "epmc_oa_full_text", "epmc_methods"]), "v_mentions_by_definition")

# ---------------------------------------------------------------- one institution-to-quartile map for every analysis
# Each institution is placed by its 2015-2019 publication output; the weight of an institution is the number of corpus researchers
# whose entry-year institution it is (most frequent institution among their entry-year articles). Institutions with identical
# output form one group and are never split: a group's quartile is set by the weighted cumulative share at its midpoint.
# Institutions with no entry-year researchers take the quartile of the nearest lower output group. Papers take the highest quartile
# among their authors' institutions.
def _quartile_map():
    ay0 = py[ap]; e0 = np.full(nR, 9999, np.int32); np.minimum.at(e0, ar, ay0); ent0 = (ay0 == e0[ar]) & (ao >= 0)
    ro = (pd.DataFrame({"r": ar[ent0], "o": ao[ent0]}).groupby(["r", "o"]).size().reset_index(name="n")
          .sort_values(["r", "n"], ascending=[True, False]).drop_duplicates("r"))
    me = np.full(nR, -1, np.int32); me[ro.r.values] = ro.o.values
    w = np.bincount(me[me >= 0], minlength=len(orgs)).astype(float); ok = ~np.isnan(opub)
    vals = np.unique(opub[ok & (w > 0)]); gw = pd.Series(w[ok & (w > 0)]).groupby(opub[ok & (w > 0)]).sum().reindex(vals).values
    mid = (np.cumsum(gw) - gw / 2) / gw.sum(); gq = np.minimum((mid * 4).astype(int), 3)
    q = np.full(len(orgs), -1, np.int8); i = np.searchsorted(vals, opub[ok], "right") - 1
    q[ok] = np.where(i >= 0, gq[np.maximum(i, 0)], 0)
    # diagnostic: institutions split across quartiles by the earlier rank-based rule (researcher-level ranks with ties broken by order)
    pp = opub[np.maximum(me, 0)]; okr = (me >= 0) & ~np.isnan(pp)
    old = pd.qcut(pd.Series(pp[okr]).rank(method="first"), 4, labels=False).values
    split = pd.DataFrame({"o": me[okr], "q": old}).groupby("o").q.nunique()
    return q, me, int((split > 1).sum()), int(me[okr][np.isin(me[okr], split.index[split > 1])].size)
ORGQ, MORG_E_FULL, n_split_inst, n_split_res = _quartile_map()
S["institutions_split_by_old_rule"] = n_split_inst; S["researchers_in_split_institutions"] = n_split_res
# Europe PMC coverage universe: corpus articles returned by Europe PMC's open-access full-text search for at least one family.
# Every corpus article names a family in its Dimensions full text, so an article with an open-access full text in Europe PMC
# is returned by at least one family query; articles outside this universe have no observed Europe PMC text and are dropped,
# together with their authorships and citation links (no unobserved article is coded as a non-mention).
COVERED = PF_FT > 0
S["n_articles"] = int(nP); S["n_articles_epmc_covered"] = int(COVERED.sum())
# Use universe: corpus articles whose open-access JATS full text was harvested sentence by sentence (06_harvest_sentences.py)
# and classified by 07_use_classifier.py; PF_USE marks a family where at least one sentence reports the study's own use of it.
if SUBSET == "use":
    U = np.load(os.environ.get("AAN_USE", f"{IN}/aan_use.npz"))
    COVERED = np.zeros(nP, bool); COVERED[U["covered"]] = True
    PF_USE = fmask(U["use_pub"], U["use_fam"]) & PF
    PF_STRICT = fmask(U["strict_pub"], U["strict_fam"]) & PF
    PF_SENT = PF_FT.copy()
    S["n_articles_use_covered"] = int(COVERED.sum())
if SUBSET in ("epmc", "use"):
    keep = COVERED[ap]; ap, ar, ao = ap[keep], ar[keep], ao[keep]
    keepc = COVERED[cs] & COVERED[cd]; cs, cd = cs[keepc], cd[keepc]
    PF = PF & np.where(COVERED, -1, 0)
    if SUBSET == "use" and STAGE in ("main", "strat") and RULE == "use": PF = PF_USE
ay = py[ap]
key = ar.astype(np.int64) * 64 + (ay - 2000)
ukey, inv = np.unique(key, return_inverse=True)
ry_res = (ukey // 64).astype(np.int32); ry_year = (ukey % 64 + 2000).astype(np.int32)
ry_npap = np.bincount(inv, minlength=len(ukey))
entry = np.full(nR, 9999, np.int32); np.minimum.at(entry, ry_res, ry_year)
gstart = np.r_[0, np.flatnonzero(np.diff(ry_res)) + 1]
cum = np.cumsum(ry_npap); base = np.repeat(cum[gstart] - ry_npap[gstart], np.diff(np.r_[gstart, len(ukey)]))
ry_cumprev = cum - base - ry_npap                      # papers before year t
def ry_lookup(r, t, arr, default=0):
    k = r.astype(np.int64) * 64 + (t - 2000); i = np.searchsorted(ukey, k); i = np.minimum(i, len(ukey) - 1)
    return np.where(ukey[i] == k, arr[i], default)

def adoption(pfx, rel):
    mk = np.zeros(len(ukey), np.int64); np.bitwise_or.at(mk, inv, pfx[ap])
    A = np.full((nR, 8), 9999, np.int32)
    for g in range(8):
        m = ((mk >> g) & 1).astype(bool) & (ry_year >= rel[g]); np.minimum.at(A[:, g], ry_res[m], ry_year[m])
    return A
adopt = adoption(PF, REL)
p("adopt")

divcnt = np.zeros((nR, 23), np.int32); bits = pfor[ap]; ent = ay == entry[ar]
divent = np.zeros((nR, 23), np.int32)
for b in range(23):
    w = ((bits >> b) & 1).astype(bool)
    divcnt[:, b] = np.bincount(ar[w], minlength=nR); divent[:, b] = np.bincount(ar[w & ent], minlength=nR)
field = divcnt.argmax(1) + 30; field[divcnt.max(1) == 0] = 0
field_e = divent.argmax(1) + 30; field_e[divent.max(1) == 0] = 0; del divcnt, divent, bits
def modal_org(mask):
    mo = mask & (ao >= 0)
    ro = (pd.DataFrame({"r": ar[mo], "o": ao[mo]}).groupby(["r", "o"]).size().reset_index(name="n")
          .sort_values(["r", "n"], ascending=[True, False]).drop_duplicates("r"))
    out = np.full(nR, -1, np.int32); out[ro.r.values] = ro.o.values; return out
morg = modal_org(np.ones(len(ap), bool)); morg_e = modal_org(ent)
p("orgs")
funded = np.zeros(nP, bool); funded[fund_pub] = True
first_f = np.full(nR, 9999, np.int32); np.minimum.at(first_f, ar, np.where(funded[ap], ay, 9999))

# ---------------------------------------------------------------- dated coauthorship ties
o = np.argsort(ap, kind="stable"); sp, sr = ap[o], ar[o]
starts = np.r_[0, np.flatnonzero(np.diff(sp)) + 1]; sizes = np.diff(np.r_[starts, len(sp)])
I, J, Y = [], [], []
for k in range(2, 26):
    sel = starts[sizes == k]
    if len(sel) == 0: continue
    M = sr[sel[:, None] + np.arange(k)]; yr = py[sp[sel]]
    c = np.array(list(combinations(range(k), 2)))
    a, b = M[:, c[:, 0]].ravel(), M[:, c[:, 1]].ravel(); yy = np.repeat(yr, len(c)); kp = a != b
    I += [a[kp], b[kp]]; J += [b[kp], a[kp]]; Y += [yy[kp], yy[kp]]
ek = np.concatenate(I).astype(np.int64) * nR + np.concatenate(J); Y = np.concatenate(Y).astype(np.int32); del I, J
oo = np.lexsort((Y, ek)); ek, Y = ek[oo], Y[oo]; first = np.r_[True, ek[1:] != ek[:-1]]
EK = ek[first]; E_i = (EK // nR).astype(np.int32); E_j = (EK % nR).astype(np.int32); E_y = Y[first]
INS_k, INS_y = ek, Y            # every joint paper of every dyad (for tie intensity)
del oo, first; gc.collect()
ptr = np.searchsorted(sp, np.arange(nP + 1)); deg = np.diff(ptr)
p("ties", len(EK))

def counter_ig(ev_ig, ev_s):
    comp = np.sort(ev_ig.astype(np.int64) * 64 + (np.clip(ev_s, 2000, 2063) - 2000))
    def f(qi, qg, qt):
        k = (qi.astype(np.int64) * 8 + qg) * 64
        return (np.searchsorted(comp, k + (qt - 2000), "right") - np.searchsorted(comp, k, "left")).astype(np.int32)
    return f
def tie_counter(A, rel, kind):
    ks, ss = [], []
    for g in range(8):
        aj = A[E_j, g]; sel = aj < 9999
        if kind == "Epre": sel = sel & (E_y < rel[g])
        if kind in ("E", "Epre"): s = np.maximum(E_y[sel], aj[sel]) + 1
        elif kind == "Ale": s = np.maximum(E_y[sel] + 1, aj[sel])
        elif kind == "Ale2": s = np.maximum(E_y[sel] + 1, aj[sel] - 2)
        elif kind == "ever": s = E_y[sel] + 1
        ks.append(E_i[sel].astype(np.int64) * 8 + g); ss.append(s)
    return counter_ig(np.concatenate(ks), np.concatenate(ss))
def inst_share(A, orgv, oi, og, ot):
    osize = np.bincount(orgv[orgv >= 0], minlength=len(orgs)); OI = np.zeros(len(oi), np.float32); qo = orgv[oi]
    for g in range(8):
        a = A[:, g]; sel = (a < 9999) & (orgv >= 0)
        f = counter_ig(orgv[sel].astype(np.int64) * 8 + g, a[sel] + 1)
        rr = (og == g) & (qo >= 0)
        OI[rr] = f(qo[rr], np.full(rr.sum(), g), ot[rr])
    den = np.maximum(osize[np.maximum(qo, 0)] - 1, 1)
    return np.where(qo >= 0, OI / den, 0).astype(np.float32)

def cit_pairs(pfx, rel, g):
    """(ego, family, first year exposed, cited paper) for every author of a paper citing an earlier g-paper"""
    mm = ((pfx[cd] >> g) & 1).astype(bool) & (py[cd] >= rel[g]) & (py[cd] <= py[cs])
    s, c = cs[mm], cd[mm]; n = deg[s]
    off = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    return sr[np.repeat(ptr[s], n) + off], np.repeat(py[s], n) + 1, np.repeat(c, n)

def collab_flag(ego, s, cited, budget=20_000_000):
    """cited paper has the ego or a coauthor of the ego (tie formed before year s) among its authors"""
    out = np.zeros(len(ego), bool); csum = np.cumsum(deg[cited].astype(np.int64)); a0 = 0
    while a0 < len(ego):
        a1 = int(np.searchsorted(csum, (csum[a0 - 1] if a0 else 0) + budget, "right")); a1 = max(a1, a0 + 1)
        e, ss, c = ego[a0:a1], s[a0:a1], cited[a0:a1]
        n = deg[c]; rep = np.repeat(np.arange(len(e)), n)
        off = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        j = sr[np.repeat(ptr[c], n) + off]; ei = e[rep]
        kk = ei.astype(np.int64) * nR + j; ix = np.minimum(np.searchsorted(EK, kk), len(EK) - 1)
        hit = ((EK[ix] == kk) & (E_y[ix] < ss[rep])) | (j == ei)
        out[a0:a1] = np.bincount(rep[hit], minlength=len(e)) > 0
        del n, rep, off, j, ei, kk, ix, hit; a0 = a1
    return out


def weighted_counter(ev_ig, ev_s, w):
    o_ = np.argsort(ev_ig.astype(np.int64) * 64 + (np.clip(ev_s, 2000, 2063) - 2000), kind="stable")
    comp = (ev_ig.astype(np.int64) * 64 + (np.clip(ev_s, 2000, 2063) - 2000))[o_]; cw = np.r_[0, np.cumsum(w[o_].astype(np.float64))]
    def f(qi, qg, qt):
        k = (qi.astype(np.int64) * 8 + qg) * 64
        return cw[np.searchsorted(comp, k + (qt - 2000), "right")] - cw[np.searchsorted(comp, k, "left")]
    return f

def tier_of(orgv):
    """quartile of each institution in the fixed map (-1 if no institution or no output)"""
    return np.where(orgv >= 0, ORGQ[np.maximum(orgv, 0)], -1).astype(np.int8)

def build(pfx, rel, full=True):
    A = adoption(pfx, rel)
    m = ry_year > entry[ry_res]
    oi = np.repeat(ry_res[m], 8); ot = np.repeat(ry_year[m], 8); og = np.tile(np.arange(8), m.sum())
    onp = np.repeat(ry_npap[m], 8); ocp = np.repeat(ry_cumprev[m], 8)
    a_ig = A[oi, og]; keep = (ot >= rel[og]) & (a_ig >= ot)
    oi, ot, og, onp, ocp, a_ig = oi[keep], ot[keep], og[keep], onp[keep], ocp[keep], a_ig[keep]
    df = pd.DataFrame({"rid": oi, "t": ot, "g": og, "y": (a_ig == ot).astype(np.int8)})
    fE = tie_counter(A, rel, "E"); df["E"] = fE(oi, og, ot)
    Ale = tie_counter(A, rel, "Ale")(oi, og, ot)
    df["fut"] = tie_counter(A, rel, "ever")(oi, og, ot) - Ale
    df["futw"] = tie_counter(A, rel, "Ale2")(oi, og, ot) - Ale           # alters adopting in t+1 or t+2
    df["l_D"] = np.log1p(counter_ig(E_i.astype(np.int64) * 8, E_y + 1)(oi, np.zeros_like(og), ot)).astype(np.float32)
    Eall = np.stack([fE(oi, np.full_like(og, h), ot) for h in range(8)], 1)
    df["l_Eoth"] = np.log1p(Eall.sum(1) - df.E.values).astype(np.float32)
    if full:
        for h in range(8): df[f"x{h}"] = np.log1p(Eall[:, h]).astype(np.float32)
    del Eall, Ale; gc.collect(); p("build: ties counted")
    # citation exposure counts distinct earlier g-articles cited by the researcher, each from the year after its first citation;
    # the earlier measure (every author-level citation incidence) is kept as Ci for a sensitivity analysis
    K, Sx, Ki, Si, Ko, So = [], [], [], [], [], []
    for g in range(8):
        ego, s, cited = cit_pairs(pfx, rel, g)
        kk = ego.astype(np.int64) * 8 + g
        if full: Ki.append(kk); Si.append(s)
        key = kk * nP + cited; o_ = np.lexsort((s, key)); key, s, ego, cited, kk = key[o_], s[o_], ego[o_], cited[o_], kk[o_]
        fst = np.r_[True, key[1:] != key[:-1]]
        K.append(kk[fst]); Sx.append(s[fst])
        if full:
            cf = collab_flag(ego[fst], s[fst], cited[fst]); Ko.append(kk[fst][~cf]); So.append(s[fst][~cf])
        del ego, s, cited, key, o_, kk, fst; gc.collect()
    df["Cn"] = counter_ig(np.concatenate(K), np.concatenate(Sx))(oi, og, ot); del K, Sx
    if full:
        df["Ci"] = counter_ig(np.concatenate(Ki), np.concatenate(Si))(oi, og, ot); del Ki, Si
        df["Co"] = counter_ig(np.concatenate(Ko), np.concatenate(So))(oi, og, ot); del Ko, So
    gc.collect()
    df["exper"] = (df.t - entry[oi]).astype(np.int16)
    # primary specification: activity before the year; field and institution from the entry year
    df["l_npap_lag"] = np.log1p(ry_lookup(oi, ot - 1, ry_npap)).astype(np.float32)
    df["l_cumprev"] = np.log1p(ocp).astype(np.float32)
    df["fe_e"] = pd.factorize(df.g.astype(np.int64) * 100000 + df.t.astype(np.int64) * 100 + field_e[oi])[0].astype(np.int32)
    df["inst_share_e"] = inst_share(A, morg_e, oi, og, ot)
    df["org_e"] = morg_e[oi]
    srcs = [("E", "E"), ("F", "fut"), ("W", "futw"), ("C", "Cn")] + ([("O", "Co"), ("I", "Ci")] if full else [])
    for v, src in srcs:
        for b in [1, 2, 3]: df[f"{v}{b}"] = (np.minimum(df[src], 3) == b).astype(np.int8)
    if full:   # original specification, kept as a sensitivity analysis
        df["l_npap"] = np.log(onp).astype(np.float32)
        df["fe"] = pd.factorize(df.g.astype(np.int64) * 100000 + df.t.astype(np.int64) * 100 + field[oi])[0].astype(np.int32)
        df["inst_share"] = inst_share(A, morg, oi, og, ot)
        df["org"] = morg[oi]
        df["pf"] = (first_f[oi] < ot).astype(np.int8)
        df["tier"] = tier_of(morg_e)[oi]
    return df, A

CTRL = "l_D + l_Eoth + l_npap_lag + l_cumprev + exper + inst_share_e"
CTRL0 = "l_D + l_Eoth + l_npap + exper + inst_share"
COL3 = "E1+E2+E3+F1+F2+F3+C1+C2+C3"
CL = {"CRV1": "rid"}
def cons(m, label, out):
    for b in [1, 2, 3]:
        if f"E{b}" in m._coefnames and f"C{b}" in m._coefnames:
            d, se, pv = contrast(m, f"E{b}", f"C{b}"); out.append([label, f"E{b}-C{b}", d, se, pv, m._N])

if STAGE == "main":
    df, A = build(PF, REL, full=True); assert (A == adopt).all()
    p("panel", len(df), int(df.y.sum()))
    # ---------------- sample flow
    no_eligible = int(((adopt == 9999).all(1)).sum())
    ent_ad = (adopt == entry[:, None]) & (adopt < 9999); post_ad = (adopt > entry[:, None]) & (adopt < 9999)
    active_after = np.unique(ry_res[ry_year > entry[ry_res]])
    flow = [["Researchers with at least one article in the corpus", nR],
            ["Researchers whose mentions all predate the observation-threshold year of the family named", no_eligible],
            ["Researchers with at least one eligible first mention", nR - no_eligible],
            ["Researchers active in at least one year after entry (contribute risk-set observations)", int(active_after.size)],
            ["Researchers in the risk set", int(df.rid.nunique())],
            ["Researcher-family first mentions, all", int((adopt < 9999).sum())],
            ["  in the entry year (not risk-set events)", int(ent_ad.sum())],
            ["  after the entry year (risk-set events)", int(post_ad.sum())],
            ["Risk-set observations (researcher-family-years)", len(df)],
            ["First mentions in the risk set", int(df.y.sum())]]
    for g in range(8):
        flow.append([f"  {FAMS[g]}: observations / first mentions", f"{int((df.g == g).sum())} / {int(df.y[df.g == g].sum())}"])
    save(pd.DataFrame(flow, columns=["step", "count"]), "s_sample_flow")
    S.update(n_obs=int(len(df)), n_adoptions=int(df.y.sum()), n_researchers_risk=int(df.rid.nunique()),
             base_rate_unexposed=float(df.loc[(df.E == 0) & (df.Cn == 0), "y"].mean()),
             share_coauthor_exposed=float((df.E > 0).mean()), share_citation_exposed=float((df.Cn > 0).mean()),
             share_C_from_noncollab=float((df.Co > 0).sum() / max((df.Cn > 0).sum(), 1)), share_obs_prior_funding=float(df.pf.mean()),
             share_zero_prior_coauthors=float((df.l_D == 0).mean()), corr_E_C=float(np.corrcoef(df.E > 0, df.Cn > 0)[0, 1]))
    p("flow")
    # ---------------- Table 1
    df["nobs_r"] = df.groupby("rid").rid.transform("size").astype(np.int32)
    specs = {"(1) coauthor": (f"y ~ E1+E2+E3 + {CTRL} | fe_e", df),
             "(2) + later adopters": (f"y ~ E1+E2+E3+F1+F2+F3 + {CTRL} | fe_e", df),
             "(3) + citations": (f"y ~ {COL3} + {CTRL} | fe_e", df),
             "(3m) same sample as (4), no researcher FE": (f"y ~ {COL3} + {CTRL.replace(' + exper', '')} | fe_e", df[df.nobs_r > 1]),
             "(4) + researcher FE": (f"y ~ {COL3} + {CTRL.replace(' + exper', '')} | fe_e + rid", df)}
    out, con = [], []
    for name, (fml, d_) in specs.items():
        mod = pf_.feols(fml, data=d_, vcov=CL); out.append(tid(mod, {"model": name, "r2": mod._r2})); cons(mod, name, con)
        del mod; gc.collect()
    save(pd.concat(out), "t1_contagion"); save(pd.DataFrame(con, columns=["model", "contrast", "estimate", "se", "p", "n"]), "t1_contrasts")
    p("T1")
    # ---------------- robustness of column 3
    rob, rcon = [], []
    df["org_c"] = np.where(df.org_e >= 0, df.org_e, -1 - df.rid)
    def R_(label, fml, vcov=CL, data=None):
        m = pf_.feols(fml, data=df if data is None else data, vcov=vcov); rob.append(tid(m, {"spec": label})); cons(m, label, rcon); del m; gc.collect()
    R_("cluster: institution", f"y ~ {COL3} + {CTRL} | fe_e", {"CRV1": "org_c"})
    R_("cluster: researcher + institution", f"y ~ {COL3} + {CTRL} | fe_e", {"CRV1": "rid+org_c"})
    R_("placebo window t+1..t+2, focal years to 2023", f"y ~ E1+E2+E3+W1+W2+W3+C1+C2+C3 + {CTRL} | fe_e", CL, df[df.t <= 2023])
    R_("main placebo, focal years to 2023", f"y ~ {COL3} + {CTRL} | fe_e", CL, df[df.t <= 2023])
    R_("original specification (current-year activity, all-years field and institution)", f"y ~ {COL3} + {CTRL0} | fe", CL)
    R_("without LSTM", f"y ~ {COL3} + {CTRL} | fe_e", CL, df[df.g != 0])
    R_("citations split: non-collaborator sources", f"y ~ E1+E2+E3+F1+F2+F3+O1+O2+O3 + {CTRL} | fe_e")
    keepC = df[["C1", "C2", "C3"]].copy()
    for b in [1, 2, 3]: df[f"C{b}"] = df[f"I{b}"]
    R_("citation incidences (every citing paper and author counted)", f"y ~ {COL3} + {CTRL} | fe_e")
    for b in [1, 2, 3]: df[f"C{b}"] = keepC[f"C{b}"].values
    del keepC
    S["share_obs_incidence_bin_differs"] = float((np.minimum(df.Ci, 3) != np.minimum(df.Cn, 3)).mean())
    df["Eany"] = (df.E > 0).astype(np.int8); df["Cany"] = (df.Cn > 0).astype(np.int8)
    df["onlyE"] = (df.Eany & (1 - df.Cany)).astype(np.int8); df["onlyC"] = ((1 - df.Eany) & df.Cany).astype(np.int8)
    df["both"] = (df.Eany & df.Cany).astype(np.int8)
    R_("configurations", f"y ~ onlyE + onlyC + both + F1+F2+F3 + {CTRL} | fe_e")
    R_("interaction", f"y ~ Eany + Cany + Eany:Cany + F1+F2+F3 + {CTRL} | fe_e")
    try:
        m = pf_.feglm(f"y ~ {COL3} + {CTRL} | fe_e", data=df, family="logit", vcov=CL)
        rob.append(tid(m, {"spec": "logit hazard"})); cons(m, "logit hazard", rcon); del m
    except Exception as e:
        p("logit failed", repr(e)[:200]); S["logit_error"] = repr(e)[:200]
    gc.collect()
    save(pd.concat(rob), "t_robustness"); save(pd.DataFrame(rcon, columns=["spec", "contrast", "estimate", "se", "p", "n"]), "t_robustness_contrasts")
    df.groupby(["Eany", "Cany"]).agg(n=("y", "size"), rate=("y", "mean")).reset_index().to_csv(f"{OUT}/t_configurations_raw.csv", index=False)
    p("robustness")
    # ---------------- pre-release ties with tie age and prior collaboration intensity
    ins_ix = np.searchsorted(EK, INS_k); ins_first = E_y[ins_ix]; ins_i = (INS_k // nR).astype(np.int32); ins_j = (INS_k % nR).astype(np.int32)
    pre = []
    for g in [1, 5, 7]:
        sel = (adopt[E_j, g] < 9999) & (E_y < REL[g]); aj = adopt[E_j[sel], g]
        age_f = weighted_counter(E_i[sel].astype(np.int64) * 8 + g, np.maximum(E_y[sel], aj) + 1, E_y[sel].astype(np.float64))
        si = (adopt[ins_j, g] < 9999) & (ins_first < REL[g]); aji = adopt[ins_j[si], g]
        # joint papers with an exposing pre-release coauthor, counted only for papers published before the focal year
        jp_f = weighted_counter(ins_i[si].astype(np.int64) * 8 + g, np.maximum(INS_y[si], aji) + 1, np.ones(si.sum()))
        sub = df.loc[df.g == g, ["y", "rid", "t", "fe_e", "E", "l_D", "l_Eoth", "l_npap_lag", "l_cumprev", "exper", "inst_share_e"]].copy()
        qi_, qt_ = sub.rid.values, sub.t.values; qg_ = np.full(len(sub), g)
        Epre = tie_counter(adopt, REL, "Epre")(qi_, qg_, qt_)
        sub["Pre1"] = (Epre > 0).astype(np.int8); sub["Post_only"] = ((sub.E > 0) & (Epre == 0)).astype(np.int8)
        sub["l_Dpre"] = np.log1p(counter_ig(E_i.astype(np.int64) * 8, E_y + 1)(qi_, np.zeros(len(sub), int), np.minimum(qt_, REL[g])))
        sumEy = age_f(qi_, qg_, qt_)
        sub["tie_age_pre"] = np.where(Epre > 0, qt_ - sumEy / np.maximum(Epre, 1), 0.0)
        sub["l_joint_pre"] = np.log1p(jp_f(qi_, qg_, qt_))
        # tie age and log joint papers centred at their means among pre-release-exposed observations, so that the pre-release
        # coefficient refers to an exposed observation with average tie age and average prior collaboration
        ex_ = sub.Pre1 == 1; ma, mj = float(sub.tie_age_pre[ex_].mean()), float(sub.l_joint_pre[ex_].mean())
        sub["c_age"] = ((sub.tie_age_pre - ma) * sub.Pre1).astype(np.float32); sub["c_joint"] = ((sub.l_joint_pre - mj) * sub.Pre1).astype(np.float32)
        for lab, fml in [("base", f"y ~ Pre1 + Post_only + {CTRL} | fe_e"),
                         ("+ log pre-release ties", f"y ~ Pre1 + Post_only + l_Dpre + {CTRL} | fe_e"),
                         ("+ tie age and prior joint papers (centred)", f"y ~ Pre1 + Post_only + l_Dpre + c_age + c_joint + {CTRL} | fe_e")]:
            m = pf_.feols(fml, data=sub, vcov=CL)
            t_ = tid(m, {"family": FAMS[g], "spec": lab, "n_pre_exposed": int(sub.Pre1.sum()), "mean_tie_age": ma, "mean_log_joint": mj,
                         "mean_joint": float(np.expm1(sub.l_joint_pre[ex_]).mean())})
            d_, se_, pv_ = contrast(m, "Pre1", "Post_only")
            pre.append(pd.concat([t_, pd.DataFrame([{"term": "Pre1-Post_only", "estimate": d_, "se": se_, "p": pv_, "n": m._N, "family": FAMS[g], "spec": lab}])])); del m
        del sub; gc.collect()
    save(pd.concat(pre), "t_prerelease_by_family"); del ins_ix, ins_first, ins_i, ins_j; gc.collect()
    p("prerelease")
    # ---------------- cross-family and channels (Holm-adjusted contrasts)
    xs = " + ".join(f"x{h}" for h in range(8)); Mx = np.zeros((8, 8)); Sx_ = np.zeros((8, 8)); ch = []; sup = []
    for g in range(8):
        dg = df[df.g == g]
        t = pf_.feols(f"y ~ {xs} + l_D + l_npap_lag + l_cumprev + exper + inst_share_e | fe_e", data=dg, vcov=CL).tidy()
        Mx[g] = t.loc[[f"x{h}" for h in range(8)], "Estimate"]; Sx_[g] = t.loc[[f"x{h}" for h in range(8)], "Std. Error"]
        m = pf_.feols(f"y ~ E1+E2+E3+C1+C2+C3 + {CTRL} | fe_e", data=dg, vcov=CL)
        tt = tid(m, {"family": FAMS[g]}); tt = tt[tt.term.isin(["E1", "E2", "E3", "C1", "C2", "C3"])]
        for b in [1, 2, 3]:
            d, se, pv = contrast(m, f"E{b}", f"C{b}")
            tt = pd.concat([tt, pd.DataFrame([{"term": f"E{b}-C{b}", "estimate": d, "se": se, "p": pv, "n": m._N, "family": FAMS[g]}])])
        ch.append(tt)
        for v, src in [("E", "E"), ("C", "Cn")]:
            bins = np.minimum(dg[src].values, 3)
            for b in [0, 1, 2, 3]:
                sb = bins == b; sup.append([FAMS[g], v, b, int(sb.sum()), int(dg.y.values[sb].sum()), int(dg.fe_e.values[sb].size and pd.unique(dg.fe_e.values[sb]).size)])
        del m, dg; gc.collect()
    pd.DataFrame(Mx, index=FAMS, columns=FAMS).to_csv(f"{OUT}/t_cross_family.csv")
    pd.DataFrame(Sx_, index=FAMS, columns=FAMS).to_csv(f"{OUT}/t_cross_family_se.csv")
    ch = pd.concat(ch, ignore_index=True); ch["p_holm"] = np.nan
    from statsmodels.stats.multitest import multipletests
    for b in [1, 2, 3]:
        r = ch.term == f"E{b}-C{b}"; ch.loc[r, "p_holm"] = multipletests(ch.loc[r, "p"].values, method="holm")[1]
    save(ch, "t2_channels_by_family")
    save(pd.DataFrame(sup, columns=["family", "exposure", "bin", "n_obs", "n_events", "n_fe_cells"]), "t2_channel_support")
    p("channels")
    keepc = ["y", "rid", "t", "g", "fe_e", "tier", "E", "Cn", "pf", "org_e"] + CTRL.split(" + ") + [f"{v}{b}" for v in "EC" for b in [1, 2, 3]]
    df[keepc].to_pickle(f"{CA}/panel_rev3.pkl")
    json.dump(S, open(f"{OUT}/summary_main.json", "w"), indent=1)
    p("DONE main")

if STAGE == "strat":
    df = pd.read_pickle(f"{CA}/panel_rev3.pkl")
    def periphery(d, lab):
        d = d.copy(); d["low"] = (d.tier == 0).astype(np.int8)
        for v in "EC":
            for b in [1, 2, 3]: d[f"{v}{b}xlow"] = (d[f"{v}{b}"] * d.low).astype(np.int8)
        m = pf_.feols(f"y ~ E1+E2+E3+C1+C2+C3+E1xlow+E2xlow+E3xlow+C1xlow+C2xlow+C3xlow+low + {CTRL} | fe_e", data=d, vcov=CL)
        t = tid(m, {"sample": lab})
        for b in [1, 2, 3]:
            dd, se, pv = contrast(m, f"C{b}xlow", f"E{b}xlow")
            t = pd.concat([t, pd.DataFrame([{"term": f"C{b}xlow-E{b}xlow", "estimate": dd, "se": se, "p": pv, "n": m._N, "sample": lab}])])
        del m, d; gc.collect(); return t
    dq = df[df.tier >= 0]
    save(pd.concat([periphery(dq[dq.t >= 2020], "2020-2025"), periphery(dq, "all years")]), "t3a_periphery_channels")
    dq.groupby("tier").agg(adoption_rate=("y", "mean"), coauthor_exposed=("E", lambda x: (x > 0).mean()),
                           citation_exposed=("Cn", lambda x: (x > 0).mean()), n=("y", "size")).to_csv(f"{OUT}/t_tier_exposure.csv")
    dq[dq.t >= 2020].groupby("tier").agg(adoption_rate=("y", "mean"), coauthor_exposed=("E", lambda x: (x > 0).mean()),
                           citation_exposed=("Cn", lambda x: (x > 0).mean()), n=("y", "size")).to_csv(f"{OUT}/t_tier_exposure_2020.csv")
    del dq; gc.collect()
    for b in [1, 2, 3]: df[f"E{b}xpf"] = (df[f"E{b}"] * df.pf).astype(np.int8)
    m = pf_.feols(f"y ~ E1+E2+E3+E1xpf+E2xpf+E3xpf+pf+C1+C2+C3 + {CTRL} | fe_e", data=df, vcov=CL)
    save(tid(m), "t3b_funding_substitution"); del m, df; gc.collect()
    # model choice: entry-year institution, quartiles of 2015-2019 output
    r_, g_ = np.nonzero(adopt < 9999); yr = adopt[r_, g_]
    ev = pd.DataFrame({"r": r_, "g": g_, "year": yr, "vint": VINT[g_], "field": field_e[r_], "org": morg_e[r_], "post": yr > entry[r_]})
    ev = ev[(ev.org >= 0) & (ev.year >= 2018)]
    pe = opub[ev.org.values]; ev = ev[~np.isnan(pe)].copy()
    ev["tier"] = tier_of(ev.org.values.astype(np.int32))
    ev["l_fund"] = np.log1p(orgs.funding_2015_2019.values[ev.org.values] / np.maximum(opub[ev.org.values], 1))
    ev["exper"] = ev.year - entry[ev.r.values]
    ev["fy"] = pd.factorize(ev.field.astype(str) + "_" + ev.year.astype(str))[0]
    for qq in [1, 2, 3]: ev[f"Q{qq+1}"] = (ev.tier == qq).astype(int)
    ev["frontier"] = (ev.vint >= 2020).astype(int)
    mc = []
    for samp, sel in [("all first mentions 2020-2025", ev.year >= 2020), ("post-entry first mentions 2020-2025", ev.post & (ev.year >= 2020)),
                      ("all first mentions 2018-2025", ev.year >= 2018), ("post-entry first mentions 2018-2025", ev.post)]:
        e = ev[sel]
        for name in FAMS + ["frontier"]:
            if True:
                e = e.assign(yy=e.frontier if name == "frontier" else (e.g == FAMS.index(name)).astype(int))
                for spec, fml in [("tier only", "yy ~ Q2+Q3+Q4 | fy"), ("tier + funding", "yy ~ Q2+Q3+Q4+l_fund+exper | fy")]:
                    mc.append(tid(pf_.feols(fml, data=e, vcov={"CRV1": "r"}), {"outcome": name, "spec": spec, "sample": samp}))
        S[f"n_events[{samp}]"] = int(len(e))
        pd.crosstab(e.tier, e.g.map(dict(enumerate(FAMS))), normalize="index").to_csv(f"{OUT}/t_family_shares_by_tier[{samp}].csv")
    save(pd.concat(mc), "t3c_model_choice_by_tier"); del ev; gc.collect()
    # citations received by adoption articles (paper tier: highest-output author institution)
    pq = np.full(nP, -1, np.int8); np.maximum.at(pq, ap, tier_of(ao)); has = pq >= 0
    pfield = np.zeros(nP, int)
    for b in range(22, -1, -1): pfield[((pfor >> b) & 1).astype(bool)] = b + 30
    rows = []
    for g in range(8):
        isg = ((PF >> g) & 1).astype(bool) & (py >= REL[g])
        mm = isg[cd] & isg[cs] & (py[cs] > py[cd]); cnt = np.bincount(cd[mm], minlength=nP)
        cnt2 = np.bincount(cd[py[cs] > py[cd]], minlength=nP)
        sel = np.flatnonzero(isg & has & (py <= 2024))
        rows.append(pd.DataFrame({"pid": sel, "g": g, "cites_g": cnt[sel], "cites_corpus": cnt2[sel], "cites_all": tc[sel], "tier": pq[sel],
                                  "year": py[sel], "field": pfield[sel], "nauth": nauth[sel]}))
    P = pd.concat(rows, ignore_index=True)
    P["fyg"] = pd.factorize(P.g.astype(str) + "_" + P.year.astype(str) + "_" + P.field.astype(str))[0]
    P["l_nauth"] = np.log(np.maximum(P.nauth, 1))
    for k in [1, 2, 3]: P[f"T{k+1}"] = (P.tier == k).astype(int)
    # common sample: fixed-effect cells in which at least one article receives a same-model citation, so that the three Poisson
    # models are fitted on the same article-family rows; standard errors clustered by article (an article naming several families
    # contributes one row per family)
    keepcell = P.groupby("fyg").cites_g.transform("sum") > 0; Pc = P[keepcell].copy()
    S["citation_rows_input"] = int(len(P)); S["citation_articles_input"] = int(P.pid.nunique())
    S["citation_rows_common"] = int(len(Pc)); S["citation_articles_common"] = int(Pc.pid.nunique())
    sc = []
    for outc in ["cites_g", "cites_corpus", "cites_all"]:
        m = pf_.fepois(f"{outc} ~ T2+T3+T4+l_nauth | fyg", data=Pc, vcov={"CRV1": "pid"})
        sc.append(tid(m, {"outcome": outc, "n_articles": int(m._data.pid.nunique())}))   # distinct articles among the fitted rows
    Pp = Pc[Pc.cites_corpus > 0].copy(); Pp["share_g"] = Pp.cites_g / Pp.cites_corpus
    m = pf_.feols("share_g ~ T2+T3+T4+l_nauth | fyg", data=Pp, vcov={"CRV1": "pid"})
    sc.append(tid(m, {"outcome": "share same-model among corpus citations", "n_articles": int(m._data.pid.nunique())}))
    save(pd.concat(sc), "t3d_source_citations")
    P.groupby("tier")[["cites_g", "cites_corpus", "cites_all"]].mean().to_csv(f"{OUT}/t_source_means_by_tier.csv")
    S["n_source_papers"] = int(len(P)); del P, Pp; gc.collect()
    rq = tier_of(morg_e)
    ti, tj = rq[E_i], rq[E_j]; k = (ti >= 0) & (tj >= 0)
    Wc = np.zeros((4, 4)); np.add.at(Wc, (ti[k], tj[k]), 1)
    ci, cj = pq[cs], pq[cd]; k = (ci >= 0) & (cj >= 0)
    Wt = np.zeros((4, 4)); np.add.at(Wt, (ci[k], cj[k]), 1)
    def oe(W): return W / (W.sum(1, keepdims=True) * W.sum(0, keepdims=True) / W.sum())
    for nm, W in [("coauthor", Wc), ("citation", Wt)]:
        pd.DataFrame(W).to_csv(f"{OUT}/q_{nm}_tier_matrix.csv"); pd.DataFrame(oe(W)).to_csv(f"{OUT}/q_{nm}_tier_obs_exp.csv")
    pd.Series(np.bincount(rq[rq >= 0], minlength=4)).to_csv(f"{OUT}/q_researchers_per_tier.csv")
    pd.Series(np.bincount(pq[pq >= 0], minlength=4)).to_csv(f"{OUT}/q_papers_per_tier.csv")
    pd.Series(np.bincount(ORGQ[ORGQ >= 0], minlength=4)).to_csv(f"{OUT}/q_institutions_per_tier.csv")
    def assort(W):
        e = W / W.sum(); a = e.sum(1); b = e.sum(0)
        return float((np.trace(e) - (a * b).sum()) / (1 - (a * b).sum()))
    S["assort_coauthor_tier"] = assort(Wc); S["assort_citation_tier"] = assort(Wt)
    json.dump(S, open(f"{OUT}/summary_strat.json", "w"), indent=1)
    p("DONE strat")

if STAGE == "defs":
    if SUBSET == "use":
        DEFS = [("Dimensions full-text mention, harvested articles", PF, REL),
                ("Europe PMC open-access full text, any mention", PF_SENT & np.where(COVERED, -1, 0), REL),
                ("classified use of the model (rule-based)", PF_USE, REL),
                ("classified use, strict rule (own agent named)", PF_STRICT, REL)]
    elif SUBSET == "epmc":
        DEFS = [("Dimensions full-text mention, Europe PMC-covered articles", PF, REL),
                ("Europe PMC open-access full text, any mention", PF_FT, REL),
                ("Europe PMC open-access full text, Methods mention", PF_METH, REL)]
    else:
        DEFS = [("main (full-text mention)", PF, REL),
                ("release dates: AlphaFold2 2021, ChatGPT 2022", PF, REL_ALT),
                ("title or abstract mention", PF_ABS, REL)]
    alt = []; Aref = None
    for lab, pfx, rel in DEFS:
        d, A2 = build(pfx, rel, full=False)
        m = pf_.feols(f"y ~ {COL3} + {CTRL} | fe_e", data=d, vcov=CL)
        info = {"definition": lab, "n_obs_raw": int(len(d)), "n_researchers": int(d.rid.nunique()), "n_adoptions": int(d.y.sum()),
                "base_rate_unexposed": float(d.loc[(d.E == 0) & (d.Cn == 0), "y"].mean()), "n_adopters": int((A2 < 9999).any(1).sum()),
                "n_articles_with_mention": int((pfx > 0).sum())}
        if Aref is not None and rel is REL_ALT:
            post_main = (Aref > entry[:, None]) & (Aref < 9999); post_alt = (A2 > entry[:, None]) & (A2 < 9999)
            info["events_gained_vs_main"] = int((post_alt & ~post_main).sum()); info["events_lost_vs_main"] = int((post_main & ~post_alt).sum())
            info["moved_from_entry_year"] = int((post_alt & (Aref == entry[:, None])).sum())
        if Aref is None: Aref = A2
        t = tid(m, info)
        for b in [1, 2, 3]:
            dd, se, pv = contrast(m, f"E{b}", f"C{b}")
            t = pd.concat([t, pd.DataFrame([{"term": f"E{b}-C{b}", "estimate": dd, "se": se, "p": pv, "n": m._N, "definition": lab}])])
        alt.append(t); p("alt", lab, int(d.y.sum())); del m, d, A2; gc.collect()
    save(pd.concat(alt), "t_definitions")
    json.dump(S, open(f"{OUT}/summary_defs.json", "w"), indent=1)
    p("DONE defs")

if STAGE == "useval" and SUBSET == "use":
    # descriptive check of the use classification (Extended Data Table 6): share of classified articles reporting use, location of
    # mentions by class, and share reporting use by the article's institutional quartile (highest quartile among its authors)
    CMPm = fmask(U["cmp_pub"], U["cmp_fam"]) & PF; ABSm = PF_ABS & PF; METHm = PF_METH & PF
    pq = np.full(nP, -1, np.int8); np.maximum.at(pq, ap, tier_of(ao))
    rows = []
    for g in range(8):
        has = COVERED & ((PF >> g) & 1).astype(bool); u = has & ((PF_USE >> g) & 1).astype(bool)
        c = has & ((CMPm >> g) & 1).astype(bool) & ~u; ps = has & ~u & ~c
        a = ((ABSm >> g) & 1).astype(bool); m = ((METHm >> g) & 1).astype(bool)
        rows.append([FAMS[g], int(has.sum()), u.sum() / has.sum(), int(((PF_STRICT >> g) & 1).astype(bool)[has].sum()) / has.sum(),
                     a[u].mean(), a[c].mean(), a[ps].mean(), m[u].mean(), m[ps].mean()] +
                    [u[has & (pq == k)].sum() / max((has & (pq == k)).sum(), 1) for k in range(4)])
    has = COVERED & (PF > 0); u = has & (PF_USE > 0)
    rows.append(["all", int(has.sum()), u.sum() / has.sum(), (has & (PF_STRICT > 0)).sum() / has.sum()] + [np.nan] * 5 +
                [u[has & (pq == k)].sum() / (has & (pq == k)).sum() for k in range(4)])
    save(pd.DataFrame(rows, columns=["family", "articles", "share_use", "share_strict", "abstract_if_use", "abstract_if_comparison",
                                     "abstract_if_passing", "methods_if_use", "methods_if_passing", "use_Q1", "use_Q2", "use_Q3", "use_Q4"]),
         "t_use_classifier_check")
    p("DONE useval")
