"""Formats the tables of the manuscript (third revision) from the CSV outputs of aan_revision3.py and aan_shuffle_rev3.py.
python make_ms_tables.py <results_dir> <out_dir> <aan_core.npz>   (results_dir holds tables_rev2/, tables_rev3*/ and use_classifier/)"""
import sys, os, json
import numpy as np, pandas as pd
RD, OD = sys.argv[1], sys.argv[2]; os.makedirs(OD, exist_ok=True)
T3, TE, TU = f"{RD}/tables_rev3/", f"{RD}/tables_rev3_epmc/", f"{RD}/tables_rev3_use/"
FAMS = ["LSTM", "GPT", "XGBoost", "ResNet", "U-Net", "AlphaFold", "VGG", "ViT"]
def J(name, obj): json.dump(obj, open(f"{OD}/{name}.json", "w"), ensure_ascii=False)
def pp(r, k=100, d=2): return f"{r.estimate * k:.{d}f} ({r.se * k:.{d}f})"
def pick(t, **kw):
    m = np.ones(len(t), bool)
    for c, v in kw.items(): m &= (t[c] == v).values
    return t[m].iloc[0]
num = lambda x: f"{int(x):,}"

# ---------------- Table 1
t1 = pd.read_csv(T3 + "t1_contagion.csv"); c1 = pd.read_csv(T3 + "t1_contrasts.csv")
models = ["(1) coauthor", "(2) + later adopters", "(3) + citations", "(3m) same sample as (4), no researcher FE", "(4) + researcher FE"]
lab = {"E": ("adopting coauthor", "adopting coauthors"), "F": ("later-adopting coauthor", "later-adopting coauthors"), "C": ("cited adopting article", "cited adopting articles")}
rows = [["", "(1)", "(2)", "(3)", "(4)", "(5)"]]
for v in "EFC":
    for b in [1, 2, 3]:
        nm = f"{b if b < 3 else '3+'} {lab[v][0] if b == 1 else lab[v][1]}"
        rows.append([nm] + [pp(pick(t1, model=m, term=f"{v}{b}")) if ((t1.model == m) & (t1.term == f"{v}{b}")).any() else "" for m in models])
for b in [1, 2, 3]:
    rows.append([f"Coauthor minus citation, {b if b < 3 else '3+'}"] + ["", ""] + [pp(pick(c1, model=m, contrast=f"E{b}-C{b}")) for m in models[2:]])
rows += [["Years since entry", "Yes", "Yes", "Yes", "No", "No"], ["Researcher fixed effects", "No", "No", "No", "No", "Yes"],
         ["Fitted observations"] + [num(pick(t1, model=m, term="E1").n) for m in models],
         ["R²"] + [f"{pick(t1, model=m, term='E1').r2:.3f}" for m in models]]
J("t1", rows)

# ---------------- Table 2
te = pd.read_csv(T3 + "t_tier_exposure_2020.csv").set_index("tier")
pc = pd.read_csv(T3 + "t3a_periphery_channels.csv"); pc = pc[pc["sample"] == "2020-2025"]
sc = pd.read_csv(T3 + "t3d_source_citations.csv")
rows = [["", "Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"], ["A. First mention and exposure, 2020–2025 (%)", "", "", "", ""],
        ["First mentions per researcher–family–year"] + [f"{100 * te.loc[k, 'adoption_rate']:.1f}" for k in range(4)],
        ["Exposed through coauthors"] + [f"{100 * te.loc[k, 'coauthor_exposed']:.1f}" for k in range(4)],
        ["Exposed through citations"] + [f"{100 * te.loc[k, 'citation_exposed']:.1f}" for k in range(4)],
        ["B. Extra coefficient at Q1 institutions, 2020–2025 (pp)", "1", "2", "3+", ""],
        ["Coauthor exposure"] + [pp(pick(pc, term=f"E{b}xlow")) for b in [1, 2, 3]] + [""],
        ["Citation exposure"] + [pp(pick(pc, term=f"C{b}xlow")) for b in [1, 2, 3]] + [""],
        ["Citation minus coauthor"] + [pp(pick(pc, term=f"C{b}xlow-E{b}xlow")) for b in [1, 2, 3]] + [""],
        ["C. Citations received by articles mentioning a model", "", "", "", ""]]
for outc, nm in [("cites_g", "From later same-model articles"), ("cites_corpus", "From all later corpus articles"), ("cites_all", "All citations"),
                 ("share same-model among corpus citations", "Same-model share of corpus citations (LPM)")]:
    rows.append([nm, "Ref."] + [pp(pick(sc, outcome=outc, term=f"T{k}"), 1, 3) for k in [2, 3, 4]])
for outc, nm in [("cites_g", "Article–family rows / articles, Poisson models"), ("share same-model among corpus citations", "Article–family rows / articles, share model")]:
    r = pick(sc, outcome=outc, term="T2"); rows.append([nm, f"{num(r.n)} / {num(r.n_articles)}", "", "", ""])
J("t2", rows)

# ---------------- Extended Data Table 1
fl = pd.read_csv(T3 + "s_sample_flow.csv")
rows = [["Step", "Count"]]
for s, c in fl.values:
    s = s.replace("Researcher-family", "Researcher–family").replace("researcher-family-years", "researcher–family–years")
    if s.startswith("  "): s = "\u2003" + s.strip()
    c = c if "/" not in str(c) else " / ".join(num(x) for x in str(c).split(" / "))
    rows.append([s, num(c) if "/" not in str(c) else c])
J("ed1", rows)

# ---------------- Extended Data Table 2
rb = pd.read_csv(T3 + "t_robustness.csv"); rc = pd.read_csv(T3 + "t_robustness_contrasts.csv")
specs = [("cluster: institution", "Clustered by institution"), ("cluster: researcher + institution", "Two-way clustering (researcher, institution)"),
         ("main placebo, focal years to 2023", "Focal years 2013–2023, placebo: any later adoption"),
         ("placebo window t+1..t+2, focal years to 2023", "Focal years 2013–2023, placebo: adoption in t+1 or t+2"),
         ("original specification (current-year activity, all-years field and institution)", "Original specification"),
         ("without LSTM", "Without LSTM"), ("citations split: non-collaborator sources", "Citations of non-collaborators only"),
         ("citation incidences (every citing paper and author counted)", "Citation incidences (every citing paper counted)"),
         ("logit hazard", "Logit hazard (log-odds)")]
rows = [["Specification", "E1", "E2", "E3", "C1", "C2", "C3", "P1", "P2", "P3", "E3 − C3", "N"]]
for s, nm in specs:
    t = rb[rb.spec == s]; k = 1 if s == "logit hazard" else 100
    def g(term):
        x = t[t.term == term]; return pp(x.iloc[0], k) if len(x) else ""
    C = [g(f"O{b}") or g(f"C{b}") for b in [1, 2, 3]]
    P = [g(f"W{b}") or g(f"F{b}") for b in [1, 2, 3]]
    cc = rc[(rc.spec == s) & (rc.contrast == "E3-C3")]
    rows.append([nm] + [g(f"E{b}") for b in [1, 2, 3]] + C + P + [pp(cc.iloc[0], k) if len(cc) else "—", num(t.n.iloc[0])])
J("ed2", rows)

# ---------------- Extended Data Table 3
def defrows(path, labels):
    d = pd.read_csv(path); out = []
    for key, nm in labels:
        e = pick(d, definition=key, term="E3")
        out.append([nm, num(e.n_researchers), num(e.n_obs_raw), num(e.n), num(e.n_adoptions), f"{100 * e.base_rate_unexposed:.2f}",
                    pp(e), pp(pick(d, definition=key, term="C3")), pp(pick(d, definition=key, term="E3-C3")), pp(pick(d, definition=key, term="F3"))])
    return out
rows = [["Definition", "Researchers", "Observations", "Fitted", "First mentions", "Base rate (%)", "E3", "C3", "E3 − C3", "P3"],
        ["A. Full corpus (537,035 articles)"] + [""] * 9]
rows += defrows(T3 + "t_definitions.csv", [("main (full-text mention)", "Dimensions full text (main)"),
                                          ("release dates: AlphaFold2 2021, ChatGPT 2022", "Main, AlphaFold2 2021 and ChatGPT 2022"),
                                          ("title or abstract mention", "Dimensions title or abstract")])
rows += [["B. Europe PMC universe (100,247 articles)"] + [""] * 9]
rows += defrows(TE + "t_definitions.csv", [("Dimensions full-text mention, Europe PMC-covered articles", "Dimensions full text"),
                                          ("Europe PMC open-access full text, any mention", "Europe PMC full text"),
                                          ("Europe PMC open-access full text, Methods mention", "Europe PMC Methods section")])
rows += [["C. Classified full texts (100,257 articles)"] + [""] * 9]
rows += defrows(TU + "t_definitions.csv", [("Dimensions full-text mention, harvested articles", "Dimensions full text"),
                                          ("classified use of the model (rule-based)", "Rule-classified use report"),
                                          ("classified use, strict rule (own agent named)", "Use report, own agent named")])
J("ed3", rows)
vm = pd.read_csv(T3 + "v_mentions_by_definition.csv").set_index("family")
U = np.load(f"{RD}/use_classifier/aan_use.npz"); Z = np.load(sys.argv[3])
PF = Z["pub_fam"].astype(np.int64); nP = len(PF)
def fm(p, f):
    x = np.zeros(nP, np.int64); np.bitwise_or.at(x, p, np.left_shift(1, f.astype(np.int64))); return x & PF
USE, ST = fm(U["use_pub"], U["use_fam"]), fm(U["strict_pub"], U["strict_fam"])
rows = [["Family", "Full text (Dimensions)", "Title or abstract", "Europe PMC full text", "Europe PMC Methods", "Use report", "Use report, own agent"]]
for g, f in enumerate(FAMS):
    rows.append([f] + [num(vm.loc[f, c]) for c in ["full_text_any", "title_abstract", "epmc_oa_full_text", "epmc_methods"]] +
                [num(((USE >> g) & 1).sum()), num(((ST >> g) & 1).sum())])
J("ed3b", rows)

# ---------------- Extended Data Table 4
pr = pd.read_csv(T3 + "t_prerelease_by_family.csv")
rows = [["Family", "Specification", "Pre-release tie", "Later ties only", "Pre-release minus later", "Tie age (centred)", "Log joint papers (centred)", "Exposed (pre-release)", "N"]]
for f in ["GPT", "AlphaFold", "ViT"]:
    for i, (s, nm) in enumerate([("base", "Base"), ("+ log pre-release ties", "+ log pre-release ties"),
                                 ("+ tie age and prior joint papers (centred)", "+ tie age, prior joint papers")]):
        t = pr[(pr.family == f) & (pr.spec == s)]; g = lambda term: pp(t[t.term == term].iloc[0]) if (t.term == term).any() else ""
        rows.append([f if i == 0 else "", nm, g("Pre1"), g("Post_only"), g("Pre1-Post_only"), g("c_age"), g("c_joint"),
                     num(t.n_pre_exposed.iloc[0]), num(t[t.term == "Pre1"].n.iloc[0])])
J("ed4", rows)

# ---------------- Extended Data Table 5
mc = pd.read_csv(T3 + "t3c_model_choice_by_tier.csv"); mc = mc[(mc.spec == "tier + funding") & (mc.term == "Q4")]
samples = ["all first mentions 2020-2025", "post-entry first mentions 2020-2025", "all first mentions 2018-2025", "post-entry first mentions 2018-2025"]
summ = json.load(open(T3 + "summary_strat.json"))
rows = [["Outcome", "All, 2020–2025", "After entry, 2020–2025", "All, 2018–2025", "After entry, 2018–2025"]]
for o, nm in [(f, f) for f in sorted(FAMS, key=lambda x: x.lower()) if f != "ViT"] + [("ViT", "ViT"), ("frontier", "Released 2020 or later")]:
    rows.append([nm] + [pp(pick(mc, outcome=o, sample=s)) for s in samples])
rows.append(["First mentions, all (fitted)"] + [f"{num(summ[f'n_events[{s}]'])} ({num(pick(mc, outcome='GPT', sample=s).n)})" for s in samples])
J("ed5", rows)

# ---------------- Extended Data Table 6
v = pd.read_csv(TU + "t_use_classifier_check.csv")
rows = [["Family", "Articles", "Use (%)", "Own agent (%)", "Abstract | use", "Abstract | comparison", "Abstract | passing", "Methods | use", "Methods | passing", "Use, Q1 (%)", "Use, Q4 (%)"]]
for _, r in v.iterrows():
    f_ = lambda x: "" if pd.isna(x) else f"{100 * x:.1f}"
    rows.append([r.family if r.family != "all" else "All families", num(r.articles), f_(r.share_use), f_(r.share_strict), f_(r.abstract_if_use),
                 f_(r.abstract_if_comparison), f_(r.abstract_if_passing), f_(r.methods_if_use), f_(r.methods_if_passing), f_(r.use_Q1), f_(r.use_Q4)])
J("ed6", rows)

# ---------------- Extended Data Table 7: observation thresholds
J("ed7", [["Family", "Variants searched", "Threshold year", "Event that sets the threshold", "Sensitivity analysis"],
          ["LSTM", "LSTM, long short-term memory", "2012", "Start of the observation window (model published 1997)", "Excluded entirely"],
          ["VGG", "VGG16, VGG19, VGGNet", "2014", "Preprint and released weights", "—"],
          ["XGBoost", "XGBoost", "2014", "Public software release (paper 2016)", "—"],
          ["U-Net", "U-Net", "2015", "Conference paper and code", "—"],
          ["ResNet", "ResNet", "2016", "Conference paper and released models (preprint December 2015)", "—"],
          ["AlphaFold", "AlphaFold, AlphaFold2", "2018", "First system presented (CASP13)", "2021 (AlphaFold2 paper and code)"],
          ["GPT", "ChatGPT, GPT-3, GPT-3.5, GPT-4", "2020", "GPT-3 paper and API", "2022 (ChatGPT release)"],
          ["ViT", "vision transformer", "2020", "Preprint and released weights", "—"]])

# ---------------- permutation benchmarks and chain diagnostics
if not os.path.exists(f"{RD}/tables_rev3/t_shuffle_feasible_diagnostics.csv"): sys.exit("feasible chain outputs not found; tables other than ed8/shuffle3 written")
st = pd.read_csv(f"{RD}/tables_rev2/t_shuffle_stratified.csv")          # stratified scheme: unchanged code and inputs
fe = pd.read_csv(f"{RD}/tables_rev3/t_shuffle_feasible.csv")
dg = pd.read_csv(f"{RD}/tables_rev3/t_shuffle_feasible_diagnostics.csv", index_col=0).iloc[:, 0]
ob = st[st.kind == "observed"].iloc[0]; ps = st[st.kind == "permuted"]; pf_ = fe[fe.kind == "permuted"]
pv = lambda P: (1 + (P[["E1", "E2", "E3"]].values >= ob[["E1", "E2", "E3"]].values.astype(float)).sum(0)) / (len(P) + 1)
SH = dict(n=str(len(ps)), m1=f"{100 * ps.E1.mean():.1f}", m2=f"{100 * ps.E2.mean():.1f}", m3=f"{100 * ps.E3.mean():.1f}",
          x1=f"{100 * ps.E1.max():.1f}", x2=f"{100 * ps.E2.max():.1f}", x3=f"{100 * ps.E3.max():.1f}",
          o1=f"{100 * ob.E1:.1f}", o2=f"{100 * ob.E2:.1f}", o3=f"{100 * ob.E3:.1f}", p=f"{max(pv(ps)):.3f}",
          infeas=f"{100 * ps.infeasible_share.mean():.0f}", fn=str(len(pf_)), fm1=f"{100 * pf_.E1.mean():.1f}", fm2=f"{100 * pf_.E2.mean():.1f}",
          fm3=f"{100 * pf_.E3.mean():.1f}", fx1=f"{100 * pf_.E1.max():.1f}", fx2=f"{100 * pf_.E2.max():.1f}", fx3=f"{100 * pf_.E3.max():.1f}",
          fmoved=f"{100 * dg['final_displacement']:.0f}", fmeandisp=f"{100 * dg['mean_displacement']:.0f}", fever=f"{100 * dg['ever_moved']:.0f}",
          facc=f"{100 * dg['mean_acceptance']:.1f}", frozen=f"{int(dg['frozen_old_rule'])}", single=f"{int(dg['singletons'])}",
          fac1=f"{dg['E3_lag1']:.2f}", fac10=f"{dg['E3_lag10']:.2f}")
chains = [("Main chain (burn-in 50)", "t_shuffle_feasible"), ("Second chain (seed 7, burn-in 50)", "t_shuffle_feasible_chain2"),
          ("Third chain (seed 11, burn-in 500)", "t_shuffle_feasible_chain3")]
rows = [["Chain", "Draws", "Mean E1", "Mean E2", "Mean E3", "Max E3", "Acceptance (%)", "Displacement, mean (%)", "Displacement, final (%)", "Lag-1 autocorr. E3", "Lag-10 autocorr. E3"]]
for nm, f in chains:
    if not os.path.exists(f"{RD}/tables_rev3/{f}.csv"): continue
    c = pd.read_csv(f"{RD}/tables_rev3/{f}.csv"); c = c[c.kind == "permuted"]; d = pd.read_csv(f"{RD}/tables_rev3/{f}_diagnostics.csv", index_col=0).iloc[:, 0]
    rows.append([nm, str(len(c)), f"{100 * c.E1.mean():.2f}", f"{100 * c.E2.mean():.2f}", f"{100 * c.E3.mean():.2f}", f"{100 * c.E3.max():.2f}",
                 f"{100 * d['mean_acceptance']:.1f}", f"{100 * d['mean_displacement']:.1f}", f"{100 * d['final_displacement']:.1f}", f"{d['E3_lag1']:.2f}", f"{d['E3_lag10']:.2f}"])
nm_ = f"{RD}/tables_rev3/t_shuffle_stratified_nomask.csv"
if os.path.exists(nm_):
    c = pd.read_csv(nm_); o = c[c.kind == "observed"].iloc[0]; c = c[c.kind == "permuted"]
    SH.update(nmo3=f"{100 * o.E3:.1f}", nmm3=f"{100 * c.E3.mean():.1f}", nmx3=f"{100 * c.E3.max():.1f}", nmn=str(len(c)),
              nmo1=f"{100 * o.E1:.1f}", nmo2=f"{100 * o.E2:.1f}", nmm1=f"{100 * c.E1.mean():.1f}", nmm2=f"{100 * c.E2.mean():.1f}")
J("ed8", rows); J("shuffle3", SH)
print(json.dumps(SH, indent=0))
