"""Draws Figs. 1-6 of the manuscript from the tables written by aan_revision2.py and aan_shuffle_rev2.py.
python make_figures.py <results_dir> [out_dir]
<results_dir> must contain tables_rev3/, tables_rev3_epmc/, tables_rev3_use/ and tables_rev2/t_shuffle_stratified.csv."""
import sys, os, json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, networkx as nx

RD = sys.argv[1] if len(sys.argv) > 1 else "."; OUT = sys.argv[2] if len(sys.argv) > 2 else "."
os.makedirs(OUT, exist_ok=True)
T = os.path.join(RD, "tables_rev3") + "/"; TE = os.path.join(RD, "tables_rev3_epmc") + "/"; TU = os.path.join(RD, "tables_rev3_use") + "/"; T2 = os.path.join(RD, "tables_rev2") + "/"
FAMS = ["LSTM", "GPT", "XGBoost", "ResNet", "U-Net", "AlphaFold", "VGG", "ViT"]
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "xtick.direction": "out", "ytick.direction": "out", "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42})
def letter(ax, s, dx=-0.18, dy=1.02): ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")
def save(fig, name): fig.savefig(os.path.join(OUT, name)); plt.close(fig); print("saved", name)
S = json.load(open(T + "summary_strat.json"))

# Fig. 1: coauthor exposure, placebo and permutation benchmarks
t1 = pd.read_csv(T + "t1_contagion.csv"); ss = pd.read_csv(T2 + "t_shuffle_stratified.csv"); sf = pd.read_csv(T + "t_shuffle_feasible.csv")
obs = ss[ss.kind == "observed"].iloc[0]; ps = ss[ss.kind == "permuted"]; pfz = sf[sf.kind == "permuted"]
def g(model, term, col="estimate"): return t1[(t1.model == model) & (t1.term == term)][col].values[0]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), layout="constrained", gridspec_kw={"width_ratios": [1.5, 1]})
ax = axs[0]; x = np.arange(3)
series = [("(1) coauthor", "E", "Coauthors only (n = 3,751,211)", "#1f4e9a", "o"), ("(3) + citations", "E", "With citation exposure (n = 3,751,211)", "#4d8fd1", "s"),
          ("(4) + researcher FE", "E", "With researcher fixed effects (n = 3,751,183)", "#9bbfe6", "D"), ("(3) + citations", "F", "Placebo: later-adopting coauthors", "#8a8a8a", "x")]
for i, (m, v, lab, col, mk) in enumerate(series):
    est = np.array([g(m, f"{v}{b}") for b in [1, 2, 3]]) * 100; se = np.array([g(m, f"{v}{b}", "se") for b in [1, 2, 3]]) * 100
    ax.errorbar(x + (i - 1.5) * 0.15, est, yerr=1.96 * se, fmt=mk, color=col, ms=4, capsize=0, lw=1, label=lab)
ax.axhline(0, color="#6B6B6B", lw=0.6, zorder=0); ax.set_xticks(x, ["1", "2", "3+"])
ax.set_xlabel("Adopting coauthors before the year"); ax.set_ylabel("Change in probability of first mention (pp)")
ax.legend(loc="upper left", fontsize=6.2); ax.margins(x=0.08); letter(ax, "a", -0.14)
ax = axs[1]; rng = np.random.default_rng(1)
for j, b in enumerate(["E1", "E2", "E3"]):
    ax.scatter(np.full(len(ps), j - 0.12) + rng.uniform(-0.06, 0.06, len(ps)), ps[b] * 100, s=3, color="#9a9a9a", alpha=0.5, lw=0, label="Stratified (999)" if j == 0 else None)
    ax.scatter(np.full(len(pfz), j + 0.12) + rng.uniform(-0.06, 0.06, len(pfz)), pfz[b] * 100, s=3, color="#d17a22", alpha=0.5, lw=0, marker="s", label="Feasible-date chain (999)" if j == 0 else None)
    ax.scatter([j], [obs[b] * 100], s=28, color="#1f4e9a", zorder=3, label="Observed" if j == 0 else None)
ax.set_xticks(range(3), ["1", "2", "3+"]); ax.set_xlabel("Adopting coauthors before the year"); ax.set_ylabel("Coauthor coefficient (pp)")
ax.set_ylim(0, 14); ax.legend(loc="upper left", fontsize=6.2, markerscale=2); ax.margins(x=0.15); letter(ax, "b", -0.2)
save(fig, "fig1_contagion.png")

# Fig. 2: cross-family exposure
X = pd.read_csv(T + "t_cross_family.csv", index_col=0).values
fig, ax = plt.subplots(figsize=(3.5, 3.3), layout="constrained"); v = 0.09
im = ax.imshow(X, cmap="RdBu_r", vmin=-v, vmax=v)
for i in range(8):
    for j in range(8):
        ax.text(j, i, f"{X[i, j]:.3f}".replace("0.", ".").replace("-.", "\u2212."), ha="center", va="center", fontsize=5.5, color="white" if abs(X[i, j]) > 0.055 else "black")
ax.set_xticks(range(8), FAMS, rotation=45, ha="right"); ax.set_yticks(range(8), FAMS)
ax.set_xlabel("Exposure: coauthors who mentioned"); ax.set_ylabel("Family first mentioned")
for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=ax, shrink=0.8, ticks=[-0.08, -0.04, 0, 0.04, 0.08]); cb.set_label("Coefficient on log(1 + exposure)", fontsize=6.5); cb.ax.tick_params(labelsize=6)
save(fig, "fig2_cross_family.png")

# Fig. 3: coauthor and citation exposure by family
ch = pd.read_csv(T + "t2_channels_by_family.csv")
E3 = ch[ch.term == "E3"].set_index("family"); C3 = ch[ch.term == "C3"].set_index("family"); D3 = ch[ch.term == "E3-C3"].set_index("family")
order = (E3.estimate / C3.estimate).sort_values().index.tolist()
fig, ax = plt.subplots(figsize=(3.5, 3.0), layout="constrained"); yv = np.arange(len(order))
ax.errorbar(E3.loc[order, "estimate"] * 100, yv + 0.12, xerr=1.96 * E3.loc[order, "se"] * 100, fmt="o", color="#1f4e9a", ms=4, lw=1, label="3+ adopting coauthors")
ax.errorbar(C3.loc[order, "estimate"] * 100, yv - 0.12, xerr=1.96 * C3.loc[order, "se"] * 100, fmt="s", color="#d17a22", ms=4, lw=1, label="3+ cited adopting articles")
ax.set_yticks(yv, [f + (" *" if D3.loc[f, "p_holm"] < 0.05 else "") for f in order]); ax.set_xlabel("Change in probability of first mention (pp)"); ax.set_xlim(0, 22)
ax.xaxis.grid(True, color="#e5e5e5", lw=0.5); ax.set_axisbelow(True)
fig.legend(loc="outside lower center", ncols=2, fontsize=6.5)
save(fig, "fig3_channels.png")

# Fig. 4: institutional output, model choice and exposure, 2020-2025
c = pd.read_csv(T + "t3c_model_choice_by_tier.csv"); pc = pd.read_csv(T + "t3a_periphery_channels.csv"); pc = pc[pc["sample"] == "2020-2025"].set_index("term")
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), layout="constrained"); ax = axs[0]
qa = c[(c.spec == "tier + funding") & (c.term == "Q4") & (c["sample"] == "all first mentions 2020-2025") & (c.outcome.isin(FAMS))].set_index("outcome")
qb = c[(c.spec == "tier + funding") & (c.term == "Q4") & (c["sample"] == "post-entry first mentions 2020-2025") & (c.outcome.isin(FAMS))].set_index("outcome")
o2 = qa.estimate.sort_values().index.tolist(); yv = np.arange(8)
ax.errorbar(qa.loc[o2, "estimate"] * 100, yv + 0.13, xerr=1.96 * qa.loc[o2, "se"] * 100, fmt="o", color="#1f4e9a", ms=3.5, lw=0.9, label=f"All first mentions (n = {S['n_events[all first mentions 2020-2025]']:,})")
ax.errorbar(qb.loc[o2, "estimate"] * 100, yv - 0.13, xerr=1.96 * qb.loc[o2, "se"] * 100, fmt="s", color="#d17a22", ms=3.5, lw=0.9, label=f"After entry (n = {S['n_events[post-entry first mentions 2020-2025]']:,})")
ax.axvline(0, color="#6B6B6B", lw=0.6); ax.set_yticks(yv, o2); ax.set_xlabel("Top minus bottom quartile, share of first mentions (pp)"); ax.margins(x=0.1)
ax.xaxis.grid(True, color="#e5e5e5", lw=0.5); ax.set_axisbelow(True); ax.legend(loc="upper left", fontsize=6); letter(ax, "a", -0.22)
ax = axs[1]; x = np.arange(3)
for v, lab, colr, mk, off in [("E", "Coauthor exposure", "#1f4e9a", "o", -0.1), ("C", "Citation exposure", "#d17a22", "s", 0.1)]:
    e = np.array([pc.loc[f"{v}{b}xlow", "estimate"] for b in [1, 2, 3]]) * 100; s = np.array([pc.loc[f"{v}{b}xlow", "se"] for b in [1, 2, 3]]) * 100
    ax.errorbar(x + off, e, yerr=1.96 * s, fmt=mk, color=colr, ms=4, lw=1, label=lab)
ax.axhline(0, color="#6B6B6B", lw=0.6); ax.set_xticks(x, ["1", "2", "3+"]); ax.set_xlabel("Exposures before the year")
ax.set_ylim(-0.9, 2.7); ax.set_ylabel("Extra coefficient at bottom-quartile\ninstitutions (pp)"); ax.legend(loc="upper right", fontsize=6.5, ncols=2); ax.margins(x=0.15)
letter(ax, "b", -0.2); save(fig, "fig4_stratification.png")

# Fig. 5: quotient graphs by institutional output quartile (Graphviz circo layout)
OEc = pd.read_csv(T + "q_coauthor_tier_obs_exp.csv", index_col=0).values; OEt = pd.read_csv(T + "q_citation_tier_obs_exp.csv", index_col=0).values
nres = pd.read_csv(T + "q_researchers_per_tier.csv", index_col=0).iloc[:, 0].values; npap = pd.read_csv(T + "q_papers_per_tier.csv", index_col=0).iloc[:, 0].values
names = ["Q1", "Q2", "Q3", "Q4"]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), layout="constrained")
for ax, OE, sizes, directed, lab, ass in [(axs[0], OEc, nres, False, "a", S["assort_coauthor_tier"]), (axs[1], OEt, npap, True, "b", S["assort_citation_tier"])]:
    G = nx.DiGraph() if directed else nx.Graph()
    for i in range(4): G.add_node(names[i], size=sizes[i])
    for i in range(4):
        for j in range(4):
            if i == j or (not directed and j < i): continue
            G.add_edge(names[i], names[j], weight=OE[i, j])
    pos = nx.nx_agraph.graphviz_layout(nx.Graph(G), prog="circo"); pos = {k: (v[0], v[1]) for k, v in pos.items()}
    wn = 6 * np.array([G[u][v]["weight"] for u, v in G.edges()]); ns = [900 * G.nodes[n]["size"] / max(sizes) for n in G.nodes()]
    if directed:
        nx.draw_networkx_edges(G, pos, ax=ax, width=wn, edge_color="#8a8a8a", arrows=True, arrowsize=8, connectionstyle="arc3,rad=0.18", node_size=ns, min_source_margin=9, min_target_margin=13)
    else:
        nx.draw_networkx_edges(G, pos, ax=ax, width=wn, edge_color="#8a8a8a")
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=ns, node_color="#9bbfe6", edgecolors="#1f4e9a", linewidths=0.8)
    for n, (px, py_) in pos.items(): ax.text(px, py_, n, ha="center", va="center", fontsize=7, zorder=5)
    ax.set_title(("Coauthorship" if not directed else "Citations") + f"  (r = {ass:.3f})", fontsize=7.5)
    ax.margins(0.12); ax.set_aspect("equal"); ax.axis("off"); letter(ax, lab, -0.02, 1.04)
save(fig, "fig5_quotient.png")

# Fig. 6: alternative mention definitions
du = pd.read_csv(TU + "t_definitions.csv"); d = pd.concat([pd.read_csv(T + "t_definitions.csv"), pd.read_csv(TE + "t_definitions.csv"), du[du.definition.str.startswith("classified")]])
labs = {"main (full-text mention)": "Full text (main)", "release dates: AlphaFold2 2021, ChatGPT 2022": "Full text, later release years", "title or abstract mention": "Title or abstract",
        "Dimensions full-text mention, Europe PMC-covered articles": "Full text (Dimensions)", "Europe PMC open-access full text, any mention": "Full text (Europe PMC)",
        "Europe PMC open-access full text, Methods mention": "Methods section (Europe PMC)",
        "classified use of the model (rule-based)": "Rule-classified use report", "classified use, strict rule (own agent named)": "Use report, own agent named"}
defs = list(labs); base = {k: d[(d.definition == k) & (d.term == "E1")].base_rate_unexposed.values[0] for k in defs}
fig, ax = plt.subplots(figsize=(3.5, 4.6), layout="constrained"); yv = np.array([9.6, 8.6, 7.6, 5.2, 4.2, 3.2, 0.8, -0.2])
for t, lab, colr, mk, off in [("E3", "3+ adopting coauthors", "#1f4e9a", "o", 0.2), ("C3", "3+ cited adopting articles", "#d17a22", "s", 0.0), ("F3", "3+ later-adopting coauthors", "#8a8a8a", "x", -0.2)]:
    e = np.array([d[(d.definition == k) & (d.term == t)].estimate.values[0] for k in defs]) * 100; s = np.array([d[(d.definition == k) & (d.term == t)].se.values[0] for k in defs]) * 100
    ax.errorbar(e, yv + off, xerr=1.96 * s, fmt=mk, color=colr, ms=3.5, lw=0.9, label=lab)
ax.set_yticks(yv, [labs[k] for k in defs], fontsize=6.5); ax.axvline(0, color="#6B6B6B", lw=0.6)
for k, yy in zip(defs, yv): ax.text(14.6, yy, f"{base[k] * 100:.1f}%", ha="left", va="center", fontsize=6.5, color="#6B6B6B")
ax.text(14.6, 10.4, "base", ha="left", va="center", fontsize=6.5, color="#6B6B6B")
for yy, tx in [(10.35, "Full corpus"), (5.95, "Europe PMC universe"), (1.55, "Classified full texts")]: ax.text(-0.8, yy, tx, ha="left", va="center", fontsize=6.5, style="italic")
ax.set_xlim(-1, 17); ax.set_ylim(-0.8, 10.8); ax.set_xlabel("Change in probability of first mention (pp)")
ax.xaxis.grid(True, color="#e5e5e5", lw=0.5); ax.set_axisbelow(True); fig.legend(loc="outside lower center", ncols=2, fontsize=6.5)
save(fig, "fig6_definitions.png")
