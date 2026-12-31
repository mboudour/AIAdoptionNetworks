# AIAdoptionNetworks

Code and derived tables for the paper *Collaborative and Bibliographic Exposure and First Mentions of AI Models across Science* (Moses Boudourides, Northwestern University).

The study follows first observed mentions of eight AI model families (LSTM, GPT, XGBoost, ResNet, U-Net, AlphaFold, VGG, Vision Transformer) in 537,035 articles without a computer-science classification (Dimensions, 2012–2025), and relates them to prior exposure through coauthors and through cited articles.

## Data

The bibliographic records come from the Dimensions API and are licensed, so they are not redistributed here. Anyone with Dimensions API access can rebuild them with the harvesting scripts (a `~/.dimensions/dsl.ini` file with the API key is read by `dimcli.login()`). The Europe PMC records come from the open Europe PMC REST service, and the open-access full texts from PubMed Central through the NCBI E-utilities.

## Pipeline

| Step | Script | Output |
|---|---|---|
| 1 | `scripts/01_harvest_corpus.py` | raw article records per family and date slice |
| 2 | `scripts/02_pack_and_orgs.py` | `aan_core.npz`, `orgs.csv.gz` (authorships, articles, institutions and their 2015–2019 output and funding) |
| 3 | `scripts/03_harvest_references.py` | `aan_refs.npz` (citation links within the corpus) |
| 4 | `scripts/04_pack_funders.py` | `aan_funders.npz` (funded articles) |
| 5 | `scripts/05_harvest_validation.py` | `aan_validation.npz` (title/abstract and Europe PMC mentions) |
| 6 | `scripts/06_harvest_sentences.py` | `aan_sentences.jsonl.gz` (sentences naming a family in PubMed Central full texts) |
| 7 | `scripts/07_use_classifier.py` | `aan_use.npz` (rule-classified use reports, strict use reports, comparisons) |
| 8 | `scripts/aan_revision3.py` | all estimates, in `tables_rev3/`, `tables_rev3_epmc/`, `tables_rev3_use/`, `tables_rev3_use_rule_mention/`, `tables_rev3_use_rule_use/` |
| 9 | `scripts/aan_shuffle_rev3.py` | permutation benchmarks and chain diagnostics, in `tables_rev3/` |
| 10 | `scripts/make_ms_tables.py`, `scripts/make_figures.py`, `scripts/make_design_figure.py` | the manuscript's tables (JSON), the result figures and the study-design schematic |

`scripts/aan_terms.py` holds the variant dictionary shared by steps 6 and 7.

Steps 7–10, starting from a clean cache, with the inputs of steps 2–6 in one folder `INPUTS` (absolute path):

```bash
cd results
python ../scripts/07_use_classifier.py INPUTS/aan_sentences.jsonl.gz use_classifier && cp use_classifier/aan_use.npz INPUTS/
# full corpus (the main stage writes the panel that the strat stage and the permutation script read)
export AAN_CACHE=$PWD/../cache/all
for s in main strat defs; do AAN_STAGE=$s AAN_SUBSET=all python ../scripts/aan_revision3.py INPUTS; done
# Europe PMC universe and classified full texts
AAN_STAGE=defs AAN_SUBSET=epmc AAN_CACHE=$PWD/../cache/epmc python ../scripts/aan_revision3.py INPUTS
AAN_STAGE=defs AAN_SUBSET=use AAN_CACHE=$PWD/../cache/use python ../scripts/aan_revision3.py INPUTS
AAN_STAGE=useval AAN_SUBSET=use AAN_CACHE=$PWD/../cache/use python ../scripts/aan_revision3.py INPUTS
for r in mention use; do for s in main strat; do AAN_STAGE=$s AAN_SUBSET=use AAN_RULE=$r AAN_CACHE=$PWD/../cache/use_$r python ../scripts/aan_revision3.py INPUTS; done; done
# permutation benchmarks (read $AAN_CACHE/panel_rev3.pkl from the full-corpus main stage)
export AAN_CACHE=$PWD/../cache/all
python ../scripts/aan_shuffle_rev3.py INPUTS stratified 999
AAN_NOMASK=1 python ../scripts/aan_shuffle_rev3.py INPUTS stratified 199 3 50 ""
python ../scripts/aan_shuffle_rev3.py INPUTS feasible 999
python ../scripts/aan_shuffle_rev3.py INPUTS feasible 99 7 50 _chain2
python ../scripts/aan_shuffle_rev3.py INPUTS feasible 99 11 500 _chain3
# manuscript tables and figures
python ../scripts/make_ms_tables.py . ms INPUTS/aan_core.npz
python ../scripts/make_figures.py . .
python ../scripts/make_design_figure.py .
```

The arguments of `aan_shuffle_rev3.py` are the scheme, the number of draws, the random seed, the burn-in rounds of the feasible chain and a tag added to the output name; without a seed the stratified scheme uses 20261230 and the feasible chain 20261231. The main stage needs about 7 GB of memory; the permutation runs take one to two hours each on two cores. The released feasible-chain outputs were computed from a panel file identical, in every column the script uses, to the one the main stage writes (`results/tables_rev3/panel_equivalence.txt`).

## Results

The `results/tables_rev3*` folders hold every estimate reported in the paper (one CSV per table or analysis, with coefficients, standard errors, p-values and sample sizes), `results/use_classifier/` the classifier summaries, and `results/` the figures. In the Scientometrics version of the paper the files map to figure numbers as follows: `fig0_design.png` Fig. 1, `fig1_contagion.png` Fig. 2, `fig2_cross_family.png` Fig. 3, `fig6_definitions.png` Fig. 4, `fig3_channels.png` Fig. 5, `fig4_stratification.png` Fig. 6, `fig5_quotient.png` Fig. 7. Scripts and tables of earlier versions of the analysis are kept in `legacy/` and are not used by the pipeline above.

## Software

Python 3.12 with numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, statsmodels 0.15.0, pyfixest 0.70.1, matplotlib 3.11.2, networkx 3.7, pygraphviz 2.0.4 (Graphviz) and dimcli (harvesting only). See `requirements.txt`.
