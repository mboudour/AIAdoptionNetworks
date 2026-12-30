# AIAdoptionNetworks

Code and derived tables for the paper *Collaborative and Bibliographic Exposure and First Mentions of AI Models across Science* (Moses Boudourides, Northwestern University).

The study follows first observed mentions of eight AI model families (LSTM, GPT, XGBoost, ResNet, U-Net, AlphaFold, VGG, Vision Transformer) in 537,035 articles without a computer-science classification (Dimensions, 2012–2025), and relates them to prior exposure through coauthors and through cited articles.

## Data

The bibliographic records come from the Dimensions API and are licensed, so they are not redistributed here. Anyone with Dimensions API access can rebuild them with the harvesting scripts (a `~/.dimensions/dsl.ini` file with the API key is read by `dimcli.login()`). The Europe PMC records come from the open Europe PMC REST service.

## Pipeline

| Step | Script | Output |
|---|---|---|
| 1 | `scripts/01_harvest_corpus.py` | raw article records per family and date slice |
| 2 | `scripts/02_pack_and_orgs.py` | `aan_core.npz`, `orgs.csv.gz` (authorships, articles, institutions and their 2015–2019 output and funding) |
| 3 | `scripts/03_harvest_references.py` | `aan_refs.npz` (citation links within the corpus) |
| 4 | `scripts/04_pack_funders.py` | `aan_funders.npz` (funded articles) |
| 5 | `scripts/05_harvest_validation.py` | `aan_validation.npz` (title/abstract and Europe PMC mentions) |
| 6 | `scripts/aan_revision2.py` | all estimates, in `tables_rev2/` and `tables_rev2_epmc/` |
| 7 | `scripts/aan_shuffle_rev2.py` | permutation benchmarks (`t_shuffle_stratified.csv`, `t_shuffle_feasible.csv`) |
| 8 | `scripts/make_figures.py` | Figs. 1–6 |

Steps 6–8, with the inputs of steps 2–5 in one folder `INPUTS`:

```bash
cd results
export AAN_CACHE=$PWD/../cache
for s in main strat defs; do AAN_STAGE=$s AAN_SUBSET=all python ../scripts/aan_revision2.py INPUTS; done
AAN_STAGE=defs AAN_SUBSET=epmc python ../scripts/aan_revision2.py INPUTS
python ../scripts/aan_shuffle_rev2.py INPUTS stratified 999
python ../scripts/aan_shuffle_rev2.py INPUTS feasible 999
python ../scripts/make_figures.py . .
```

The `main` stage must run before `strat` and before the permutation scripts, because it writes the panel to `$AAN_CACHE`. The main stage needs about 7 GB of memory.

## Results

`results/tables_rev2/` and `results/tables_rev2_epmc/` hold every estimate reported in the paper (one CSV per table or analysis, with coefficients, standard errors, p-values and sample sizes), and `results/` holds Figs. 1–6 as drawn by `make_figures.py`.

## Software

Python 3.12 with numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, statsmodels 0.15.0, pyfixest 0.70.1, matplotlib 3.11.2, networkx 3.7, pygraphviz 2.0.4 (Graphviz) and dimcli (harvesting only). See `requirements.txt`.


## Use classification (third revision)

- `scripts/06_harvest_sentences.py` maps corpus DOIs to PubMed Central, fetches open-access JATS full texts and extracts every sentence naming a model family.
- `scripts/07_use_classifier.py` classifies those sentences with fixed lexical rules (use, strict use, comparison) and writes `aan_use.npz`.
- `AAN_SUBSET=use python scripts/aan_revision2.py <inputs>` rebuilds the panel on the classified articles (`AAN_STAGE=defs` for the definitions table; `AAN_STAGE=main|strat` with `AAN_RULE=mention|use` for the full analysis on first mentions or first uses). Outputs: `results/tables_rev2_use*`.


## Third revision

- `scripts/aan_terms.py`: the variant dictionary shared by the sentence harvester (06) and the classifier (07).
- `scripts/07_use_classifier.py`: rule-based use-report classifier (five patterns, negation, literature vetoes, strict own-agent rule, built-in test sentences).
- `scripts/aan_revision3.py`: all analyses, with one institution-to-quartile map, citation exposure in distinct cited articles (incidence count as sensitivity), centred tie controls, citation models on a common sample clustered by article, channel support tables and the classifier check (`AAN_STAGE=useval AAN_SUBSET=use`). Outputs: `results/tables_rev3*`.
- `scripts/aan_shuffle_rev3.py`: permutation benchmarks; the feasible-date chain pairs adopters within strata and writes diagnostics; `AAN_NOMASK=1` drops the same-year exclusion.
- `scripts/make_ms_tables.py` and `scripts/make_figures.py`: the manuscript's tables and figures from the CSV outputs.
