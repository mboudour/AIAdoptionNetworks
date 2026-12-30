"""Rule-based classification of model mentions in open-access full texts.
Input: aan_sentences.jsonl.gz (from 06_harvest_sentences.py). Output: aan_use.npz (use_pub, use_fam, cmp_pub, cmp_fam),
use_classifier_summary.csv and use_classifier_examples.csv.
A sentence is a USE sentence if it names the family, lies in the abstract, methods or results, is running text, contains an
application cue tied to the study's own work (first-person verbs, passive application verbs, or "using/with/by/via <model>"),
and contains no literature cue (citations of other studies, "has been used", "previous studies", "proposed by", ...).
A sentence is a COMPARISON sentence if it lies in the methods or results and contains a comparison cue but is not a use sentence.
A STRICT use sentence additionally names the study's own agent (we, our, us) or "this/the present study" before the model.
An article uses a family if it has at least one use sentence for it; comparison-only if it has comparison sentences but no use
sentence; otherwise the family is mentioned only in passing (background, introduction, discussion, tables or captions).
python 07_use_classifier.py <aan_sentences.jsonl.gz> <out_dir>"""
import sys, os, gzip, json, re, collections
import numpy as np, pandas as pd
SRC, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
FAMS = ["LSTM", "GPT", "XGBoost", "ResNet", "U-Net", "AlphaFold", "VGG", "ViT"]
TERMS = {"LSTM": r"(?:LSTMs?|long short-term memory)", "GPT": r"(?:ChatGPT|GPT-3\.5|GPT-3|GPT-4o?|GPT-4)", "XGBoost": r"XGBoost",
         "ResNet": r"ResNet(?:-?\d+)?", "U-Net": r"U-Net(?:\+\+)?", "AlphaFold": r"AlphaFold\s?(?:2|3|-Multimer|DB)?", "VGG": r"VGG(?:16|19|Net|-16|-19)",
         "ViT": r"vision transformers?"}
AV = r"(?:used|utili[sz]ed|employed|applied|adopted|implemented|trained|retrained|fine-?tuned|developed|built|constructed|deployed|run|executed|selected|chosen|prompted|queried|fitted|optimi[sz]ed|configured|initiali[sz]ed|modified|predicted|generated|modelled|modeled|performed|conducted|obtained|downloaded|installed|leveraged)"
FP = (r"\b(?:we|our|us)\b[^.;]{0,80}?\b(?:use|used|using|utili[sz]e|utili[sz]ed|employ|employed|apply|applied|adopt|adopted|implement|implemented|train|trained|"
      r"retrain|fine-?tune|fine-?tuned|develop|developed|build|built|construct|constructed|deploy|deployed|run|ran|select|selected|chose|prompt|prompted|query|queried|"
      r"ask|asked|fit|fitted|optimi[sz]e|optimi[sz]ed|leverage|leveraged|predict|predicted|generate|generated|model|modelled|modeled|obtain|obtained|compare|compared|evaluate|evaluated|test|tested)\b")
LIT = re.compile(r"(?:\bet al\b|\bprevious(?:ly)?\b|\bprior (?:studies|work|research)\b|\bstudies\b|\bhas been (?:widely |successfully |extensively )?(?:used|applied|employed|adopted|shown|proposed|reported)|"
                 r"\bhave been (?:widely |successfully |extensively )?(?:used|applied|employed|adopted|shown|proposed|reported)|\bproposed by\b|\bintroduced by\b|\bdeveloped by\b|\breported\b|"
                 r"\brecent(?:ly)?\b|\bliterature\b|\breviews?\b|\bis (?:a|an) (?:type|kind|variant|class|form)\b|\bwidely used\b|\bpopular\b|\bsuch as\b|\be\.g\.|"
                 r"\[\d+(?:[,–-]\s?\d+)*\]|\(\w+ et al\.?,? \d{4}\))", re.I)
CMP = re.compile(r"(?:\bcompared? (?:with|to|against)\b|\bcomparison\b|\boutperform\w*\b|\bbenchmark\w*\b|\bbaselines?\b|\bunlike\b|\bin contrast\b|\bthan\b|\bversus\b|\bvs\.?\b)", re.I)
USE = {f: re.compile(r"(?:" + FP + r"[^.;]{0,120}?\b" + t + r"\b|\b" + t + r"\b[^.;]{0,60}?\b(?:was|were|is|are|has been|had been|have been)\s+(?:then\s+|first\s+|also\s+|subsequently\s+)?" + AV +
                     r"|\b(?:using|with|by|via|through|from)\s+(?:the\s+|a\s+|an\s+|pre-?trained\s+|fine-?tuned\s+|open-?source\s+)?" + t + r"\b|\bour\s+(?:[\w-]+\s+){0,2}" + t + r"\b|\b" + t + r"(?:-based)?\s+(?:predictions?|structures?|models?|outputs?|responses?|answers?)\s+(?:were|was|of|for)\b)", re.I)
       for f, t in TERMS.items()}
STRICT = {f: re.compile(r"(?:" + FP + r"|\b(?:this|the present|the current) (?:study|work|paper)\b)[^.;]{0,120}?\b" + t + r"\b", re.I) for f, t in TERMS.items()}
SECTION_OK = {"abstract", "methods", "results"}
art_use, art_cmp, art_any, art_strict = (collections.defaultdict(set) for _ in range(4))
cnt = collections.Counter(); ex = []; ok_pubs = []
for line in gzip.open(SRC, "rt"):
    r = json.loads(line)
    if not r["ok"]: continue
    i = r["pub_idx"]; ok_pubs.append(i)
    for s in r["sents"]:
        f = s["fam"]; art_any[i].add(f); txt = s["s"]
        if "\\documentclass" in txt: txt = txt.split("\\documentclass")[0]
        cnt[("sent", f)] += 1
        if s["sec"] not in SECTION_OK or s["kind"] != "para": continue
        lit = bool(LIT.search(txt))
        if USE[f].search(txt) and not lit:
            art_use[i].add(f); cnt[("use_sent", f)] += 1
            if STRICT[f].search(txt): art_strict[i].add(f)
            if len(ex) < 4000 and cnt[("use_sent", f)] % 50 == 1: ex.append([f, "use", s["sec"], txt[:400]])
        elif CMP.search(txt):
            art_cmp[i].add(f); cnt[("cmp_sent", f)] += 1
            if len(ex) < 4000 and cnt[("cmp_sent", f)] % 50 == 1: ex.append([f, "comparison", s["sec"], txt[:400]])
rows, UP_, UF_, CP_, CF_, SP_, SF_ = [], [], [], [], [], [], []
for g, f in enumerate(FAMS):
    arts = [i for i, fs in art_any.items() if f in fs]
    use = [i for i in arts if f in art_use[i]]; cmp_ = [i for i in arts if f in art_cmp[i] and f not in art_use[i]]
    st = [i for i in arts if f in art_strict[i]]; SP_ += st; SF_ += [g] * len(st)
    UP_ += use; UF_ += [g] * len(use); CP_ += cmp_; CF_ += [g] * len(cmp_)
    rows.append([f, len(arts), len(use), len(cmp_), len(arts) - len(use) - len(cmp_), round(len(use) / max(len(arts), 1), 3), len(st),
                 cnt[("sent", f)], cnt[("use_sent", f)], cnt[("cmp_sent", f)]])
pd.DataFrame(rows, columns=["family", "articles_mentioning", "articles_use", "articles_comparison_only", "articles_passing_only", "share_use",
                            "articles_use_strict", "sentences", "use_sentences", "comparison_sentences"]).to_csv(f"{OUT}/use_classifier_summary.csv", index=False)
pd.DataFrame(ex, columns=["family", "class", "section", "sentence"]).to_csv(f"{OUT}/use_classifier_examples.csv", index=False)
np.savez_compressed(f"{OUT}/aan_use.npz", use_pub=np.array(UP_, np.int32), use_fam=np.array(UF_, np.int8),
                    cmp_pub=np.array(CP_, np.int32), cmp_fam=np.array(CF_, np.int8), strict_pub=np.array(SP_, np.int32), strict_fam=np.array(SF_, np.int8), covered=np.array(sorted(set(ok_pubs)), np.int32))
print(pd.read_csv(f"{OUT}/use_classifier_summary.csv").to_string())
