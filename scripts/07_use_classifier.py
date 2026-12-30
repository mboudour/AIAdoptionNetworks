"""Rule-based classification of model-family mentions in open-access full texts (use reports).
python 07_use_classifier.py <aan_sentences.jsonl.gz> <out_dir>
Outputs: aan_use.npz (use_pub/use_fam, strict_pub/strict_fam, cmp_pub/cmp_fam, covered), use_classifier_summary.csv,
use_classifier_branches.csv, use_classifier_examples.csv.

Eligible sentences: paragraph text (not tables, captions or titles) in the abstract, Methods or Results. A sentence is a USE REPORT
for a family if one of five branches matches and no veto applies. T is any variant of the family (aan_terms.TOKEN, the dictionary
used by the harvester). Windows are counted in characters and never cross '.', ';' or '?'.
  B1 own agent + verb: we|our|us, then within 80 characters a verb of application (list V), then within 120 characters T.
  B2 passive: T, then within 60 characters was|were|is|are|has been|have been|had been, an optional adverb, and a participle of
     application (list P).
  B3 instrument: using|with|via|through|by|based on, an optional article or qualifier (pretrained, fine-tuned, open-source), then T.
  B4 possessive: our, up to two words, then T ("our U-Net").
  B5 model output: T or T-based, then predictions|predicted structures|structures|models|outputs|responses|answers|embeddings,
     then were|was|of|for.
Vetoes:
  negation: not|never|no|n't|neither|nor|without within the matched span or the 20 characters before it vetoes that match;
  strong literature cues (veto every branch): et al., previous(ly), prior/earlier studies|work|research, has/have been (widely|
     successfully|extensively) used|applied|employed|adopted|shown|proposed|reported, proposed by, introduced by, developed by,
     in their/his/her study, the literature, is a type|kind|variant|class|form of;
  weak literature cues (veto B2, B3 and B5 only, not the own-agent branches B1 and B4): numbered citations [n], author-year
     citations, recent(ly), review(s), widely used, popular, such as, e.g.;
  third-party agent (veto B2, B3, B5): the sentence opens with a capitalised name (or two joined by and/&), optionally et al.,
     followed by a verb of research activity ("Smith trained ...").
A STRICT use report names the study's own agent: B1 or B4 matches, or "this|the present|the current study|work|paper|analysis"
precedes T within 120 characters, together with a match of any branch.
A COMPARISON is an eligible sentence in the Methods or Results (not the abstract) that is not a use report and contains compared
with|to|against, comparison, outperform*, benchmark*, baseline(s), unlike, in contrast, than, versus, vs.
An article reports use of a family if at least one of its sentences is a use report for that family."""
import sys, os, gzip, json, re, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from aan_terms import FAMS, TOKEN

V = (r"use|used|using|utili[sz]e|utili[sz]ed|employ|employed|apply|applied|adopt|adopted|implement|implemented|train|trained|retrain|"
     r"retrained|fine-?tune|fine-?tuned|develop|developed|build|built|construct|constructed|deploy|deployed|run|ran|select|selected|"
     r"chose|prompt|prompted|query|queried|ask|asked|fit|fitted|optimi[sz]e|optimi[sz]ed|leverage|leveraged|predict|predicted|generate|"
     r"generated|model|modelled|modeled|obtain|obtained|evaluate|evaluated|test|tested|adapt|adapted|modify|modified|integrate|integrated")
P = (r"used|utili[sz]ed|employed|applied|adopted|implemented|trained|retrained|fine-?tuned|developed|built|constructed|deployed|run|"
     r"executed|selected|chosen|prompted|queried|fitted|optimi[sz]ed|configured|initiali[sz]ed|modified|adapted|integrated|leveraged|"
     r"performed|conducted|obtained|downloaded|installed|generated|predicted|modelled|modeled")
W = r"[^.;?]"                                                   # window character: no sentence break
NEG = re.compile(r"\b(?:not|never|no|neither|nor|without)\b|n't", re.I)
STRONG = re.compile(r"\bet al\b|\bprevious(?:ly)?\b|\b(?:prior|earlier) (?:studies|study|work|research)\b|"
                    r"\b(?:has|have) been (?:widely |successfully |extensively )?(?:used|applied|employed|adopted|shown|proposed|reported)\b|"
                    r"\b(?:proposed|introduced|developed) by\b|\bin (?:their|his|her) (?:study|work)\b|\bthe literature\b|"
                    r"\bis (?:a|an) (?:type|kind|variant|class|form) of\b", re.I)
WEAK = re.compile(r"\[\s*\d+(?:\s*[,–-]\s*\d+)*\s*\]|\([A-Z][A-Za-z-]+(?: et al\.?| and [A-Z][A-Za-z-]+)?,? (?:19|20)\d\d[a-z]?\)|"
                  r"\brecent(?:ly)?\b|\breviews?\b|\bwidely used\b|\bpopular\b|\bsuch as\b|\be\.g\.", re.I)
THIRD = re.compile(r"^\W*[A-Z][a-z]+(?:\s+(?:and|&)\s+[A-Z][a-z]+)?(?:\s+et al\.?)?\s+(?:trained|used|applied|developed|proposed|employed|"
                   r"reported|showed|demonstrated|found|built|implemented|fine-tuned|introduced|presented)\b")
OWNSTUDY = r"\b(?:this|the present|the current) (?:study|work|paper|analysis)\b"
CMP = re.compile(r"\bcompared? (?:with|to|against)\b|\bcomparison\b|\boutperform\w*\b|\bbenchmark\w*\b|\bbaselines?\b|\bunlike\b|"
                 r"\bin contrast\b|\bthan\b|\bversus\b|\bvs\.?", re.I)
BR = {}
for f, T in TOKEN.items():
    BR[f] = {"B1": re.compile(rf"\b(?:we|our|us)\b{W}{{0,80}}?\b(?:{V})\b{W}{{0,120}}?{T}", re.I),
             "B2": re.compile(rf"{T}{W}{{0,60}}?\b(?:was|were|is|are|has been|have been|had been)\s+(?:\w+ly\s+)?(?:{P})\b", re.I),
             "B3": re.compile(rf"\b(?:using|with|via|through|by|based on)\s+(?:the\s+|a\s+|an\s+)?(?:pre-?trained\s+|fine-?tuned\s+|open-?source\s+)?{T}", re.I),
             "B4": re.compile(rf"\bour\s+(?:[\w-]+\s+){{0,2}}?{T}", re.I),
             "B5": re.compile(rf"{T}(?:-based)?\s+(?:predictions|predicted structures|structures|models|outputs|responses|answers|embeddings)\s+(?:were|was|of|for)\b", re.I)}
    BR[f]["OWN"] = re.compile(rf"{OWNSTUDY}{W}{{0,120}}?{T}", re.I)

def classify(txt, f):
    """Return (use, strict, branches) for one sentence and family."""
    if "\\documentclass" in txt: txt = txt.split("\\documentclass")[0]
    strong, weak, third = bool(STRONG.search(txt)), bool(WEAK.search(txt)), bool(THIRD.search(txt))
    hits = []
    for b in ["B1", "B2", "B3", "B4", "B5"]:
        for m in BR[f][b].finditer(txt):
            if NEG.search(txt[max(0, m.start() - 20):m.end()]): continue
            if strong: continue
            if b in ("B2", "B3", "B5") and (weak or third): continue
            hits.append(b); break
    use = bool(hits)
    strict = use and (("B1" in hits) or ("B4" in hits) or bool(BR[f]["OWN"].search(txt)))
    return use, strict, hits

TESTS = [("We did not use XGBoost.", "XGBoost", False, False), ("Smith trained the model using XGBoost.", "XGBoost", False, False),
         ("We used XGBoost to analyze recent measurements.", "XGBoost", True, True),
         ("We used XGBoost [12] to classify the samples.", "XGBoost", True, True),
         ("Our U-Net was trained on these images.", "U-Net", True, True),
         ("U-Net has been widely used for segmentation.", "U-Net", False, False),
         ("Structures were predicted using AlphaFold2.", "AlphaFold", True, False),
         ("ResNet-50 was fine-tuned on the training set.", "ResNet", True, False),
         ("LSTM is a type of recurrent neural network.", "LSTM", False, False)]
for s_, f_, u_, st_ in TESTS:
    u, st, _ = classify(s_, f_)
    assert (u, st) == (u_, st_), (s_, u, st)

if __name__ == "__main__":
    SRC, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
    SEC_USE = {"abstract", "methods", "results"}; SEC_CMP = {"methods", "results"}
    art_use, art_strict, art_cmp, art_any = (collections.defaultdict(set) for _ in range(4))
    cnt = collections.Counter(); brc = collections.Counter(); ex = []; ok_pubs = []
    for line in gzip.open(SRC, "rt"):
        r = json.loads(line)
        if not r["ok"]: continue
        i = r["pub_idx"]; ok_pubs.append(i)
        for s in r["sents"]:
            f = s["fam"]; art_any[i].add(f); cnt[("sent", f)] += 1
            if s["kind"] != "para" or s["sec"] not in SEC_USE: continue
            use, strict, hits = classify(s["s"], f)
            if use:
                art_use[i].add(f); cnt[("use_sent", f)] += 1
                for b in hits: brc[(f, b)] += 1
                if strict: art_strict[i].add(f)
                if cnt[("use_sent", f)] % 50 == 1: ex.append([f, "use", "+".join(hits), s["sec"], s["s"][:400]])
            elif s["sec"] in SEC_CMP and CMP.search(s["s"]):
                art_cmp[i].add(f); cnt[("cmp_sent", f)] += 1
                if cnt[("cmp_sent", f)] % 50 == 1: ex.append([f, "comparison", "", s["sec"], s["s"][:400]])
    rows, A = [], {k: ([], []) for k in ["use", "strict", "cmp"]}
    for g, f in enumerate(FAMS):
        arts = [i for i, fs in art_any.items() if f in fs]
        use = [i for i in arts if f in art_use[i]]; st = [i for i in arts if f in art_strict[i]]
        cm = [i for i in arts if f in art_cmp[i] and f not in art_use[i]]
        for k, lst in [("use", use), ("strict", st), ("cmp", cm)]: A[k][0].extend(lst); A[k][1].extend([g] * len(lst))
        rows.append([f, len(arts), len(use), len(st), len(cm), len(arts) - len(use) - len(cm), round(len(use) / max(len(arts), 1), 3),
                     cnt[("sent", f)], cnt[("use_sent", f)], cnt[("cmp_sent", f)]])
    pd.DataFrame(rows, columns=["family", "articles_mentioning", "articles_use", "articles_use_strict", "articles_comparison_only",
                                "articles_passing_only", "share_use", "sentences", "use_sentences", "comparison_sentences"]).to_csv(f"{OUT}/use_classifier_summary.csv", index=False)
    pd.DataFrame([[f, b, brc[(f, b)]] for f in FAMS for b in ["B1", "B2", "B3", "B4", "B5"]], columns=["family", "branch", "use_sentences_matching"]).to_csv(f"{OUT}/use_classifier_branches.csv", index=False)
    pd.DataFrame(ex, columns=["family", "class", "branches", "section", "sentence"]).to_csv(f"{OUT}/use_classifier_examples.csv", index=False)
    np.savez_compressed(f"{OUT}/aan_use.npz", **{f"{k}_pub": np.array(v[0], np.int32) for k, v in A.items()},
                        **{f"{k}_fam": np.array(v[1], np.int8) for k, v in A.items()}, covered=np.array(sorted(set(ok_pubs)), np.int32))
    print(pd.read_csv(f"{OUT}/use_classifier_summary.csv").to_string())
