"""Open-access full texts (Europe PMC / PubMed Central) of corpus articles: every sentence that names one of the eight model families,
with the section it sits in. Output: data/upload/aan_sentences.jsonl.gz (one JSON record per sentence)."""
import json, gzip, csv, re, time, urllib.request, urllib.parse, xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
WD = Path(__file__).resolve().parents[1]
RAW, UP, PART = WD/"data"/"raw", WD/"data"/"upload", WD/"data"/"sent_parts"
PART.mkdir(parents=True, exist_ok=True)
FAM = {"LSTM": ["LSTM", "long short-term memory"], "GPT": ["ChatGPT", "GPT-3", "GPT-3.5", "GPT-4"], "XGBoost": ["XGBoost"],
       "ResNet": ["ResNet"], "U-Net": ["U-Net"], "AlphaFold": ["AlphaFold", "AlphaFold2"], "VGG": ["VGG16", "VGG19", "VGGNet"],
       "ViT": ["vision transformer"]}
PAT = {f: re.compile(r"(?<![A-Za-z0-9])(" + "|".join(re.escape(t) for t in ts) + r")", re.I) for f, ts in FAM.items()}
pos = {}
with gzip.open(WD/"data"/"pub_index.csv.gz", "rt") as f:
    r = csv.reader(f); next(r)
    for idx, pid in r: pos[pid] = int(idx)
doi2idx = {}
for fp in RAW.glob("*/*.jsonl"):
    for line in open(fp):
        p = json.loads(line)
        if p.get("doi") and p["id"] in pos: doi2idx[p["doi"].lower()] = pos[p["id"]]
def get(url, tries=5):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as resp: return resp.read()
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
            time.sleep(5 * (k + 1))
        except Exception: time.sleep(5 * (k + 1))
    return None
# 1. PMCIDs of open-access full texts naming any family, matched to the corpus by DOI
MAP = WD/"data"/"epmc_pmcid_map.csv"
if not MAP.exists():
    pairs = {}
    for fam, terms in FAM.items():
        qq = "(" + " OR ".join(f'"{t}"' for t in terms) + ") AND OPEN_ACCESS:y AND HAS_FT:y AND PUB_YEAR:[2012 TO 2025]"
        cursor = "*"
        while True:
            u = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode(
                {"query": qq, "resultType": "lite", "format": "json", "pageSize": 1000, "cursorMark": cursor})
            b = get(u)
            if b is None: break
            js = json.loads(b); res = js.get("resultList", {}).get("result", [])
            for x in res:
                d, pm = (x.get("doi") or "").lower(), x.get("pmcid")
                if d in doi2idx and pm: pairs[pm] = doi2idx[d]
            nxt = js.get("nextCursorMark")
            if not res or not nxt or nxt == cursor: break
            cursor = nxt; time.sleep(0.2)
        print("map", fam, len(pairs), flush=True)
    with open(MAP, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["pmcid", "pub_idx"]); w.writerows(pairs.items())
todo = [(r["pmcid"], int(r["pub_idx"])) for r in csv.DictReader(open(MAP))]
print("articles with open-access full text:", len(todo), flush=True)
# 2. full-text XML -> sentences naming a family, with section labels
def label(title, sectype):
    t = (sectype + " " + title).lower()
    for lab, keys in [("methods", ["method", "material", "experiment", "procedure", "implementation", "model", "data", "training", "analysis"]),
                      ("results", ["result", "finding", "performance", "evaluation"]), ("introduction", ["intro", "background", "related"]),
                      ("discussion", ["discussion", "conclusion", "limitation", "summary"])]:
        if any(k in t for k in keys): return lab
    return "other"
SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")
def text(el): return re.sub(r"\s+", " ", "".join(el.itertext())).strip()
def walk(el, sec_lab, out, title_path):
    tag = el.tag.split("}")[-1]
    if tag == "sec":
        t = el.find("title"); tt = text(t) if t is not None else ""
        sec_lab = label(tt, el.get("sec-type", "")) if sec_lab in (None, "other") else sec_lab
        title_path = (title_path + " / " + tt)[-200:]
    if tag in ("ref-list", "back"): return
    if tag in ("p", "caption", "td", "th", "title") and tag != "sec":
        s = text(el)
        kind = "caption" if tag == "caption" else ("table" if tag in ("td", "th") else ("title" if tag == "title" else "para"))
        for sent in SPLIT.split(s):
            for fam, pat in PAT.items():
                if pat.search(sent): out.append({"sec": sec_lab or "other", "kind": kind, "sec_title": title_path, "fam": fam, "s": sent[:1500]})
        return
    for ch in el: walk(ch, sec_lab, out, title_path)
NCBI = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?"
def batch(items):
    """JATS full texts from PubMed Central (the same open-access articles Europe PMC mirrors), 50 per request."""
    want = {pm: idx for pm, idx in items}
    b = get(NCBI + urllib.parse.urlencode({"db": "pmc", "id": ",".join(pm[3:] for pm in want), "tool": "AIAdoptionNetworks",
                                            "email": "Moses.Boudourides@northwestern.edu"}))
    recs, got = [], set()
    if b is not None:
        try: root = ET.fromstring(b)
        except Exception: root = None
        if root is not None:
            for art in root.iter("article"):
                pm = None
                for aid in art.iter("article-id"):
                    if aid.get("pub-id-type") in ("pmc", "pmcid", "pmcaid"):
                        v = (aid.text or "").strip(); pm = v if v.startswith("PMC") else "PMC" + v
                        if pm in want: break
                if pm not in want or pm in got: continue
                out = []
                for part, lab in [("abstract", "abstract"), ("body", None)]:
                    for el in art.iter(part): walk(el, lab, out, "")
                recs.append({"pmcid": pm, "pub_idx": want[pm], "ok": True, "sents": out}); got.add(pm)
    recs += [{"pmcid": pm, "pub_idx": idx, "ok": False, "sents": []} for pm, idx in want.items() if pm not in got]
    time.sleep(0.4)
    return recs
CH = 2000
for c0 in range(0, len(todo), CH):
    out = PART/f"part_{c0:06d}.jsonl.gz"
    if out.exists(): continue
    chunk = todo[c0:c0+CH]; groups = [chunk[i:i+50] for i in range(0, len(chunk), 50)]
    with ThreadPoolExecutor(max_workers=2) as ex: recs = [r for g in ex.map(batch, groups) for r in g]
    tmp = out.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as f:
        for r in recs: f.write(json.dumps(r) + "\n")
    tmp.rename(out)
    print(f"articles {min(c0+CH, len(todo))}/{len(todo)}  full text found: {sum(r['ok'] for r in recs)}/{len(recs)}", flush=True)
with gzip.open(UP/"aan_sentences.jsonl.gz", "wt") as f:
    n = 0
    for fp in sorted(PART.glob("part_*.jsonl.gz")):
        for line in gzip.open(fp, "rt"): f.write(line); n += 1
print("DONE articles:", n, "| file:", round((UP/"aan_sentences.jsonl.gz").stat().st_size/1e6, 1), "MB")
