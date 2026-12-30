import dimcli, json, time, gzip, csv, datetime as dt, urllib.request, urllib.parse
from pathlib import Path
import numpy as np
WD = Path(__file__).resolve().parents[1]
RAW, UP, PART = WD/"data"/"raw", WD/"data"/"upload", WD/"data"/"valid_parts"
PART.mkdir(parents=True, exist_ok=True)
FAM = {
 "LSTM": ["LSTM", "long short-term memory"],
 "GPT": ["ChatGPT", "GPT-3", "GPT-3.5", "GPT-4"],
 "XGBoost": ["XGBoost"],
 "ResNet": ["ResNet"],
 "U-Net": ["U-Net"],
 "AlphaFold": ["AlphaFold", "AlphaFold2"],
 "VGG": ["VGG16", "VGG19", "VGGNet"],
 "ViT": ["vision transformer"],
}
NAMES = list(FAM)
# corpus id and DOI -> pub_idx
pos = {}
with gzip.open(WD/"data"/"pub_index.csv.gz", "rt") as f:
    r = csv.reader(f); next(r)
    for idx, pid in r: pos[pid] = int(idx)
doi2idx = {}
for fp in RAW.glob("*/*.jsonl"):
    for line in open(fp):
        p = json.loads(line)
        if p.get("doi") and p["id"] in pos: doi2idx[p["doi"].lower()] = pos[p["id"]]
print("corpus DOIs:", len(doi2idx), flush=True)

# A. Dimensions: model named in title or abstract (same filters as the corpus)
dimcli.login(); dsl = dimcli.Dsl(verbose=False)
BASE = ('type="article" and category_for_2020 is not empty and '
        'not category_for_2020.name="46 Information and Computing Sciences"')
def q(s):
    for k in range(5):
        try:
            r = dsl.query(s)
            if not r.errors_string: time.sleep(0.8); return r
        except Exception: pass
        time.sleep(10 * (k + 1))
    return None
for g, (fam, terms) in enumerate(FAM.items()):
    out = PART/f"abs_{fam}.npy"
    if out.exists(): continue
    term = " OR ".join(f'\\"{t}\\"' for t in terms); idx = []
    for y in range(2012, 2026):
        base = f'search publications in title_abstract_only for "{term}" where {BASE} and year={y}'
        r = q(base + " return publications[id] limit 1"); n = r.count_total if r else 0; skip = 0
        while skip < n:
            r = q(base + f" return publications[id] limit 1000 skip {skip}")
            if r is None: break
            pubs = r.json.get("publications", [])
            if not pubs: break
            idx += [pos[p["id"]] for p in pubs if p["id"] in pos]; skip += len(pubs)
    np.save(out, np.array(idx, np.int32)); print("abstract", fam, len(idx), flush=True)

# B. Europe PMC: open-access full texts naming the model anywhere, and in the Methods section
def epmc(query):
    dois, cursor = [], "*"
    while True:
        url = ("https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode(
            {"query": query, "resultType": "lite", "format": "json", "pageSize": 1000, "cursorMark": cursor}))
        for k in range(5):
            try:
                with urllib.request.urlopen(url, timeout=60) as resp: js = json.load(resp); break
            except Exception: time.sleep(10 * (k + 1))
        else: break
        res = js.get("resultList", {}).get("result", [])
        dois += [x["doi"].lower() for x in res if x.get("doi")]
        nxt = js.get("nextCursorMark")
        if not res or not nxt or nxt == cursor: break
        cursor = nxt; time.sleep(0.3)
    return dois
for fam, terms in FAM.items():
    for kind in ["ft", "meth"]:
        out = PART/f"{kind}_{fam}.npy"
        if out.exists(): continue
        if kind == "ft":
            qq = "(" + " OR ".join(f'"{t}"' for t in terms) + ") AND OPEN_ACCESS:y AND HAS_FT:y AND PUB_YEAR:[2012 TO 2025]"
        else:
            qq = "(" + " OR ".join(f'METHODS:"{t}"' for t in terms) + ") AND PUB_YEAR:[2012 TO 2025]"
        d = epmc(qq); idx = sorted({doi2idx[x] for x in d if x in doi2idx})
        np.save(out, np.array(idx, np.int32)); print(kind, fam, "hits", len(d), "in corpus", len(idx), flush=True)

arrs = {}
for kind in ["abs", "ft", "meth"]:
    P, G = [], []
    for g, fam in enumerate(NAMES):
        a = np.load(PART/f"{kind}_{fam}.npy"); P.append(a); G.append(np.full(len(a), g, np.int8))
    arrs[f"{kind}_pub"] = np.concatenate(P); arrs[f"{kind}_fam"] = np.concatenate(G)
np.savez_compressed(UP/"aan_validation.npz", **arrs)
print("DONE", {k: len(v) for k, v in arrs.items() if k.endswith("_pub")})
