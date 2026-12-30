import dimcli, json, time, datetime as dt, csv
from pathlib import Path
dimcli.login()
dsl = dimcli.Dsl(verbose=False)
WD = Path(__file__).resolve().parents[1]
RAW = WD / "data" / "raw"; RAW.mkdir(parents=True, exist_ok=True)
MAN = WD / "data" / "harvest_manifest.csv"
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
BASE = ('type="article" and category_for_2020 is not empty and '
        'not category_for_2020.name="46 Information and Computing Sciences"')
FIELDS = "id+doi+date+year+journal+category_for_2020+authors+research_orgs+funders+times_cited"
CAP = 45000

def q(s):
    err = None
    for k in range(6):
        try:
            r = dsl.query(s)
            if r.errors_string:
                err = r.errors_string
                if "Semantic" in err: return None, err
                time.sleep(5 * (k + 1)); continue
            time.sleep(1.0)
            return r, None
        except Exception as e:
            err = str(e); time.sleep(10 * (k + 1))
    return None, err

def base_q(term, d0, d1):
    return (f'search publications in full_data for "{term}" where {BASE} '
            f'and date>="{d0}" and date<="{d1}"')

def count(term, d0, d1):
    r, e = q(base_q(term, d0, d1) + " return publications[id] limit 1")
    if e: raise RuntimeError(e)
    return r.count_total

def log(row):
    new = not MAN.exists()
    with open(MAN, "a", newline="") as f:
        w = csv.writer(f)
        if new: w.writerow(["family", "d0", "d1", "expected", "retrieved", "error"])
        w.writerow(row)

def harvest(fam, term, d0, d1):
    out = RAW / fam / f"{d0}_{d1}.jsonl"
    if out.exists(): return
    n = count(term, d0, d1)
    if n == 0:
        out.parent.mkdir(parents=True, exist_ok=True); out.write_text(""); log([fam, d0, d1, 0, 0, ""]); return
    if n > CAP and d1 > d0:
        mid = d0 + (d1 - d0) // 2
        harvest(fam, term, d0, mid); harvest(fam, term, mid + dt.timedelta(days=1), d1); return
    rows, skip, lim, err = [], 0, 200, ""
    while skip < n:
        r, e = q(base_q(term, d0, d1) + f" return publications[{FIELDS}] limit {lim} skip {skip}")
        if e:
            if lim > 25: lim //= 2; continue
            err = e[:200]; break
        pubs = r.json.get("publications", [])
        if not pubs: break
        rows += pubs; skip += len(pubs)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    with open(tmp, "w") as f:
        for p in rows: f.write(json.dumps(p) + "\n")
    tmp.rename(out)
    log([fam, d0, d1, n, len(rows), err])
    print(f"{fam} {d0}..{d1}: {len(rows)}/{n}", flush=True)

for fam, terms in FAM.items():
    term = " OR ".join(f'\\"{t}\\"' for t in terms)
    for y in range(2012, 2026):
        harvest(fam, term, dt.date(y, 1, 1), dt.date(y, 12, 31))
    print("DONE", fam, flush=True)

# summary
summ, pubs_all, res_all = [], set(), set()
for fam in FAM:
    by_year, res, n_auth, n_auth_id = {}, set(), 0, 0
    for fp in sorted((RAW / fam).glob("*.jsonl")):
        for line in open(fp):
            p = json.loads(line); y = p.get("year")
            by_year[y] = by_year.get(y, 0) + 1; pubs_all.add(p["id"])
            for a in p.get("authors") or []:
                n_auth += 1
                if a.get("researcher_id"):
                    n_auth_id += 1; res.add(a["researcher_id"])
    res_all |= res
    for y, c in sorted(by_year.items(), key=lambda t: (t[0] is None, t[0])):
        summ.append([fam, y, c])
    summ.append([fam, "researchers", len(res)])
    summ.append([fam, "author_share_with_id", round(n_auth_id / max(n_auth, 1), 3)])
summ.append(["ALL", "distinct_publications", len(pubs_all)])
summ.append(["ALL", "distinct_researchers", len(res_all)])
with open(WD / "data" / "corpus_summary.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["family", "key", "value"]); w.writerows(summ)
print("distinct publications:", len(pubs_all), "| distinct researchers:", len(res_all))
