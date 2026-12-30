import dimcli, json, time, csv, gzip, datetime as dt
from array import array
from pathlib import Path
import numpy as np
WD = Path(__file__).resolve().parents[1]
RAW, UP = WD/"data"/"raw", WD/"data"/"upload"; UP.mkdir(parents=True, exist_ok=True)
FAMS = ["LSTM","GPT","XGBoost","ResNet","U-Net","AlphaFold","VGG","ViT"]
EPOCH = dt.date(1970,1,1)

# ---------- A. pack corpus ----------
pub_ix, res_ix, org_ix, jr_ix, org_info = {}, {}, {}, {}, {}
P = {k: array("i") for k in ["date","year","fam","for","journal","cites","nauth"]}
A = {k: array("i") for k in ["pub","res","org","pos"]}
def ix(d, k):
    if k not in d: d[k] = len(d)
    return d[k]
for b, fam in enumerate(FAMS):
    for fp in sorted((RAW/fam).glob("*.jsonl")):
        for line in open(fp):
            p = json.loads(line)
            if p["id"] in pub_ix:
                i = pub_ix[p["id"]]; P["fam"][i] |= (1 << b); continue
            i = ix(pub_ix, p["id"])
            y = p.get("year") or 0
            try: d = (dt.date.fromisoformat(p["date"][:10]) - EPOCH).days
            except Exception: d = (dt.date(y, 7, 1) - EPOCH).days if y else -1
            fm = 0
            for c in p.get("category_for_2020") or []:
                t = (c.get("name") or "").split(" ")[0]
                if len(t) == 2 and t.isdigit(): fm |= (1 << (int(t) - 30))
            j = (p.get("journal") or {}).get("id")
            au = p.get("authors") or []
            for k, v in zip(["date","year","fam","for","journal","cites","nauth"],
                            [d, y, 1 << b, fm, ix(jr_ix, j) if j else -1, p.get("times_cited") or 0, len(au)]):
                P[k].append(v)
            for o in p.get("research_orgs") or []:
                if o.get("id"): org_info.setdefault(o["id"], [o.get("name",""), o.get("country_name",""), (o.get("types") or [""])[0]])
            for pos, a in enumerate(au):
                rid = a.get("researcher_id")
                if not rid: continue
                affs = [x for x in a.get("affiliations") or [] if x.get("id")]
                if affs:
                    oid = affs[0]["id"]; org_info.setdefault(oid, [affs[0].get("name",""), affs[0].get("country",""), ""])
                    oi = ix(org_ix, oid)
                else: oi = -1
                for k, v in zip(["pub","res","org","pos"], [i, ix(res_ix, rid), oi, pos]): A[k].append(v)
    print("packed", fam, "pubs so far:", len(pub_ix), flush=True)

np.savez_compressed(UP/"aan_core.npz",
    pub_date=np.array(P["date"], np.int32), pub_year=np.array(P["year"], np.int16),
    pub_fam=np.array(P["fam"], np.uint8), pub_for=np.array(P["for"], np.uint32),
    pub_journal=np.array(P["journal"], np.int32), pub_cites=np.array(P["cites"], np.int32),
    pub_nauth=np.array(P["nauth"], np.int16),
    au_pub=np.array(A["pub"], np.int32), au_res=np.array(A["res"], np.int32),
    au_org=np.array(A["org"], np.int32), au_pos=np.array(A["pos"], np.int16))
with gzip.open(WD/"data"/"pub_index.csv.gz", "wt") as f:
    f.write("pub_idx,pub_id\n"); [f.write(f"{v},{k}\n") for k, v in pub_ix.items()]
with gzip.open(WD/"data"/"researcher_index.csv.gz", "wt") as f:
    f.write("res_idx,researcher_id\n"); [f.write(f"{v},{k}\n") for k, v in res_ix.items()]
json.dump({"families_bits": FAMS, "for_bit": "bit = FoR division code - 30",
           "date": "days since 1970-01-01", "n_pubs": len(pub_ix), "n_researchers": len(res_ix),
           "n_orgs": len(org_ix), "n_authorships": len(A["pub"])}, open(UP/"legend.json", "w"), indent=1)
print("authorships:", len(A["pub"]), "orgs:", len(org_ix), flush=True)

# ---------- B. org metrics 2015-2019 ----------
dimcli.login(); dsl = dimcli.Dsl(verbose=False)
def q(s):
    err = None
    for k in range(5):
        try:
            r = dsl.query(s)
            if r.errors_string:
                err = r.errors_string
                if "Semantic" in err: return None, err
                time.sleep(5*(k+1)); continue
            time.sleep(0.8); return r, None
        except Exception as e:
            err = str(e); time.sleep(10*(k+1))
    return None, err
def facet(src, ids):
    yr = "year in [2015:2019]" if src == "publications" else "start_year in [2015:2019]"
    s = f'search {src} where research_orgs.id in {json.dumps(ids)} and {yr} return research_orgs'
    s += " aggregate funding limit 1000" if src == "grants" else " limit 1000"
    r, e = q(s)
    if e: return None, e
    return {x["id"]: x for x in r.json.get("research_orgs", [])}, None

CACHE = WD/"data"/"org_metrics_cache.csv"
done = set()
if CACHE.exists():
    done = {row["grid_id"] for row in csv.DictReader(open(CACHE))}
new = not CACHE.exists()
cf = open(CACHE, "a", newline=""); cw = csv.writer(cf)
if new: cw.writerow(["grid_id","pubs_2015_2019","grants_2015_2019","funding_2015_2019"])
from collections import Counter
cnt = Counter(A["org"])
todo = sorted([o for o in org_ix if o not in done and cnt[org_ix[o]] >= 5], key=lambda o: -cnt[org_ix[o]])
grants_ok = True
print("orgs to query:", len(todo), flush=True)
for bi in range(0, len(todo), 25):
    batch = todo[bi:bi+25]
    fp, e1 = facet("publications", batch)
    fg, e2 = facet("grants", batch) if grants_ok else (None, None)
    if e2 and "Semantic" in str(e2): grants_ok = False; print("grants facet unavailable:", e2[:150], flush=True)
    for o in batch:
        pc = fp.get(o, {}).get("count") if fp is not None else None
        if fp is not None and o not in fp:
            s1, _ = facet("publications", [o]); pc = (s1 or {}).get(o, {}).get("count", 0)
        gc = fu = ""
        if grants_ok and fg is not None:
            x = fg.get(o)
            if x is None:
                s2, _ = facet("grants", [o]); x = (s2 or {}).get(o, {})
            gc, fu = x.get("count", 0), x.get("funding", 0)
        cw.writerow([o, pc if pc is not None else "", gc, fu])
    cf.flush()
    if (bi // 25) % 40 == 0: print(f"orgs {bi+len(batch)}/{len(todo)}", flush=True)
cf.close()

met = {row["grid_id"]: row for row in csv.DictReader(open(CACHE))}
with gzip.open(UP/"orgs.csv.gz", "wt", newline="") as f:
    w = csv.writer(f)
    w.writerow(["org_idx","grid_id","name","country","type","pubs_2015_2019","grants_2015_2019","funding_2015_2019"])
    for o, i in org_ix.items():
        nm, ct, ty = org_info.get(o, ["","",""]); m = met.get(o, {})
        w.writerow([i, o, nm, ct, ty, m.get("pubs_2015_2019",""), m.get("grants_2015_2019",""), m.get("funding_2015_2019","")])
for fp in sorted(UP.iterdir()): print(fp.name, round(fp.stat().st_size/1e6, 1), "MB")
