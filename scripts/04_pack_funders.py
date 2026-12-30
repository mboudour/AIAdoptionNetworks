import json, gzip, csv
from pathlib import Path
import numpy as np
WD = Path(__file__).resolve().parents[1]
RAW, UP = WD/"data"/"raw", WD/"data"/"upload"
pos = {}
with gzip.open(WD/"data"/"pub_index.csv.gz", "rt") as f:
    r = csv.reader(f); next(r)
    for idx, pid in r: pos[pid] = int(idx)
fix, finfo, P, F, seen = {}, {}, [], [], set()
for fp in sorted(RAW.glob("*/*.jsonl")):
    for line in open(fp):
        p = json.loads(line)
        i = pos.get(p["id"])
        if i is None or i in seen: continue
        seen.add(i)
        for fu in p.get("funders") or []:
            fid = fu.get("id")
            if not fid: continue
            if fid not in fix:
                fix[fid] = len(fix)
                finfo[fid] = [fu.get("name", ""), fu.get("acronym", ""), fu.get("country_name", "")]
            P.append(i); F.append(fix[fid])
np.savez_compressed(UP/"aan_funders.npz", fund_pub=np.array(P, np.int32), fund_id=np.array(F, np.int32))
with gzip.open(UP/"funders.csv.gz", "wt", newline="") as f:
    w = csv.writer(f); w.writerow(["funder_idx", "funder_id", "name", "acronym", "country"])
    for fid, k in fix.items(): w.writerow([k, fid, *finfo[fid]])
print("pubs scanned:", len(seen), "| funded pubs:", len(set(P)), "| funder links:", len(P), "| funders:", len(fix))
