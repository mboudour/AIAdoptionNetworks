import dimcli, json, time, gzip, csv
from pathlib import Path
import numpy as np
WD = Path(__file__).resolve().parents[1]
PARTS = WD/"data"/"refs_parts"; PARTS.mkdir(parents=True, exist_ok=True)
ids = []
with gzip.open(WD/"data"/"pub_index.csv.gz", "rt") as f:
    r = csv.reader(f); next(r)
    for idx, pid in r: ids.append(pid)
pos = {p: i for i, p in enumerate(ids)}
dimcli.login(); dsl = dimcli.Dsl(verbose=False)
def q(s):
    err = None
    for k in range(5):
        try:
            res = dsl.query(s)
            if res.errors_string:
                err = res.errors_string; time.sleep(5*(k+1)); continue
            time.sleep(0.6); return res, None
        except Exception as e:
            err = str(e); time.sleep(10*(k+1))
    return None, err
CH = 50000
for c0 in range(0, len(ids), CH):
    out = PARTS/f"part_{c0:07d}.npz"
    if out.exists(): continue
    src, dst, nref = [], [], np.zeros(min(CH, len(ids)-c0), np.int32)
    B = 200; i = c0
    while i < min(c0+CH, len(ids)):
        batch = ids[i:i+B]
        res, e = q(f'search publications where id in {json.dumps(batch)} return publications[id+reference_ids] limit {len(batch)}')
        if e:
            if B > 25: B //= 2; continue
            print("FAILED batch at", i, e[:150], flush=True); i += len(batch); continue
        for p in res.json.get("publications", []):
            s = pos[p["id"]]; refs = p.get("reference_ids") or []
            nref[s-c0] = len(refs)
            for rid in refs:
                t = pos.get(rid)
                if t is not None: src.append(s); dst.append(t)
        i += len(batch)
    np.savez_compressed(out, src=np.array(src, np.int32), dst=np.array(dst, np.int32), nref=nref, start=c0)
    print(f"pubs {min(c0+CH,len(ids))}/{len(ids)}  in-corpus citations so far in part: {len(src)}", flush=True)
S, D, N = [], [], np.zeros(len(ids), np.int32)
for fp in sorted(PARTS.glob("part_*.npz")):
    z = np.load(fp); S.append(z["src"]); D.append(z["dst"]); c0 = int(z["start"]); N[c0:c0+len(z["nref"])] = z["nref"]
np.savez_compressed(WD/"data"/"upload"/"aan_refs.npz", cite_src=np.concatenate(S), cite_dst=np.concatenate(D), n_refs=N)
print("DONE  in-corpus citation links:", sum(len(s) for s in S), "| pubs with references:", int((N > 0).sum()))
