import argparse
import csv
import json
import re
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--claims", default="CLAIMS.csv")
ap.add_argument("--strict", action="store_true")
args = ap.parse_args()


def lookup(path, spec):
    if spec.startswith("re:"):
        text = open(path, encoding="utf-8").read()
        m = re.search(spec[3:], text)
        if not m:
            raise KeyError(f"pattern not found: {spec[3:]}")
        return float(m.group(1)), None
    d = json.load(open(path))
    cur = d["metrics"]
    for k in spec.split("."):
        cur = cur[k]
    return float(cur), d.get("manifest")


bad = 0
rows = list(csv.DictReader(open(args.claims, newline="", encoding="utf-8")))
for r in rows:
    try:
        actual, man = lookup(r["result_file"], r["json_path"])
        tol = float(r["tol"])
        ok = abs(actual - float(r["expected_value"])) <= tol
        why = f"actual={actual:.6g} expected={r['expected_value']} tol={tol:g}"
        if ok and args.strict and man is not None:
            if man["dirty"]:
                ok, why = False, "result produced from a dirty tree"
            elif r["git_sha"] and man["git_sha"] != r["git_sha"]:
                ok, why = False, f"git sha {man['git_sha']} != {r['git_sha']}"
    except Exception as e:
        ok, why = False, f"{type(e).__name__}: {e}"
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {r['claim_id']:28s} {why}")
print(f"{len(rows) - bad}/{len(rows)} claims verified")
sys.exit(1 if bad else 0)
