import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time

ap = argparse.ArgumentParser()
ap.add_argument("--work", default="repro_run")
ap.add_argument("--raw", default="data", help="folder holding prices.csv and pair.txt")
args = ap.parse_args()

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
work = os.path.abspath(args.work)
os.makedirs(os.path.join(work, "data"), exist_ok=True)
os.makedirs(os.path.join(work, "results"), exist_ok=True)
for f in ("prices.csv", "pair.txt"):
    shutil.copy(os.path.join(root, args.raw, f), os.path.join(work, "data", f))

s = lambda n: os.path.join(root, "scripts", n)
steps = [
    [("fit_drift", [s("10_fit_drift.py")]), ("kalman_signal", [s("17_kalman_signal.py")]), ("gpi_pinn_lq", [s("03_gpi_pinn_lq.py")])],
    [("drift_kalman", [s("18_drift_kalman.py")])],
    [
        ("train_nodrift_s0", [s("11_train_liquidation.py"), "nodrift", "20", "0", "nodrift"], [s("11_train_liquidation.py"), "nodrift", "20", "0", "nodrift"]),
        ("train_nodrift_s1", [s("11_train_liquidation.py"), "nodrift", "40", "1", "nodrift_s1"]),
    ],
    [("refine_drift", [s("21_refine_policy.py")])],
    [("refine_control", [s("22_refine_control.py")])],
    [("backtest", [s("23_backtest_refined.py")])],
    [("impact", [s("24_impact_sensitivity.py")])],
]

env = dict(os.environ, PYTHONUNBUFFERED="1")
timings = {}
t_all = time.time()
for group in steps:
    procs = []
    for name, *cmds in group:
        log = open(os.path.join(work, "results", f"{name}.log"), "w")
        def chain(cmds=cmds, log=log):
            for c in cmds:
                subprocess.run([sys.executable, "-u", *c], cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        procs.append((name, time.time(), chain))
    errs = {}
    def runner(name, fn):
        try:
            fn()
        except subprocess.CalledProcessError as e:
            errs[name] = e.returncode
    ths = []
    for name, t0, fn in procs:
        th = threading.Thread(target=runner, args=(name, fn))
        th.start()
        ths.append((name, t0, th))
    for name, t0, th in ths:
        th.join()
        timings[name] = round(time.time() - t0, 1)
        print(f"{name}: {timings[name]}s", flush=True)
    if errs:
        print("FAILED", errs, flush=True)
        sys.exit(1)

timings["total"] = round(time.time() - t_all, 1)
with open(os.path.join(work, "results", "reproduce_timings.json"), "w") as f:
    json.dump(timings, f, indent=1)
print(f"DONE:reproduce total {timings['total']}s")
