"""Simulated tests for 10_untreated_time_classifier.py. Usage: python -I test_10_classifier.py <10 script> <out dir>"""
import contextlib, importlib.util, io, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

script, out = Path(sys.argv[1]), Path(sys.argv[2])
spec = importlib.util.spec_from_file_location("m10", script); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

def simulate(seed, shared=0.0, per_line=0.0, coverage_drop=0.0, P=400, n_lines=18):
    rng = np.random.default_rng(seed)
    sd = rng.uniform(0.4, 1.0, P); dshared = rng.normal(0, 1, P)
    rows, L = [], []
    for li in range(n_lines):
        base = rng.normal(20, 2, P); dline = rng.normal(0, 1, P)
        for mach in (["WAE"] if li % 3 else ["WAE", "WAF"]):
            for t in (6, 24, 48):
                k = {6: -1, 24: 0, 48: 1}[t]
                for r in range(rng.integers(2, 5)):
                    x = base + k * (shared * dshared + per_line * dline) + rng.normal(0, sd) + rng.normal(0, 0.3)  # + sample offset
                    miss = 0.15 + (coverage_drop if t == 48 else 0)
                    x[rng.random(P) < miss] = np.nan
                    L.append(x); rows.append(dict(cell_line=f"L{li:02d}", machine=mach, control_batch="single", time_h=t))
    return pd.DataFrame(rows), np.array(L), np.array([f"p{i}" for i in range(P)])

def run(tag, n_perm=10, **kw):
    meta, L, prot = simulate(1, **kw)
    m.load = lambda c, w: (meta, L, prot)
    sys.argv = ["10", "--converted", str(out / "c"), "--work-dir", str(out / "w"), "--out-dir", str(out / tag), "--n-perm", str(n_perm)]
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        m.main()
    s = json.loads((out / tag / "summary.json").read_text())
    print(f"{tag:28s} acc {s['balanced_accuracy_lolo']:.3f}  null mean {s['null_shuffle_within_block']['mean']:.3f} q95 {s['null_shuffle_within_block']['q95']:.3f} p {s['null_shuffle_within_block']['p']:.3f}  technical {s['technical_only_balanced_accuracy']:.3f}  ({time.time()-t0:.0f}s)")
    return s

ok = True
s = run("A_no_time_effect");            ok &= s["balanced_accuracy_lolo"] < 0.45 and s["null_shuffle_within_block"]["p"] > 0.05
s = run("B1_shared_small", n_perm=50, shared=0.15); ok &= s["balanced_accuracy_lolo"] > s["null_shuffle_within_block"]["q95"] and s["null_shuffle_within_block"]["p"] < 0.05
s = run("B2_shared_larger", shared=0.3); ok &= s["balanced_accuracy_lolo"] > 0.7
s = run("C_line_specific_only", per_line=0.3); ok &= s["balanced_accuracy_lolo"] < 0.45
s = run("D_coverage_drop_at_48h", coverage_drop=0.15); ok &= s["technical_only_balanced_accuracy"] > 0.45
print("ALL AS EXPECTED" if ok else "SOME UNEXPECTED")
