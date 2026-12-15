"""Make small fake Excel files in the same layout as the real ones, for a smoke test.

    python tests/make_synthetic.py --out fake_data
    python 00_convert_excel.py --data_dir fake_data --out_dir fake_converted
    IN=fake_converted WORK=fake_work bash run_all.sh

The fake proteomes follow a simple drift over time. Numbers from this test
say nothing about the real data.
"""
import argparse
import os

import numpy as np
from openpyxl import Workbook

rng = np.random.default_rng(0)
G_ALL = 400
KEYS = [(f"P{i:05d}", f"G{i}") for i in range(G_ALL)]
LINES = ["BT20", "HCC1806", "HCC1143", "MDA-MB-453"]
MACH = ["D", "WAE", "WAF"]
base_line = {l: rng.normal(0, 1, G_ALL) for l in LINES}
drift_dir = {d: rng.normal(0, 1, G_ALL) for d in range(12)}
abund = rng.normal(12, 2, G_ALL)
combo_shift = rng.normal(0, 1, G_ALL)


def profile(line, drug, t, machine):
    x = abund + base_line[line] * 0.5
    if drug >= 0:
        x = x + drift_dir[drug] * 0.8 * (1 - np.exp(-t / 20.0))
    x = x + {"D": 0.3, "WAE": 0.0, "WAF": -0.3}[machine] + rng.normal(0, 0.3, G_ALL)
    v = 2.0 ** x
    miss = rng.random(G_ALL) < 1 / (1 + np.exp((x - 11) * 1.5))  # low abundance -> missing
    return np.where(miss, np.nan, v)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="fake_data"); a = ap.parse_args()
    supp = os.path.join(a.out, "ptv_1_supplementary"); os.makedirs(supp, exist_ok=True)

    # PTDS
    meta, cols = [], []
    sid = 1000
    for line in LINES:
        for drug in [-1] + list(range(8)):
            for t in (6, 24, 48):
                for rep in (1, 2, 3):
                    m = MACH[rng.integers(3)]
                    s = str(sid) if sid % 2 else f"B{sid}"; sid += 1
                    if drug < 0:
                        meta.append([s, line, "no", "no", "0", None, None, None, t, None, None, m, "single"])
                        # a combo-batch control with a small batch shift
                        s2 = f"C{sid}"; sid += 1
                        meta.append([s2, line, "no", "no", "0", None, None, None, t, None, None, m, "combo"])
                        cols.append((s2, profile(line, -1, t, m) * 2.0 ** (combo_shift * 0.4)))
                    else:
                        meta.append([s, line, f"#{drug}", f"Drug{drug}", "10", None, None, None, t, rep,
                                     "Y" if drug % 3 == 0 else "N", m, "single"])
                    cols.append((s if not s.isdigit() else int(s), profile(line, drug, t, m)))
    wb = Workbook(); ws = wb.active; ws.title = "Sheet 1"
    ws.append(["Sample_ID", "Cell_Line", "Pert_ID1", "Pert_Name1", "Pert_Does1", "Pert_ID2", "Pert_Name2",
               "Pert_Does2", "Pert_Time", "BioRep", "NY_Label", "Machine", "Drug_Type"])
    for r in meta:
        ws.append(r)
    wb.save(os.path.join(a.out, "01_sample_info.xlsx"))
    wb = Workbook(); ws = wb.active; ws.title = "Sheet 1"
    ws.append(["uniprotID", "geneName"] + [c[0] for c in cols])
    for g in range(G_ALL - 20):  # PTDS lacks the last 20 proteins
        ws.append([KEYS[g][0], KEYS[g][1]] + [None if np.isnan(c[1][g]) else f" {c[1][g]:.4f}" for c in cols])
    wb.save(os.path.join(a.out, "02_protein_intensity_matrix.xlsx"))

    # mtPTDS
    wb = Workbook(); wb.active.title = "Legend"
    wm = wb.create_sheet("A_Metadata"); wx = wb.create_sheet("B_Protein_Matrix")
    wm.append(["Sample_ID", "Cell_line", "Cell_plate", "Pert_time(hrs)", "DrugNum", "Drug_ID", "Anchor_ID",
               "Anchor_dose", "Library_ID", "Library_dose", "MS Machine", "Sample_type(Pool/Techrep/Biorep)"])
    keys_mt = KEYS[10:]  # mtPTDS lacks the first 10 proteins
    wx.append(["Sample_ID"] + [f"{u}_{g}" for u, g in keys_mt])
    n = 1
    for line in ["HCC1806", "HCC1143", "MDA-MB-453"]:
        for rep in range(3):
            m = MACH[rng.integers(3)]
            p = profile(line, -1, 0, m)
            wm.append([f"L{n}", line, "p1", 0, "DMSO", "DMSO", None, None, None, None, m, None])
            wx.append([f"L{n}"] + [None if np.isnan(v) else float(v) for v in p[10:]]); n += 1
        for t in (2, 4, 6, 8, 10, 12, 24, 36, 48, 60):
            if line == "HCC1143" and t == 60:
                continue  # like the real data: no blk at 60 h for HCC1143
            m = MACH[rng.integers(3)]
            p = profile(line, -1, t, m)
            wm.append([f"L{n}", line, "p1", t, "blk", "blk", None, None, None, None, m, None])
            wx.append([f"L{n}"] + [None if np.isnan(v) else float(v) for v in p[10:]]); n += 1
        for drug in range(4, 12):
            for t in (2, 4, 6, 8, 10, 12, 24, 36, 48, 60):
                m = MACH[rng.integers(3)]
                p = profile(line, drug, t, m)
                wm.append([f"L{n}", line, "p1", t, "single", f"#{drug}", None, None, None, None, m, None])
                wx.append([f"L{n}"] + [None if np.isnan(v) else float(v) for v in p[10:]])
                if n % 50 == 0:  # a technical replicate reusing the parent ID
                    wm.append([f"L{n}", line, "p1", t, "single", f"#{drug}", None, None, None, None, m, "techrep"])
                    wx.append([f"L{n}"] + [None if np.isnan(v) else float(v) for v in p[10:]])
                n += 1
    wb.save(os.path.join(supp, "TableS2_mtPTDS_260702-1630.xlsx"))

    wb = Workbook(); wb.active.title = "A"; ws = wb.create_sheet("C_Efficacy")
    ws.append(["Cell", "Pert_ID", "Effective"])
    for line in LINES:
        for d in range(12):
            ws.append([line, f"#{d}", "Y" if d % 3 == 0 else "N"])
    wb.save(os.path.join(supp, "TableS1_drug_cell_0702.xlsx"))
    print("fake data written to", a.out)


if __name__ == "__main__":
    main()
