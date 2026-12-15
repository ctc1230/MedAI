"""Step 0: convert the Excel files once into fast formats (.npz matrices + .csv metadata).

Run this where openpyxl is installed (your PC's Anaconda has it; cool30's proteintalks310 env
does not). Reading the 334 MB PTDS matrix takes roughly 30-40 minutes. It only reads the Excel
files; it never changes them.

    python 00_convert_excel.py --data_dir "C:/tsinghua/research/dataset" --out_dir converted

Then copy the out_dir folder to cool30.

Outputs (in --out_dir):
    ptds_meta.csv        01_sample_info.xlsx, all columns as text
    ptds_matrix.npz      X (samples x proteins, float32, NaN = missing), sample_ids, protein_keys
    mtptds_meta.csv      Table S2 A_Metadata, row order kept (Sample_IDs repeat for techreps)
    mtptds_matrix.npz    Table S2 B_Protein_Matrix, same row order as mtptds_meta.csv
    efficacy.csv         Table S1 C_Efficacy
Protein keys are "UNIPROT_GENE" in both datasets so they can be joined.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from openpyxl import load_workbook


def to_float(v):
    if v is None:
        return np.nan
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    if s == "":
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def to_str(v):
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return str(v).strip()


def read_sheet_as_text(path, sheet=None):
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb[sheet] if sheet else wb.worksheets[0]
    rows = ws.iter_rows(values_only=True)
    header = [to_str(h) for h in next(rows)]
    data = [[to_str(v) for v in r] for r in rows if r is not None and any(v is not None for v in r)]
    wb.close()
    return pd.DataFrame(data, columns=header)


def convert_ptds_matrix(path, out_path):
    """PTDS: proteins are rows, samples are columns; values are text."""
    t0 = time.time()
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb.worksheets[0]
    rows = ws.iter_rows(values_only=True)
    header = [to_str(h) for h in next(rows)]
    assert header[0] == "uniprotID" and header[1] == "geneName", header[:2]
    sample_ids = header[2:]
    keys, cols = [], []
    for i, r in enumerate(rows):
        if r is None or r[0] is None:
            continue
        keys.append(f"{to_str(r[0])}_{to_str(r[1])}")
        cols.append(np.array([to_float(v) for v in r[2:2 + len(sample_ids)]], dtype=np.float32))
        if (i + 1) % 250 == 0:
            print(f"  PTDS matrix: {i + 1} proteins read ({time.time() - t0:.0f}s)", flush=True)
    wb.close()
    X = np.stack(cols, axis=1)  # samples x proteins
    # The matrix has one duplicated sample column: keep the first copy.
    sid = np.array(sample_ids)
    _, first = np.unique(sid, return_index=True)
    first = np.sort(first)
    if len(first) < len(sid):
        dup = sorted(set(sid[np.setdiff1d(np.arange(len(sid)), first)]))
        print(f"  duplicated sample column(s) {dup}: keeping the first copy, dropping {len(sid) - len(first)}")
    np.savez_compressed(out_path, X=X[first], sample_ids=sid[first], protein_keys=np.array(keys))
    print(f"  saved {out_path}: {X[first].shape} in {time.time() - t0:.0f}s")


def convert_mtptds(path, out_dir):
    meta = read_sheet_as_text(path, "A_Metadata")
    meta.to_csv(os.path.join(out_dir, "mtptds_meta.csv"), index=False)
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb["B_Protein_Matrix"]
    rows = ws.iter_rows(values_only=True)
    header = [to_str(h) for h in next(rows)]
    keys = header[1:]
    sids, X = [], []
    for r in rows:
        if r is None or r[0] is None:
            continue
        sids.append(to_str(r[0]))
        X.append(np.array([to_float(v) for v in r[1:1 + len(keys)]], dtype=np.float32))
    wb.close()
    X = np.stack(X)
    sids = np.array(sids)
    if len(sids) != len(meta) or not np.array_equal(sids, meta["Sample_ID"].values):
        raise SystemExit("mtPTDS: B_Protein_Matrix rows do not match A_Metadata rows in order; stopping. "
                         "Rows are matched by position because technical replicates reuse Sample_IDs.")
    np.savez_compressed(os.path.join(out_dir, "mtptds_matrix.npz"), X=X, sample_ids=sids,
                        protein_keys=np.array(keys))
    print(f"  saved mtPTDS: meta {meta.shape}, matrix {X.shape}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="folder holding 01_sample_info.xlsx etc.")
    ap.add_argument("--supp_dir", default=None, help="default: <data_dir>/ptv_1_supplementary")
    ap.add_argument("--s1_path", default=None, help="path to TableS1_drug_cell_0702.xlsx if it is not in supp_dir")
    ap.add_argument("--out_dir", default="converted")
    ap.add_argument("--skip_ptds_matrix", action="store_true", help="skip the slow 334 MB file")
    a = ap.parse_args()
    supp = a.supp_dir or os.path.join(a.data_dir, "ptv_1_supplementary")
    os.makedirs(a.out_dir, exist_ok=True)

    print("PTDS sample info ...")
    read_sheet_as_text(os.path.join(a.data_dir, "01_sample_info.xlsx")).to_csv(
        os.path.join(a.out_dir, "ptds_meta.csv"), index=False)
    print("mtPTDS (Table S2) ...")
    convert_mtptds(os.path.join(supp, "TableS2_mtPTDS_260702-1630.xlsx"), a.out_dir)
    print("Efficacy labels (Table S1 C) ...")
    read_sheet_as_text(a.s1_path or os.path.join(supp, "TableS1_drug_cell_0702.xlsx"), "C_Efficacy").to_csv(
        os.path.join(a.out_dir, "efficacy.csv"), index=False)
    if not a.skip_ptds_matrix:
        print("PTDS protein matrix (slow) ...")
        convert_ptds_matrix(os.path.join(a.data_dir, "02_protein_intensity_matrix.xlsx"),
                            os.path.join(a.out_dir, "ptds_matrix.npz"))
    print("done")


if __name__ == "__main__":
    main()
