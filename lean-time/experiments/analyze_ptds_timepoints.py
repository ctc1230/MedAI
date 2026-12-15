#!/usr/bin/env python3
"""Compare main PTDS protein abundances across time within treatment conditions."""

import argparse
import csv
import gzip
import itertools
import json
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from array import array
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import stdtr


NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
TIMES = (6, 24, 48)
GROUP_COLUMNS = ["Cell_Line", "Drug_Type", "Pert_ID1", "Pert_Does1", "Pert_ID2", "Pert_Does2"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent.parent
    parser.add_argument("--metadata", type=Path, default=root / "data/01_sample_info.xlsx")
    parser.add_argument("--matrix", type=Path, default=root / "data/02_protein_intensity_matrix.xlsx")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--self-test", action="store_true", help="Run built-in tests instead of analysis")
    parser.add_argument("--cell-line", help="Exact cell-line label; omit to analyze all cell lines")
    parser.add_argument("--drug-type", choices=("single", "combo"))
    parser.add_argument("--drug-id", help="Exact first-drug ID, for example '#10'")
    parser.add_argument("--drug2-id", help="Exact second-drug ID for combinations")
    parser.add_argument("--fdr", type=float, default=0.05)
    parser.add_argument("--min-log2-change", type=float, default=0.0)
    args = parser.parse_args()
    if not args.self_test and args.output_dir is None:
        parser.error("--output-dir is required unless --self-test is used")
    if not 0 < args.fdr <= 1 or args.min_log2_change < 0:
        parser.error("--fdr must be in (0, 1] and --min-log2-change must be nonnegative")
    if args.drug2_id and args.drug_type == "single":
        parser.error("--drug2-id cannot be combined with --drug-type single")
    return args


def select_metadata(path, cell_line=None, drug_type=None, drug_id=None, drug2_id=None):
    data = pd.read_excel(path, dtype={"Sample_ID": str, "Pert_ID1": str, "Pert_ID2": str})
    required = set(GROUP_COLUMNS + ["Sample_ID", "Pert_Time", "BioRep", "Pert_Name1", "Pert_Name2"])
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Metadata missing columns: {sorted(missing)}")
    if data["Sample_ID"].isna().any() or data["Sample_ID"].duplicated().any():
        raise ValueError("Metadata sample IDs must be nonmissing and unique")
    for column in ["Pert_Does1", "Pert_Does2"]:
        data[column] = pd.to_numeric(data[column], errors="raise")
    invalid_type = ~data["Drug_Type"].isin(["single", "combo"])
    if invalid_type.any():
        raise ValueError(f"Unexpected treatment types: {data.loc[invalid_type, 'Drug_Type'].unique()}")
    valid = (
        data["Pert_ID1"].notna()
        & data["Pert_ID1"].ne("no")
        & data["Pert_Does1"].gt(0)
        & ((data["Drug_Type"] == "single") | (data["Pert_ID2"].notna() & data["Pert_Does2"].gt(0)))
    )
    excluded = int((~valid).sum())
    data = data.loc[valid & data["Pert_Time"].isin(TIMES)].copy()
    for column, value in [("Cell_Line", cell_line), ("Drug_Type", drug_type),
                          ("Pert_ID1", drug_id), ("Pert_ID2", drug2_id)]:
        if value is not None:
            data = data[data[column] == value]
    if data.empty:
        raise ValueError("No treatment samples match the requested filters")
    if data["BioRep"].isna().any():
        raise ValueError("Selected treatment samples have missing BioRep labels")
    data = data.fillna({"Pert_ID2": "", "Pert_Does2": 0.0, "Pert_Name2": ""})
    replicate_key = GROUP_COLUMNS + ["Pert_Time", "BioRep"]
    if data.duplicated(replicate_key).any():
        raise ValueError("Repeated biological replicate labels within a condition and time point")
    return data.reset_index(drop=True), excluded


def cell_value(cell):
    kind = cell.get("t", "n")
    if kind == "inlineStr":
        return "inline", "".join(t.text or "" for t in cell.iter(NS + "t"))
    value = cell.find(NS + "v")
    if value is None:
        return "empty", None
    return kind, value.text


def read_shared_strings(archive, wanted):
    if not wanted:
        return {}
    try:
        stream = archive.open("xl/sharedStrings.xml")
    except KeyError as exc:
        raise ValueError("Workbook references missing shared strings") from exc
    found = {}
    with stream:
        events = ET.iterparse(stream, events=("start", "end"))
        _, root = next(events)
        index = 0
        for event, elem in events:
            if event == "end" and elem.tag == NS + "si":
                if index in wanted:
                    found[index] = "".join(t.text or "" for t in elem.iter(NS + "t"))
                    if len(found) == len(wanted):
                        break
                index += 1
                root.clear()
    if len(found) != len(wanted):
        raise ValueError(f"Could not resolve {len(wanted) - len(found)} Excel shared strings")
    return found


def sheet_path(archive):
    workbook = ET.fromstring(archive.read("xl/workbook.xml"))
    sheets = workbook.find(NS + "sheets")
    if sheets is None or len(sheets) != 1:
        raise ValueError("Expected exactly one worksheet in the protein matrix")
    relationship_id = sheets[0].get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
    rels = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
    for rel in rels:
        if rel.get("Id") == relationship_id:
            target = rel.get("Target")
            return target.lstrip("/") if target.startswith("/") else "xl/" + target
    raise ValueError("Worksheet relationship not found")


def column_index(reference):
    match = re.match(r"^([A-Z]+)[0-9]+$", reference or "")
    if not match:
        raise ValueError(f"Invalid Excel cell reference: {reference!r}")
    result = 0
    for char in match.group(1):
        result = result * 26 + ord(char) - ord("A") + 1
    return result - 1


def rows(archive, path):
    with archive.open(path) as stream:
        events = ET.iterparse(stream, events=("start", "end"))
        sheet_data = None
        for event, element in events:
            if event == "start" and element.tag == NS + "sheetData":
                sheet_data = element
            elif event == "end" and element.tag == NS + "row":
                yield element
                sheet_data.clear()


def load_selected_matrix(path, sample_ids):
    """Stream the wide workbook without loading its entire shared-string table."""
    with zipfile.ZipFile(path) as archive:
        sheet = sheet_path(archive)
        row_iterator = rows(archive, sheet)
        header = next(row_iterator, None)
        if header is None:
            raise ValueError("Empty protein matrix")
        header_cells = [(column_index(c.get("r")), *cell_value(c)) for c in header if c.tag == NS + "c"]
        row_iterator.close()
        shared = read_shared_strings(archive, {int(v) for _, t, v in header_cells if t == "s"})
        selected = {sample_id: index for index, sample_id in enumerate(sample_ids)}
        mapping = {}
        seen = set()
        for column, kind, value in header_cells:
            if column < 2 or value is None:
                continue
            name = shared[int(value)] if kind == "s" else value
            if name in selected:
                if selected[name] in seen:
                    raise ValueError(f"Duplicate matrix sample ID: {name}")
                mapping[column] = selected[name]
                seen.add(selected[name])
        if len(mapping) != len(selected):
            found = set(mapping.values())
            missing = [sample_ids[i] for i in range(len(sample_ids)) if i not in found]
            raise ValueError(f"Selected metadata samples absent from matrix: {missing[:10]} (total {len(missing)})")

        protein_rows = []
        reference_rows, reference_columns, reference_ids = array("I"), array("I"), array("I")
        protein_refs = set()
        for row in rows(archive, sheet):
            if int(row.get("r")) == 1:
                continue
            values = np.full(len(sample_ids), np.nan, dtype=np.float64)
            identifiers = [None, None]
            for cell in row:
                if cell.tag != NS + "c":
                    continue
                col = column_index(cell.get("r"))
                if col not in mapping and col >= 2:
                    continue
                kind, value = cell_value(cell)
                if value is None:
                    continue
                if col < 2:
                    identifiers[col] = (kind, value)
                    if kind == "s":
                        protein_refs.add(int(value))
                elif kind == "s":
                    reference_rows.append(len(protein_rows))
                    reference_columns.append(mapping[col])
                    reference_ids.append(int(value))
                elif kind in ("n", "inline", "str"):
                    try:
                        values[mapping[col]] = float(value)
                    except ValueError as exc:
                        raise ValueError(f"Non-numeric intensity at {cell.get('r')}: {value!r}") from exc
                else:
                    raise ValueError(f"Unsupported intensity cell type {kind!r} at {cell.get('r')}")
            if identifiers[0] is None:
                raise ValueError(f"Missing protein ID in row {row.get('r')}")
            protein_rows.append((int(row.get("r")), identifiers, values))
        if not protein_rows:
            raise ValueError("No protein rows in matrix")
        wanted = protein_refs | set(reference_ids)
        shared = read_shared_strings(archive, wanted)
        values = np.stack([r[2] for r in protein_rows])
        for row_index, sample_index, ref in zip(reference_rows, reference_columns, reference_ids):
            text = shared[ref]
            try:
                values[row_index, sample_index] = float(text)
            except ValueError as exc:
                raise ValueError(f"Non-numeric shared-string intensity {text!r}") from exc
        identifiers = []
        for row_number, cells, _ in protein_rows:
            identifiers.append([
                None if cell is None else shared[int(cell[1])] if cell[0] == "s" else cell[1]
                for cell in cells
            ] + [row_number])
    ids = pd.DataFrame(identifiers, columns=["uniprotID", "geneName", "matrix_row"])
    invalid = ~np.isfinite(values) & ~np.isnan(values)
    if invalid.any():
        raise ValueError("Protein matrix contains infinite values")
    return ids, values


def compare(values_a, values_b):
    """Unpaired Welch tests and BH adjustment for one condition and time pair."""
    with np.errstate(divide="ignore", invalid="ignore"):
        n_a = np.isfinite(values_a).sum(axis=1)
        n_b = np.isfinite(values_b).sum(axis=1)
        mean_a = np.nansum(values_a, axis=1) / n_a
        mean_b = np.nansum(values_b, axis=1) / n_b
        var_a = np.nansum((values_a - mean_a[:, None]) ** 2, axis=1) / (n_a - 1)
        var_b = np.nansum((values_b - mean_b[:, None]) ** 2, axis=1) / (n_b - 1)
        se_a, se_b = var_a / n_a, var_b / n_b
        se2 = se_a + se_b
        df = se2 ** 2 / (se_a ** 2 / (n_a - 1) + se_b ** 2 / (n_b - 1))
        statistic = (mean_b - mean_a) / np.sqrt(se2)
        p = 2 * stdtr(df, -np.abs(statistic))
    p[(n_a < 2) | (n_b < 2) | (se2 <= 0) | ~np.isfinite(p)] = np.nan
    q = np.full(p.shape, np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    order = valid[np.argsort(p[valid])]
    if len(order):
        adjusted = p[order] * len(order) / np.arange(1, len(order) + 1)
        q[order] = np.minimum(1, np.minimum.accumulate(adjusted[::-1])[::-1])
    return n_a, n_b, mean_a, mean_b, mean_b - mean_a, p, q


def create_summary_figure(summary, protein_changes=None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    comparisons = [f"{a}–{b} h" for a, b in itertools.combinations(TIMES, 2)]
    labels = [f"{a}-{b}" for a, b in itertools.combinations(TIMES, 2)]
    kinds = [kind for kind in ("single", "combo") if (summary.Drug_Type == kind).any()]
    width = 0.7 / len(kinds)
    maximum = max(1, summary.groupby("comparison")["significant"].sum().max())
    for i, kind in enumerate(kinds):
        subset = summary[summary.Drug_Type == kind]
        offset = (i - (len(kinds) - 1) / 2) * width
        for index, comparison in enumerate(labels):
            part = subset[subset.comparison == comparison]
            if part.empty:
                continue
            tested = int(part["proteins_tested"].sum())
            significant = int(part["significant"].sum())
            axes[0].bar(index + offset, significant, width=width, color=f"C{i}",
                        label=kind if index == 0 else None)
            text = f"{significant:,} / {tested:,}" if tested else "not tested"
            axes[0].annotate(text, (index + offset, significant), xytext=(0, 4),
                             textcoords="offset points", ha="center", fontsize=8)
    axes[0].set_ylim(0, maximum * 1.2)
    axes[0].set_xticks(range(3), comparisons)
    axes[0].set_ylabel("Significant protein–condition tests")
    axes[0].set_title("Significant / tested (not unique proteins)")
    axes[0].legend()
    if protein_changes is not None:
        available = [protein_changes.get(c, np.array([])) for c in labels]
        axes[1].set_ylabel("Protein log2 change (later − earlier)")
        axes[1].set_title("Protein changes within one condition")
    else:
        available = [summary.loc[summary.comparison == c, "median_log2_change"].dropna().to_numpy() for c in labels]
        axes[1].set_ylabel("Median protein log2 change per condition")
        axes[1].set_title("Medians across conditions")
    positions = [i for i, x in enumerate(available) if len(x) >= 2]
    if positions:
        axes[1].boxplot([available[i] for i in positions], positions=positions, showfliers=False)
    for i, values in enumerate(available):
        if len(values) == 1:
            axes[1].scatter(i, values[0], color="C0", zorder=3)
        elif len(values) == 0:
            axes[1].annotate("no data", (i, 0), xytext=(0, 5),
                             textcoords="offset points", ha="center", fontsize=8)
    axes[1].axhline(0, color="grey", linewidth=1)
    axes[1].set_xticks(range(3), [f"{label}\n(n={len(values):,})"
                                  for label, values in zip(comparisons, available)])
    fig.tight_layout()
    return fig


def plot_summary(summary, destination, protein_changes=None):
    fig = create_summary_figure(summary, protein_changes)
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def run(args):
    data, excluded = select_metadata(args.metadata, args.cell_line, args.drug_type, args.drug_id, args.drug2_id)
    print(f"Reading matrix for {len(data)} selected samples; this can take several minutes.", file=sys.stderr)
    proteins, values = load_selected_matrix(args.matrix, data.Sample_ID.tolist())
    nonpositive = int(np.sum(np.isfinite(values) & (values <= 0)))
    with np.errstate(invalid="ignore", divide="ignore"):
        values = np.where(values > 0, np.log2(values), np.nan)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    condition_count = data.groupby(GROUP_COLUMNS, dropna=False).ngroups
    protein_changes = {} if condition_count == 1 else None
    path = args.output_dir / "differential_proteins.csv.gz"
    columns = GROUP_COLUMNS + ["drug_name_1", "drug_name_2", "time_earlier_h", "time_later_h",
                                "uniprotID", "geneName", "matrix_row", "n_earlier", "n_later",
                                "mean_log2_earlier", "mean_log2_later", "log2_change_later_minus_earlier",
                                "p_value", "q_value", "significant"]
    with gzip.open(path, "wt", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for group, frame in data.groupby(GROUP_COLUMNS, sort=True, dropna=False):
            names = [frame.Pert_Name1.iloc[0], frame.Pert_Name2.iloc[0]]
            for earlier, later in itertools.combinations(TIMES, 2):
                a = frame.index[frame.Pert_Time == earlier].to_numpy()
                b = frame.index[frame.Pert_Time == later].to_numpy()
                n_a, n_b, mean_a, mean_b, delta, p, q = compare(values[:, a], values[:, b])
                significant = (q <= args.fdr) & (np.abs(delta) >= args.min_log2_change)
                count_up = int(np.sum(significant & (delta > 0)))
                count_down = int(np.sum(significant & (delta < 0)))
                prefix = list(group) + names + [earlier, later]
                for i, (protein_id, gene, matrix_row) in enumerate(proteins.itertuples(index=False, name=None)):
                    def output(value):
                        return "" if not np.isfinite(value) else value
                    writer.writerow(prefix + [protein_id, gene or "", matrix_row, int(n_a[i]), int(n_b[i]),
                                              output(mean_a[i]), output(mean_b[i]), output(delta[i]),
                                              output(p[i]), output(q[i]), int(significant[i])])
                finite_delta = delta[np.isfinite(delta)]
                if protein_changes is not None:
                    protein_changes[f"{earlier}-{later}"] = finite_delta
                summary_rows.append(dict(zip(GROUP_COLUMNS, group)) | {
                    "drug_name_1": names[0], "drug_name_2": names[1],
                    "comparison": f"{earlier}-{later}", "samples_earlier": len(a), "samples_later": len(b),
                    "proteins_with_both_means": len(finite_delta), "proteins_tested": int(np.isfinite(p).sum()),
                    "significant": int(significant.sum()), "increased": count_up, "decreased": count_down,
                    "median_log2_change": float(np.median(finite_delta)) if len(finite_delta) else np.nan,
                })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.output_dir / "condition_summary.csv", index=False)
    data.to_csv(args.output_dir / "selected_samples.csv", index=False)
    plot_summary(summary, args.output_dir / "timepoint_summary.png", protein_changes)
    report = {
        "metadata_file": str(args.metadata.resolve()), "matrix_file": str(args.matrix.resolve()),
        "selected_samples": len(data), "selected_conditions": len(summary) // 3,
        "excluded_control_or_zero_dose_rows_in_metadata": excluded,
        "selected_nonpositive_intensities_treated_as_missing": nonpositive,
        "protein_count": len(proteins),
        "duplicate_protein_id_rows": int(proteins["uniprotID"].duplicated().sum()),
        "fdr_threshold": args.fdr,
        "minimum_absolute_log2_change": args.min_log2_change,
        "method": "Unpaired Welch test on log2 positive intensities; BH per condition and time pair; no imputation",
    }
    (args.output_dir / "analysis_info.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def self_test():
    import tempfile
    import unittest
    from unittest.mock import patch
    from scipy.stats import ttest_ind

    def workbook(path, sample_ids, records):
        ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
        def column(index):
            name = ""
            while index:
                index, remainder = divmod(index - 1, 26)
                name = chr(65 + remainder) + name
            return name
        def row_xml(number, entries):
            cells = []
            for index, value in enumerate(entries, 1):
                if value is None:
                    continue
                ref = f"{column(index)}{number}"
                if isinstance(value, str):
                    cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{value}</t></is></c>')
                else:
                    cells.append(f'<c r="{ref}"><v>{value}</v></c>')
            return f'<row r="{number}">{"".join(cells)}</row>'
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("xl/workbook.xml", f'<workbook xmlns="{ns}" '
                             'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                             '<sheets><sheet name="data" sheetId="1" r:id="rId1"/></sheets></workbook>')
            archive.writestr("xl/_rels/workbook.xml.rels",
                             '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                             '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>')
            content = row_xml(1, ["uniprotID", "geneName"] + sample_ids)
            content += "".join(row_xml(i, record) for i, record in enumerate(records, 2))
            archive.writestr("xl/worksheets/sheet1.xml",
                             f'<worksheet xmlns="{ns}"><sheetData>{content}</sheetData></worksheet>')

    class AnalysisTests(unittest.TestCase):
        def test_summary_plot_distinguishes_zero_from_untested(self):
            summary = pd.DataFrame([
                {"Drug_Type": "single", "comparison": "6-24", "significant": 0,
                 "proteins_tested": 12, "median_log2_change": 0.1},
                {"Drug_Type": "single", "comparison": "6-48", "significant": 0,
                 "proteins_tested": 0, "median_log2_change": np.nan},
                {"Drug_Type": "single", "comparison": "24-48", "significant": 1,
                 "proteins_tested": 8, "median_log2_change": 0.2},
            ])
            fig = create_summary_figure(summary, {
                "6-24": np.array([-1, 0, 1]), "6-48": np.array([]), "24-48": np.array([0.2])})
            texts = [text.get_text() for text in fig.axes[0].texts]
            self.assertEqual(texts, ["0 / 12", "not tested", "1 / 8"])
            self.assertEqual([text.get_text() for text in fig.axes[0].get_legend().texts], ["single"])
            self.assertEqual(fig.axes[1].get_title(), "Protein changes within one condition")
            self.assertIn("n=3", fig.axes[1].get_xticklabels()[0].get_text())
            plt.close(fig)

        def test_welch_and_multiple_testing_with_missing_values(self):
            earlier = np.array([[1., 2., 3.], [1., np.nan, np.nan], [2., 2., 2.]])
            later = np.array([[4., 5., 7.], [3., 4., 5.], [2., 2., 2.]])
            n_a, n_b, _, _, delta, p, q = compare(earlier, later)
            self.assertEqual((n_a[1], n_b[1]), (1, 3))
            self.assertAlmostEqual(delta[0], np.mean(later[0]) - np.mean(earlier[0]))
            self.assertAlmostEqual(p[0], ttest_ind(earlier[0], later[0], equal_var=False).pvalue)
            self.assertAlmostEqual(q[0], p[0])
            self.assertTrue(np.isnan(p[1:]).all())
            self.assertTrue(np.isnan(q[1:]).all())

        def test_shared_string_matrix(self):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "matrix.xlsx"
                ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
                with zipfile.ZipFile(path, "w") as archive:
                    archive.writestr("xl/workbook.xml", f'<workbook xmlns="{ns}" '
                                     'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                                     '<sheets><sheet name="data" sheetId="1" r:id="rId1"/></sheets></workbook>')
                    archive.writestr("xl/_rels/workbook.xml.rels",
                                     '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                                     '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>')
                    archive.writestr("xl/sharedStrings.xml", f'<sst xmlns="{ns}">'
                                     '<si><t>ID</t></si><si><t>gene</t></si><si><t>S1</t></si>'
                                     '<si><t>P1</t></si><si><t>GENE</t></si><si><t>12.5</t></si></sst>')
                    archive.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="{ns}"><sheetData>'
                                     '<row r="1"><c r="A1" t="s"><v>0</v></c>'
                                     '<c r="B1" t="s"><v>1</v></c><c r="C1" t="s"><v>2</v></c></row>'
                                     '<row r="2"><c r="A2" t="s"><v>3</v></c>'
                                     '<c r="B2" t="s"><v>4</v></c><c r="C2" t="s"><v>5</v></c></row>'
                                     '</sheetData></worksheet>')
                proteins, values = load_selected_matrix(path, ["S1"])
                self.assertEqual(proteins.iloc[0].tolist(), ["P1", "GENE", 2])
                self.assertEqual(values[0, 0], 12.5)
                with self.assertRaisesRegex(ValueError, "absent from matrix"):
                    load_selected_matrix(path, ["missing"])

        def test_combination_doses_are_distinct_and_filterable(self):
            metadata = pd.DataFrame([
                {"Sample_ID": sample, "Cell_Line": "CELL", "Drug_Type": "combo",
                 "Pert_ID1": "#1", "Pert_Name1": "a", "Pert_Does1": 10,
                 "Pert_ID2": "#2", "Pert_Name2": "b", "Pert_Does2": dose,
                 "Pert_Time": 6, "BioRep": 1}
                for sample, dose in (("one", 1), ("two", 2))
            ])
            with patch.object(pd, "read_excel", return_value=metadata):
                selected, excluded = select_metadata("metadata.xlsx", drug_type="combo", drug2_id="#2")
                self.assertEqual(excluded, 0)
                self.assertEqual(selected.groupby(GROUP_COLUMNS).ngroups, 2)
                with self.assertRaisesRegex(ValueError, "No treatment samples"):
                    select_metadata("metadata.xlsx", drug2_id="#3")

        def test_end_to_end_preserves_conditions_doses_and_missingness(self):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory)
                samples = [
                    {"Sample_ID": f"S{time}_{rep}", "Cell_Line": "CELL", "Drug_Type": "single",
                     "Pert_ID1": "#1", "Pert_Name1": "drug", "Pert_Does1": 10,
                     "Pert_ID2": None, "Pert_Name2": None, "Pert_Does2": None,
                     "Pert_Time": time, "BioRep": rep}
                    for time in TIMES for rep in (1, 2)
                ]
                control = dict(samples[0], Sample_ID="control", Pert_ID1="no", Pert_Does1=0, BioRep=None)
                combo = dict(samples[0], Sample_ID="zero", Drug_Type="combo",
                             Pert_ID2="#2", Pert_Name2="other", Pert_Does2=0)
                metadata = pd.DataFrame(samples + [control, combo])
                workbook(path / "matrix.xlsx", [s["Sample_ID"] for s in samples], [
                    ["P1", "GENE", 2, 4, 8, 16, 32, 64],
                    ["P2", None, 0, None, 4, 4, 8, 8],
                    ["P2", "GENE2", 4, 8, 16, 32, 64, 128]])
                args = argparse.Namespace(metadata=path / "metadata.xlsx", matrix=path / "matrix.xlsx",
                                          output_dir=path / "output", cell_line="CELL", drug_type=None,
                                          drug_id=None, drug2_id=None, fdr=0.05, min_log2_change=0)
                with patch.object(pd, "read_excel", return_value=metadata):
                    run(args)
                summary = pd.read_csv(args.output_dir / "condition_summary.csv")
                self.assertEqual(summary.comparison.tolist(), ["6-24", "6-48", "24-48"])
                self.assertEqual(summary.samples_earlier.tolist(), [2, 2, 2])
                self.assertEqual(summary.proteins_tested.tolist(), [2, 2, 2])
                with gzip.open(args.output_dir / "differential_proteins.csv.gz", "rt") as stream:
                    results = pd.read_csv(stream)
                first = results[(results.uniprotID == "P1") & (results.time_later_h == 24)].iloc[0]
                self.assertAlmostEqual(first.log2_change_later_minus_earlier, 2.0)
                missing = results[(results.uniprotID == "P2") & (results.time_earlier_h == 6)].iloc[0]
                self.assertEqual(missing.n_earlier, 0)
                self.assertTrue(np.isnan(missing.p_value))
                report = json.loads((args.output_dir / "analysis_info.json").read_text())
                self.assertEqual(report["excluded_control_or_zero_dose_rows_in_metadata"], 2)
                self.assertEqual(report["selected_nonpositive_intensities_treated_as_missing"], 1)
                self.assertEqual(report["duplicate_protein_id_rows"], 1)
                self.assertTrue((args.output_dir / "timepoint_summary.png").is_file())

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(AnalysisTests)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        sys.exit(1)


if __name__ == "__main__":
    try:
        args = parse_args()
        if args.self_test:
            self_test()
        else:
            run(args)
    except (ValueError, OSError, zipfile.BadZipFile) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
