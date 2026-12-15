#!/usr/bin/env python3
"""Extract BT20 samples and inspect their protein intensity distributions."""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_ptds_timepoints import TIMES, load_selected_matrix


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = ROOT / "experiments/results/ptds_exploratory/exp1_bt20_abemaciclib"
PROTEIN_COLUMNS = ["matrix_row", "uniprotID", "geneName"]


def select_samples(metadata):
    required = {
        "Sample_ID", "Cell_Line", "Drug_Type", "Pert_ID1", "Pert_Does1",
        "Pert_Time", "BioRep", "Machine",
    }
    missing = required - set(metadata.columns)
    if missing:
        raise ValueError(f"Metadata missing columns: {sorted(missing)}")
    data = metadata.copy()
    data["Sample_ID"] = data["Sample_ID"].astype("string")
    dose = pd.to_numeric(data["Pert_Does1"], errors="raise")
    treated = data["Pert_ID1"].eq("#10") & dose.eq(10)
    control = data["Pert_ID1"].eq("no") & dose.eq(0)
    selected = data.loc[
        data["Cell_Line"].eq("BT20")
        & data["Drug_Type"].eq("single")
        & data["Pert_Time"].isin(TIMES)
        & (treated | control)
    ].copy()
    selected["group"] = np.where(selected["Pert_ID1"].eq("#10"), "treated", "no_drug")
    if selected["Sample_ID"].isna().any() or selected["Sample_ID"].duplicated().any():
        raise ValueError("Selected sample IDs must be nonmissing and unique")
    counts = selected.groupby(["group", "Pert_Time"]).size()
    expected = {(group, time): count for group, count in (("treated", 3), ("no_drug", 12))
                for time in TIMES}
    if counts.to_dict() != expected:
        raise ValueError(f"Unexpected selected sample counts: {counts.to_dict()}; expected {expected}")
    return selected.sort_values(["group", "Pert_Time", "Sample_ID"]).reset_index(drop=True)


def extract(metadata_path, matrix_path, output_dir):
    metadata = pd.read_excel(metadata_path, dtype={"Sample_ID": str, "Pert_ID1": str})
    selected = select_samples(metadata)
    print(f"Reading intensities for {len(selected)} samples; the workbook may take several minutes.",
          file=sys.stderr, flush=True)
    proteins, intensities = load_selected_matrix(matrix_path, selected["Sample_ID"].tolist())
    if proteins["matrix_row"].duplicated().any():
        raise ValueError("Protein matrix row identifiers must be unique")
    matrix = pd.concat(
        [proteins[PROTEIN_COLUMNS], pd.DataFrame(intensities, columns=selected["Sample_ID"])],
        axis=1,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(output_dir / "protein_intensities.csv", index=False)
    selected.to_csv(output_dir / "selected_samples.csv", index=False)
    print(f"Extracted {len(selected)} samples and {len(matrix)} protein rows to {output_dir}")


def load_extracted(output_dir):
    samples = pd.read_csv(output_dir / "selected_samples.csv", dtype={"Sample_ID": str, "Pert_ID1": str})
    expected = select_samples(samples)
    if not expected["Sample_ID"].tolist() == samples["Sample_ID"].tolist():
        raise ValueError("Selected sample metadata is not in the expected order")
    if "group" not in samples or samples["group"].tolist() != expected["group"].tolist():
        raise ValueError("Selected sample groups do not match their treatment metadata")
    proteins = pd.read_csv(output_dir / "protein_intensities.csv")
    sample_ids = samples["Sample_ID"].tolist()
    if proteins.columns.tolist() != PROTEIN_COLUMNS + sample_ids:
        raise ValueError("Intensity CSV columns do not match selected sample metadata")
    if proteins.empty or proteins["matrix_row"].duplicated().any():
        raise ValueError("Intensity CSV must contain uniquely identified protein rows")
    values = proteins[sample_ids].apply(pd.to_numeric, errors="raise")
    if np.isinf(values.to_numpy()).any():
        raise ValueError("Intensity CSV contains infinite values")
    return samples, proteins, values


def plot_distributions(samples, values, group, scale, bins, destination):
    group_samples = samples[samples["group"] == group]
    columns = max(group_samples.groupby("Pert_Time").size())
    fig, axes = plt.subplots(3, columns, figsize=(2.3 * columns, 8),
                             squeeze=False, sharex=True, sharey=True, layout="constrained")
    title = "abemaciclib 10 µM" if group == "treated" else "no-drug"
    fig.suptitle(f"BT20 {title} — {scale} intensity, one histogram per sample")
    for row, time in enumerate(TIMES):
        ids = group_samples.loc[group_samples["Pert_Time"] == time, "Sample_ID"].tolist()
        for column, sample_id in enumerate(ids):
            ax = axes[row, column]
            series = values[sample_id].dropna().to_numpy()
            if scale == "log2":
                series = np.log2(series[series > 0])
            if len(series):
                counts, _ = np.histogram(series, bins=bins)
                ax.stairs(100 * counts / len(series), bins, fill=True, alpha=0.7)
                outside = int(((series < bins[0]) | (series > bins[-1])).sum())
                ax.set_title(f"{time}h | {sample_id}\nn={len(series)}, outside={outside}", fontsize=9)
            else:
                ax.set_title(f"{time}h | {sample_id}", fontsize=9)
                ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
        for column in range(len(ids), columns):
            axes[row, column].set_visible(False)
        axes[row, 0].set_ylabel("Protein rows (%)")
    fig.supxlabel("Protein intensity" if scale == "original" else "log2 protein intensity")
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def histogram_bins(values):
    observed = values.to_numpy().ravel()
    observed = observed[np.isfinite(observed)]
    if not len(observed):
        raise ValueError("No observed protein intensities for histograms")
    positive = observed[observed > 0]
    if not len(positive):
        raise ValueError("No positive protein intensities for log2 histograms")
    original_range = (min(0.0, float(observed.min())), float(np.quantile(observed, 0.99)))
    log_values = np.log2(positive)
    if original_range[0] == original_range[1]:
        original_range = (original_range[0] - 0.5, original_range[1] + 0.5)
    log_range = (float(log_values.min()), float(log_values.max()))
    if log_range[0] == log_range[1]:
        log_range = (log_range[0] - 0.5, log_range[1] + 0.5)
    return {"original": np.linspace(*original_range, 41), "log2": np.linspace(*log_range, 41)}


def create_sample_median_trend(samples, values, group):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    group_samples = samples[samples["group"] == group]
    for ax, scale in zip(axes, ("original", "log2")):
        group_medians, labels = [], []
        for time in TIMES:
            ids = group_samples.loc[group_samples["Pert_Time"] == time, "Sample_ID"].tolist()
            observations = values[ids]
            if scale == "log2":
                observations = np.log2(observations.where(observations > 0))
            medians = observations.median(axis=0).dropna().to_numpy(dtype=float)
            group_medians.append(float(np.median(medians)) if len(medians) else np.nan)
            labels.append(f"{time}h\nn={len(medians)}/{len(ids)}")
            if len(medians):
                offsets = np.linspace(-0.7, 0.7, len(medians)) if len(medians) > 1 else [0.7]
                ax.scatter(time + np.array(offsets), medians, color="tab:blue", alpha=0.65,
                           s=30, zorder=3)
            else:
                ax.annotate("no data", (time, 0.5), xycoords=("data", "axes fraction"), ha="center")
        ax.plot(TIMES, group_medians, color="tab:red", marker="o", markerfacecolor="none", linewidth=1.5,
                label="Median of sample medians", zorder=4)
        ax.scatter([], [], color="tab:blue", alpha=0.65, s=30, label="Sample median")
        ax.set_xticks(TIMES, labels)
        ax.set_xlabel("Time (hours)")
        ax.set_ylabel("Sample median intensity" if scale == "original" else "Sample median log2 intensity")
        ax.set_title("Original scale" if scale == "original" else "Log2 scale")
        ax.legend()
    title = "abemaciclib 10 µM" if group == "treated" else "no-drug"
    fig.suptitle(f"BT20 {title} — sample median protein intensities")
    return fig


def inspect(output_dir):
    samples, proteins, values = load_extracted(output_dir)
    sample_missing = samples.copy()
    sample_missing["protein_rows"] = len(proteins)
    sample_missing["missing_count"] = values.isna().sum().to_numpy()
    sample_missing["missing_percent"] = 100 * sample_missing["missing_count"] / len(proteins)
    sample_missing["nonpositive_count"] = values.le(0).sum().to_numpy()
    sample_missing.to_csv(output_dir / "sample_missingness.csv", index=False)

    protein_missing = proteins[PROTEIN_COLUMNS].copy()
    for group in ("no_drug", "treated"):
        for time in TIMES:
            ids = samples.loc[(samples["group"] == group) & (samples["Pert_Time"] == time),
                              "Sample_ID"].tolist()
            protein_missing[f"{group}_{time}h_missing"] = values[ids].isna().sum(axis=1)
            protein_missing[f"{group}_{time}h_observed"] = values[ids].notna().sum(axis=1)
    protein_missing.to_csv(output_dir / "protein_missingness.csv", index=False)

    bins = histogram_bins(values)
    for group in ("no_drug", "treated"):
        plot_distributions(samples, values, group, "original", bins["original"],
                           output_dir / f"{group}_intensity_distributions.png")
        plot_distributions(samples, values, group, "log2", bins["log2"],
                           output_dir / f"{group}_log2_histograms.png")
        fig = create_sample_median_trend(samples, values, group)
        fig.savefig(output_dir / f"{group}_sample_median_trend.png", dpi=160)
        plt.close(fig)
    info = {
        "sample_count": len(samples),
        "protein_rows": len(proteins),
        "samples_by_group_and_time": {
            f"{group}_{time}h": int(((samples["group"] == group) & (samples["Pert_Time"] == time)).sum())
            for group in ("no_drug", "treated") for time in TIMES
        },
        "missing_values": int(values.isna().sum().sum()),
        "nonpositive_values": int(values.le(0).sum().sum()),
        "histograms": {
            "bins_per_panel": 40,
            "original_display_range": bins["original"][[0, -1]].tolist(),
            "original_upper_limit": "99th percentile across all observed selected intensities",
            "log2_display_range": bins["log2"][[0, -1]].tolist(),
            "y_axis": "percent of observed protein rows per bin in each sample",
        },
        "sample_median_trends": (
            "Each point is a sample's median across observed protein rows; "
            "the line connects medians of usable sample medians at each time. "
            "Log2 medians use positive values only; empty samples are excluded."
        ),
        "interpretation": (
            "Descriptive only; control independence and batch matching are unknown. "
            "Original values are preserved without imputation or added normalization. "
            "Log2 plots exclude missing and nonpositive values."
        ),
    }
    (output_dir / "inspection_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


def self_test():
    import tempfile
    import unittest
    from unittest.mock import patch

    class ExperimentTests(unittest.TestCase):
        def metadata(self):
            return pd.DataFrame([
                {"Sample_ID": f"{group}-{time}-{index}", "Cell_Line": "BT20", "Drug_Type": "single",
                 "Pert_ID1": "#10" if group == "treated" else "no",
                 "Pert_Does1": 10 if group == "treated" else 0, "Pert_Time": time,
                 "BioRep": index + 1 if group == "treated" else np.nan, "Machine": "WAE"}
                for time in TIMES for group, count in (("treated", 3), ("no_drug", 12))
                for index in range(count)
            ])

        def test_histogram_bins(self):
            values = pd.DataFrame({"a": [1.0, 2.0, 1000.0, np.nan], "b": [0.0, 4.0, 8.0, 16.0]})
            bins = histogram_bins(values)
            self.assertEqual(len(bins["original"]), 41)
            self.assertLess(bins["original"][-1], 1000)
            self.assertEqual(bins["log2"][0], 0)
            self.assertAlmostEqual(bins["log2"][-1], np.log2(1000))
            with self.assertRaisesRegex(ValueError, "No positive"):
                histogram_bins(pd.DataFrame({"a": [0.0, np.nan]}))

        def test_sample_median_trend(self):
            samples = pd.DataFrame([
                {"Sample_ID": name, "group": group, "Pert_Time": time}
                for name, group, time in (("a", "treated", 6), ("b", "treated", 6),
                                          ("c", "treated", 24), ("d", "treated", 48),
                                          ("e", "no_drug", 6))
            ])
            values = pd.DataFrame({"a": [1., 9., np.nan], "b": [0., 4., 16.],
                                   "c": [np.nan, np.nan, np.nan], "d": [0., -1., np.nan],
                                   "e": [100., 100., 100.]})
            fig = create_sample_median_trend(samples, values, "treated")
            raw, log = fig.axes
            np.testing.assert_array_equal(raw.lines[0].get_xdata(), [6, 24, 48])
            np.testing.assert_allclose(raw.lines[0].get_ydata(), [4.5, np.nan, -0.5], equal_nan=True)
            np.testing.assert_allclose(log.lines[0].get_ydata(),
                                       [(np.log2(9) / 2 + 3) / 2, np.nan, np.nan], equal_nan=True)
            self.assertEqual([tick.get_text() for tick in raw.get_xticklabels()],
                             ["6h\nn=2/2", "24h\nn=0/1", "48h\nn=1/1"])
            self.assertEqual([tick.get_text() for tick in log.get_xticklabels()],
                             ["6h\nn=2/2", "24h\nn=0/1", "48h\nn=0/1"])
            self.assertEqual([text.get_text() for text in log.texts], ["no data", "no data"])
            plt.close(fig)

        def test_sample_selection(self):
            data = self.metadata()
            unrelated = data.iloc[0].copy()
            unrelated["Sample_ID"], unrelated["Pert_Does1"] = "other", 5
            selected = select_samples(pd.concat([data, unrelated.to_frame().T]))
            self.assertEqual(len(selected), 45)
            self.assertEqual(selected.groupby(["group", "Pert_Time"]).size().to_dict(), {
                (group, time): count for group, count in (("no_drug", 12), ("treated", 3))
                for time in TIMES
            })
            with self.assertRaisesRegex(ValueError, "Unexpected selected sample counts"):
                select_samples(data.iloc[1:])

        def test_extraction_and_missingness(self):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory)
                proteins = pd.DataFrame({"matrix_row": [2, 3], "uniprotID": ["P1", "P1"],
                                         "geneName": ["A", "B"]})
                intensities = np.full((2, 45), 10.0)
                intensities[0, 0], intensities[1, 0] = np.nan, 0
                with patch.object(pd, "read_excel", return_value=self.metadata()), \
                     patch(__name__ + ".load_selected_matrix", return_value=(proteins, intensities)):
                    extract(path / "metadata.xlsx", path / "matrix.xlsx", path / "out")
                inspect(path / "out")
                result = pd.read_csv(path / "out/protein_intensities.csv")
                sample = pd.read_csv(path / "out/sample_missingness.csv")
                missing = pd.read_csv(path / "out/protein_missingness.csv")
                self.assertEqual(result.shape, (2, 48))
                self.assertEqual(result.matrix_row.tolist(), [2, 3])
                self.assertEqual(sample.missing_count.sum(), 1)
                self.assertEqual(sample.nonpositive_count.sum(), 1)
                self.assertEqual(missing.no_drug_6h_missing.iloc[0], 1)
                self.assertEqual(missing.no_drug_6h_observed.iloc[0], 11)
                self.assertEqual(missing.no_drug_6h_observed.iloc[1], 12)
                for name in ("no_drug_intensity_distributions.png", "treated_intensity_distributions.png",
                             "no_drug_log2_histograms.png", "treated_log2_histograms.png",
                             "no_drug_sample_median_trend.png", "treated_sample_median_trend.png"):
                    self.assertTrue((path / "out" / name).is_file())

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ExperimentTests)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", nargs="?", choices=("extract", "inspect"))
    parser.add_argument("--self-test", action="store_true", help="Run built-in tests")
    parser.add_argument("--metadata", type=Path, default=ROOT / "data/01_sample_info.xlsx")
    parser.add_argument("--matrix", type=Path, default=ROOT / "data/02_protein_intensity_matrix.xlsx")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.step == "extract":
        extract(args.metadata, args.matrix, args.output_dir)
    elif args.step == "inspect":
        inspect(args.output_dir)
    else:
        parser.error("specify extract, inspect, or --self-test")


if __name__ == "__main__":
    main()
