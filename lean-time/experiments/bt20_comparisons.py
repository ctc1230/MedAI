#!/usr/bin/env python3
"""Shared calculations and plotting for BT20 abemaciclib experiments."""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from exp1_bt20_abemaciclib import DEFAULT_OUTPUT as DEFAULT_INPUT
from exp1_bt20_abemaciclib import PROTEIN_COLUMNS, load_extracted


ROOT = Path(__file__).resolve().parent
TIMES = (6, 24, 48)
GROUPS = ("no_drug", "treated")


def summarize(samples, proteins, values):
    results = proteins[PROTEIN_COLUMNS].copy()
    for group in GROUPS:
        for time in TIMES:
            ids = samples.loc[(samples["group"] == group) & (samples["Pert_Time"] == time),
                              "Sample_ID"].tolist()
            raw = values[ids]
            positive = raw.where(raw > 0)
            label = f"{group}_{time}h"
            results[f"{label}_n_raw"] = raw.notna().sum(axis=1)
            results[f"{label}_mean_raw"] = raw.mean(axis=1)
            results[f"{label}_n_log2"] = positive.notna().sum(axis=1)
            results[f"{label}_mean_log2"] = np.log2(positive).mean(axis=1)
    return results


def differences(summary, experiment):
    pairs = {
        2: [(f"treated_{time}h", f"no_drug_{time}h", f"treated_minus_no_drug_{time}h")
            for time in TIMES],
        3: [(f"treated_{later}h", f"treated_{earlier}h", f"treated_{later}h_minus_{earlier}h")
            for earlier, later in ((6, 24), (6, 48), (24, 48))],
        4: [(f"no_drug_{later}h", f"no_drug_{earlier}h", f"no_drug_{later}h_minus_{earlier}h")
            for earlier, later in ((6, 24), (6, 48), (24, 48))],
    }[experiment]
    relevant_groups = dict.fromkeys(group for later, earlier, _ in pairs for group in (earlier, later))
    columns = PROTEIN_COLUMNS + [
        f"{group}_{measure}" for group in relevant_groups
        for measure in ("n_raw", "mean_raw", "n_log2", "mean_log2")
    ]
    result = summary[columns].copy()
    for later, earlier, label in pairs:
        for scale in ("raw", "log2"):
            result[f"{label}_difference_{scale}"] = (
                summary[f"{later}_mean_{scale}"] - summary[f"{earlier}_mean_{scale}"]
            )
    return result


def select_protein(proteins, gene, matrix_row):
    if matrix_row is not None:
        matched = proteins[proteins["matrix_row"] == matrix_row]
    else:
        matched = proteins[proteins["geneName"].fillna("").str.upper() == gene.upper()]
    if len(matched) != 1:
        raise ValueError(f"Protein selection matched {len(matched)} rows; use --matrix-row for an exact match")
    return matched.index[0]


def plot_groups(samples, proteins, values, protein_index, groups, title, destination):
    protein = proteins.loc[protein_index]
    fig, axes = plt.subplots(1, 2, figsize=(max(10, len(groups) * 1.8), 5), layout="constrained")
    for ax, scale in zip(axes, ("raw", "log2")):
        labels = []
        for position, (group, time) in enumerate(groups, 1):
            ids = samples.loc[(samples["group"] == group) & (samples["Pert_Time"] == time),
                              "Sample_ID"].tolist()
            observed = values.loc[protein_index, ids].dropna().to_numpy(dtype=float)
            if scale == "log2":
                observed = np.log2(observed[observed > 0])
            labels.append(f"{time}h\n{'treated' if group == 'treated' else 'no drug'}\nn={len(observed)}")
            if len(observed) >= 2:
                ax.boxplot(observed, positions=[position], widths=0.5, showfliers=False)
            if len(observed):
                offsets = np.linspace(-0.15, 0.15, len(observed)) if len(observed) > 1 else [0]
                ax.scatter(position + np.array(offsets), observed, s=22, color="tab:blue", zorder=3)
            else:
                ax.annotate("no data", (position, 0.5), xycoords=("data", "axes fraction"),
                            ha="center", rotation=90)
        ax.set_xticks(range(1, len(groups) + 1), labels)
        ax.set_ylabel("Intensity" if scale == "raw" else "log2 intensity")
        ax.set_title("Original scale" if scale == "raw" else "Log2 scale")
    fig.suptitle(f"{title} — {protein['geneName']} ({protein['uniprotID']}, matrix row {protein['matrix_row']})")
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def histogram_groups(samples, values, protein_index, groups, scale):
    observed_groups = []
    for group, time in groups:
        ids = samples.loc[(samples["group"] == group) & (samples["Pert_Time"] == time),
                          "Sample_ID"].tolist()
        observed = values.loc[protein_index, ids].dropna().to_numpy(dtype=float)
        if scale == "log2":
            observed = np.log2(observed[observed > 0])
        observed_groups.append(observed)
    all_values = np.concatenate(observed_groups)
    if not len(all_values):
        return observed_groups, None
    low, high = float(all_values.min()), float(all_values.max())
    if low == high:
        low -= 0.5
        high += 0.5
    return observed_groups, np.linspace(low, high, 6)


def plot_histograms(samples, proteins, values, protein_index, groups, title, destination):
    protein = proteins.loc[protein_index]
    fig, axes = plt.subplots(2, len(groups), figsize=(max(10, len(groups) * 2.2), 6),
                             squeeze=False, layout="constrained")
    for row, scale in enumerate(("raw", "log2")):
        observations, bins = histogram_groups(samples, values, protein_index, groups, scale)
        for column, ((group, time), observed) in enumerate(zip(groups, observations)):
            ax = axes[row, column]
            if len(observed):
                ax.hist(observed, bins=bins, color="tab:blue", edgecolor="white")
                ax.set_xlim(bins[0], bins[-1])
            else:
                ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
                if bins is not None:
                    ax.set_xlim(bins[0], bins[-1])
            ax.set_title(f"{time}h {'treated' if group == 'treated' else 'no drug'}\nn={len(observed)}",
                         fontsize=9)
            ax.set_ylabel("Samples")
            ax.set_xlabel("Intensity" if scale == "raw" else "log2 intensity")
            ax.yaxis.get_major_locator().set_params(integer=True)
    fig.suptitle(f"{title} — {protein['geneName']} ({protein['uniprotID']}, matrix row {protein['matrix_row']})")
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def create_time_figure(samples, proteins, values, protein_index, groups, title):
    protein = proteins.loc[protein_index]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    times = [time for _, time in groups]
    for ax, scale in zip(axes, ("raw", "log2")):
        means, labels = [], []
        for group, time in groups:
            ids = samples.loc[(samples["group"] == group) & (samples["Pert_Time"] == time),
                              "Sample_ID"].tolist()
            observed = values.loc[protein_index, ids].dropna().to_numpy(dtype=float)
            if scale == "log2":
                observed = np.log2(observed[observed > 0])
            labels.append(f"{time}h\nn={len(observed)}")
            means.append(float(observed.mean()) if len(observed) else np.nan)
            if len(observed):
                offsets = np.linspace(-0.7, 0.7, len(observed)) if len(observed) > 1 else [0.7]
                ax.scatter(time + np.array(offsets), observed, color="tab:blue", alpha=0.65,
                           s=30, zorder=3)
            else:
                ax.annotate("no data", (time, 0.5), xycoords=("data", "axes fraction"),
                            ha="center")
        ax.plot(times, means, color="tab:red", marker="o", linewidth=1.5, label="Group mean", zorder=4)
        ax.scatter([], [], color="tab:blue", alpha=0.65, s=30, label="Sample")
        ax.set_xticks(times, labels)
        ax.set_xlabel("Time (hours)")
        ax.set_ylabel("Intensity" if scale == "raw" else "log2 intensity")
        ax.set_title("Original scale" if scale == "raw" else "Log2 scale")
        ax.legend()
    fig.suptitle(f"{title} — {protein['geneName']} ({protein['uniprotID']}, matrix row {protein['matrix_row']})")
    return fig


def run(experiment, input_dir, output_dir, gene, matrix_row):
    samples, proteins, values = load_extracted(input_dir)
    protein_index = select_protein(proteins, gene, matrix_row)
    protein = proteins.loc[protein_index]
    summary = summarize(samples, proteins, values)
    output_dir.mkdir(parents=True, exist_ok=True)
    differences(summary, experiment).to_csv(output_dir / f"experiment{experiment}_differences.csv", index=False)
    plots = {
        2: [
        ("graph3_drug_vs_no_drug.png", "Experiment 2: drug versus no drug",
         [(group, time) for time in TIMES for group in GROUPS]),
        ],
        3: [
        ("graph4_treated_all_times.png", "Experiment 3: treated across times",
         [("treated", time) for time in TIMES]),
        ("graph5_treated_24_48.png", "Experiment 3: treated 24 vs 48 hours",
         [("treated", time) for time in (24, 48)]),
        ],
        4: [
        ("graph6_no_drug_all_times.png", "Experiment 4: no drug across times",
         [("no_drug", time) for time in TIMES]),
        ("graph7_no_drug_24_48.png", "Experiment 4: no drug 24 vs 48 hours",
         [("no_drug", time) for time in (24, 48)]),
        ],
    }[experiment]
    for filename, title, groups in plots:
        plot_groups(samples, proteins, values, protein_index, groups, title, output_dir / filename)
        if experiment == 2:
            plot_histograms(samples, proteins, values, protein_index, groups, title,
                            output_dir / filename.replace(".png", "_histogram.png"))
        else:
            fig = create_time_figure(samples, proteins, values, protein_index, groups, title)
            fig.savefig(output_dir / filename.replace(".png", "_line.png"), dpi=160)
            plt.close(fig)
    info = {
        "input_dir": str(input_dir.resolve()),
        "protein": {"matrix_row": int(protein["matrix_row"]), "uniprotID": protein["uniprotID"],
                    "geneName": protein["geneName"] if pd.notna(protein["geneName"]) else None},
        "method": "Differences of group means on original and log2 scales; no imputation or added normalization.",
        "limitations": "Descriptive only. Control independence and batch matching are unknown; no significance tests.",
    }
    (output_dir / "analysis_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


def self_test():
    import tempfile
    import unittest

    class ComparisonTests(unittest.TestCase):
        def test_time_plot_means_counts_and_missing_time(self):
            samples = pd.DataFrame([
                {"Sample_ID": sample, "group": "treated", "Pert_Time": time}
                for sample, time in (("a", 6), ("b", 6), ("c", 24), ("d", 48))
            ])
            proteins = pd.DataFrame({"matrix_row": [2], "uniprotID": ["A"], "geneName": ["CDK4"]})
            values = pd.DataFrame({"a": [2.0], "b": [8.0], "c": [np.nan], "d": [0.0]})
            fig = create_time_figure(samples, proteins, values, 0,
                                     [("treated", time) for time in TIMES], "test")
            raw, log = fig.axes
            np.testing.assert_array_equal(raw.lines[0].get_xdata(), [6, 24, 48])
            np.testing.assert_allclose(raw.lines[0].get_ydata(), [5, np.nan, 0], equal_nan=True)
            np.testing.assert_allclose(log.lines[0].get_ydata(), [2, np.nan, np.nan], equal_nan=True)
            self.assertEqual(raw.collections[1].get_offsets()[0, 0], 48.7)
            self.assertEqual([tick.get_text() for tick in raw.get_xticklabels()], ["6h\nn=2", "24h\nn=0", "48h\nn=1"])
            self.assertEqual([tick.get_text() for tick in log.get_xticklabels()], ["6h\nn=2", "24h\nn=0", "48h\nn=0"])
            self.assertEqual([text.get_text() for text in log.texts], ["no data", "no data"])
            plt.close(fig)

        def test_group_means_differences_and_missing_values(self):
            samples = pd.DataFrame([
                {"Sample_ID": f"{group}_{time}_{rep}", "group": group, "Pert_Time": time}
                for group in GROUPS for time in TIMES for rep in (1, 2)
            ])
            proteins = pd.DataFrame({"matrix_row": [2, 3], "uniprotID": ["A", "B"],
                                     "geneName": ["CDK4", "B"]})
            values = pd.DataFrame(1.0, index=proteins.index, columns=samples.Sample_ID)
            values.loc[0, ["treated_6_1", "treated_6_2"]] = [4, 16]
            values.loc[0, ["no_drug_6_1", "no_drug_6_2"]] = [1, 4]
            values.loc[0, ["treated_24_1", "treated_24_2"]] = [8, 8]
            values.loc[1, ["no_drug_48_1", "no_drug_48_2"]] = np.nan
            values.loc[1, ["treated_6_1", "treated_6_2"]] = [0, 4]
            summary = summarize(samples, proteins, values)
            e2, e3, e4 = (differences(summary, i) for i in (2, 3, 4))
            self.assertEqual(e2.loc[0, "treated_minus_no_drug_6h_difference_raw"], 7.5)
            self.assertEqual(e2.loc[0, "treated_minus_no_drug_6h_difference_log2"], 2)
            self.assertEqual(e3.loc[0, "treated_24h_minus_6h_difference_raw"], -2)
            self.assertEqual(e3.loc[0, "treated_24h_minus_6h_difference_log2"], 0)
            self.assertTrue(np.isnan(e4.loc[1, "no_drug_48h_minus_6h_difference_raw"]))
            self.assertEqual(summary.loc[1, "treated_6h_n_raw"], 2)
            self.assertEqual(summary.loc[1, "treated_6h_n_log2"], 1)

        def test_protein_ambiguity_and_plot_with_empty_group(self):
            proteins = pd.DataFrame({"matrix_row": [2, 3], "uniprotID": ["A", "B"],
                                     "geneName": ["CDK4", "CDK4"]})
            with self.assertRaisesRegex(ValueError, "matched 2 rows"):
                select_protein(proteins, "CDK4", None)
            index = select_protein(proteins, None, 2)
            samples = pd.DataFrame([{"Sample_ID": "s1", "group": "treated", "Pert_Time": 6},
                                    {"Sample_ID": "s2", "group": "treated", "Pert_Time": 24}])
            values = pd.DataFrame({"s1": [5.0, 1.0], "s2": [np.nan, 1.0]})
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "plot.png"
                plot_groups(samples, proteins, values, index, [("treated", 6), ("treated", 24)],
                            "test", path)
                self.assertTrue(path.is_file())
                counts, bins = histogram_groups(samples, values, index, [("treated", 6), ("treated", 24)], "raw")
                self.assertEqual([len(x) for x in counts], [1, 0])
                self.assertEqual(np.histogram(counts[0], bins=bins)[0].sum(), 1)
                values.loc[0, "s1"] = 0
                counts, bins = histogram_groups(samples, values, index, [("treated", 6), ("treated", 24)], "log2")
                self.assertEqual([len(x) for x in counts], [0, 0])
                self.assertIsNone(bins)
                histogram = Path(directory) / "histogram.png"
                plot_histograms(samples, proteins, values, index, [("treated", 6), ("treated", 24)],
                                "test", histogram)
                self.assertTrue(histogram.is_file())

        def test_input_rejects_mislabelled_group(self):
            samples = pd.DataFrame([
                {"Sample_ID": f"{group}_{time}_{rep}", "Cell_Line": "BT20", "Drug_Type": "single",
                 "Pert_ID1": "#10" if group == "treated" else "no",
                 "Pert_Does1": 10 if group == "treated" else 0, "Pert_Time": time,
                 "BioRep": rep if group == "treated" else np.nan, "Machine": "WAE", "group": group}
                for group, count in (("no_drug", 12), ("treated", 3))
                for time in TIMES for rep in range(1, count + 1)
            ]).sort_values(["group", "Pert_Time", "Sample_ID"])
            samples.iloc[0, samples.columns.get_loc("group")] = "treated"
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory)
                samples.to_csv(path / "selected_samples.csv", index=False)
                with self.assertRaisesRegex(ValueError, "groups do not match"):
                    load_extracted(path)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ComparisonTests)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        sys.exit(1)


def main(experiment):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run built-in tests instead of analysis")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / f"results/ptds_exploratory/exp{experiment}_bt20_abemaciclib")
    protein = parser.add_mutually_exclusive_group()
    protein.add_argument("--protein", default="CDK4", help="Gene name for plots (default: CDK4)")
    protein.add_argument("--matrix-row", type=int, help="Original matrix row, for an unambiguous selection")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        run(experiment, args.input_dir, args.output_dir, args.protein, args.matrix_row)
