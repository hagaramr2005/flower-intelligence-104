import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from src.data.prepare import image_for, image_root, manifest
from src.evaluation.metrics import confusion
from src.experiments.registry import ARCHITECTURES, DISPLAY, log_dir, output_dir, registry
from src.inference.qwen import names_from_manifest
from src.utils.io import ROOT, read_csv, read_json, write_csv, write_json

GREEN = "#196c57"
BLUE = "#42658a"
ORANGE = "#c26834"
DARK = "#1b2e2b"
COLORS = (GREEN, BLUE, ORANGE, "#806095", "#ad4559", "#536550")

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.labelcolor": DARK, "text.color": DARK,
                     "savefig.facecolor": "white", "axes.axisbelow": True})


def save(fig, path, dpi=190):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def dataset_figures(folder):
    summary = read_json(ROOT / "data/manifests/dataset_summary.json")
    counts = summary["class_counts"]
    names = names_from_manifest()
    order = np.argsort(counts["train"])[::-1]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(13, 6))
    bottom = np.zeros(len(names))
    for split, color in zip(("train", "validation", "test"), COLORS):
        values = np.asarray(counts[split])[order]
        ax.bar(x, values, bottom=bottom, color=color, width=0.86, label=split.capitalize())
        bottom += values
    ax.set_xticks(x[::2], [str(i) for i in order[::2]], fontsize=7)
    ax.set_xlabel("Official class index, sorted by training support")
    ax.set_ylabel("Images")
    ax.grid(axis="y", alpha=0.18)
    ax.set_title("Class support in the instructor dataset", loc="left")
    ax.legend(frameon=False)
    save(fig, folder / "dataset_class_distribution.png")

    rows = manifest("train")
    chosen = {int(row["label"]): row for row in reversed(rows)}
    examples = [chosen[i] for i in np.linspace(0, len(names) - 1, 16, dtype=int)]
    photo_grid(examples, "Examples from the training set", folder / "dataset_sample_grid.png",
               lambda row: row["class_name"])
    fig, ax = plt.subplots(figsize=(7.2, 3))
    dim = summary["dimensions"]
    union = sorted({size for values in dim.values() for size in values})
    values = [sum(group.get(size, 0) for group in dim.values()) for size in union]
    ax.barh(union, values, color=GREEN)
    ax.bar_label(ax.containers[0], padding=5)
    ax.set_xlim(0, max(values) * 1.15)
    ax.set_xlabel("Images after development-pool deduplication")
    ax.set_title("Image dimensions in pixels", loc="left")
    save(fig, folder / "dataset_image_dimensions.png")


def photo_grid(records, title, path, caption):
    if not records:
        return
    root = image_root()
    columns = 4
    height = math.ceil(len(records) / columns)
    fig, axes = plt.subplots(height, columns, figsize=(12, 3.5 * height), squeeze=False, layout="constrained")
    fig.get_layout_engine().set(h_pad=0.13, w_pad=0.08, hspace=0.12)
    for axis in axes.flat:
        axis.set_axis_off()
    for axis, row in zip(axes.flat, records):
        axis.imshow(image_for(root / row["path"]))
        axis.set_title(caption(row), fontsize=8, pad=8, wrap=True, fontweight="normal")
    fig.suptitle(title, x=0.02, ha="left", fontsize=16, fontweight="bold")
    save(fig, path)


def history_figures(profile, folder):
    runs = registry(profile)
    histories = {run.id: read_json(file) for run in runs
                 if (file := log_dir(profile, "histories") / f"{run.id}.json").exists()}
    if not histories:
        return
    for metric in ("loss", "accuracy"):
        fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
        for axis, arch in zip(axes.flat, ARCHITECTURES, strict=True):
            members = [r for r in runs if r.architecture == arch and r.id in histories]
            for i, run in enumerate(members):
                values = histories[run.id]["epochs"]
                epochs = [row["epoch"] for row in values]
                train, val = ([row[f"{split}_{metric}"] for row in values] for split in ("train", "validation"))
                axis.plot(epochs, train, "--", marker=".", color=COLORS[i % len(COLORS)], alpha=0.55)
                axis.plot(epochs, val, "-", marker="o", color=COLORS[i % len(COLORS)], label=run.id)
            axis.set_title(DISPLAY[arch], loc="left")
            axis.set_xlabel("Epoch within stage")
            longest = max((r.epochs for r in members), default=1)
            step = 1 if longest <= 10 else 2
            axis.set_xticks(range(step if step > 1 else 1, longest + 1, step))
            axis.set_xlim(0.5, longest + 0.5)
            if metric == "accuracy":
                axis.yaxis.set_major_formatter(PercentFormatter(1))
            axis.grid(alpha=0.2)
            if axis.get_legend_handles_labels()[0]:
                axis.legend(fontsize=8, frameon=False)
        fig.suptitle(f"{profile.capitalize()} CNN {metric} by experiment", fontweight="bold")
        save(fig, folder / f"cnn_{metric}_curves.png")

    def comparable(title, path, identifiers):
        rows = [(name, histories[name]["best"]["validation_macro_f1"]) for name in identifiers if name in histories]
        if rows:
            bar(rows, title, "Best validation macro F1", folder / path, percentage=True)

    comparable("Custom CNN controlled augmentation comparison", "augmentation_comparison.png",
               ["custom_noaug", "custom_aug", "custom_long_noaug", "custom_long"])
    comparable("Frozen heads and fine-tuning from the same selected heads", "transfer_learning_comparison.png",
               [run.id for run in runs if run.stage != "scratch" and run.id.endswith(("_frozen", "_fine", "_deep", "_extended"))])
    comparable("Learning-rate, weight-decay and extended-schedule runs", "hyperparameter_comparison.png",
               [run.id for run in runs if run.id.endswith(("_aug", "_fine", "_lr", "_wd", "_deep", "_extended", "_long"))])


def bar(rows, title, xlabel, path, percentage=False):
    fig, axis = plt.subplots(figsize=(9, max(2.2, 1.05 + 0.42 * len(rows))))
    labels, values = zip(*rows)
    axis.barh(labels, values, color=[COLORS[i % len(COLORS)] for i in range(len(rows))], height=0.6)
    axis.bar_label(axis.containers[0], labels=[f"{v:.2%}" if percentage else f"{v:.2f}" for v in values], padding=5)
    axis.set_xlim(0, max(0.01, max(values)) * 1.25)
    axis.invert_yaxis()
    if percentage:
        axis.xaxis.set_major_formatter(PercentFormatter(1))
    axis.set_xlabel(xlabel)
    axis.set_title(title, loc="left")
    axis.grid(axis="x", alpha=0.2)
    save(fig, path)


def visual_review(records, error_root):
    requested = read_json(ROOT / "configs" / "visual_review.json")
    predictions = {row["image_id"]: row for row in records}
    matching, evidence = [], []
    for group in requested:
        samples = [predictions.get(image_id) for image_id in group["image_ids"]]
        if all(item and item["actual_label"] == group["actual"] and item["predicted_label"] == group["predicted"]
               for item in samples):
            matching.extend(samples)
            evidence.append(group)
    if matching:
        photo_grid(matching, "Two ensemble confusion pairs", error_root / "ensemble_visual_review.png",
                   lambda row: f"Actual  {row['actual_label']}\nPredicted  {row['predicted_label']}")
        write_csv(error_root / "ensemble_visual_review_images.csv", matching)
    return evidence


def confusion_figures(system, records, root, names):
    matrix_root = root / "confusion_matrices"
    error_root = root / "error_analysis"
    actual = np.array([int(row["actual_index"]) for row in records])
    predicted = np.array([int(row["predicted_index"]) for row in records])
    matrix = confusion(actual, predicted)
    colnames = [*names, "[invalid]"]
    write_csv(matrix_root / f"{system}_counts.csv",
              [{"actual": name, **{label: int(matrix[i, j]) for j, label in enumerate(colnames)}} for i, name in enumerate(names)])
    fig, axis = plt.subplots(figsize=(14, 12))
    frac = np.divide(matrix, matrix.sum(1, keepdims=True), out=np.zeros_like(matrix, dtype=float),
                     where=matrix.sum(1, keepdims=True) != 0)
    visible = frac if system == "qwen" else frac[:, :-1]
    picture = axis.imshow(visible, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    axis.set_xticks([*range(0, len(names), 5), len(names)] if system == "qwen" else range(0, len(names), 5))
    axis.set_xticklabels([*[str(n) for n in range(0, len(names), 5)], "Invalid"] if system == "qwen" else [str(n) for n in range(0, len(names), 5)])
    axis.set_yticks(range(0, len(names), 5))
    axis.set_xlabel("Predicted official class index")
    axis.set_ylabel("Actual official class index")
    axis.set_title(f"{DISPLAY[system]} test confusion, normalized by actual class", loc="left")
    fig.colorbar(picture, ax=axis, label="Fraction within actual class")
    save(fig, matrix_root / f"{system}_full.png", dpi=280)

    pairs = [(int(matrix[i, j]), i, j) for i in range(len(names)) for j in range(len(names))
             if i != j and matrix[i, j]]
    pairs.sort(reverse=True)
    focus_pairs = pairs or [(int(matrix[i, -1]), i, len(names)) for i in np.argsort(matrix[:, -1])[::-1]
                            if matrix[i, -1]]
    if focus_pairs:
        focused = [{"actual": names[i], "predicted": colnames[j], "count": count,
                    "fraction_of_actual_class": float(frac[i, j])} for count, i, j in pairs[:15]]
        write_csv(error_root / f"{system}_confused_pairs.csv", focused,
                  ["actual", "predicted", "count", "fraction_of_actual_class"])
        bar([(f"{names[i]} → {colnames[j]}", count) for count, i, j in focus_pairs[:8]],
            f"{DISPLAY[system]} most frequent class confusions", "Test images", matrix_root / f"{system}_focused.png")
        row_indices = list(dict.fromkeys(i for _, i, _ in focus_pairs[:8]))
        col_indices = list(dict.fromkeys([*row_indices, *[j for _, _, j in focus_pairs[:8]]]))
        if system == "qwen" and matrix[row_indices, -1].any() and len(names) not in col_indices:
            col_indices.append(len(names))
        fig, axis = plt.subplots(figsize=(9, 6))
        selection = matrix[np.ix_(row_indices, col_indices)]
        image = axis.imshow(selection, cmap="YlGnBu", interpolation="nearest", aspect="auto")
        for i, j in np.ndindex(selection.shape):
            if selection[i, j]:
                axis.text(j, i, str(selection[i, j]), ha="center", va="center",
                          color=("white" if selection[i, j] > selection.max() * 0.65 else DARK), fontsize=8)
        axis.set_xticks(range(len(col_indices)), [colnames[i] for i in col_indices], rotation=45, ha="right", fontsize=8)
        axis.set_yticks(range(len(row_indices)), [names[i] for i in row_indices], fontsize=8)
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("Actual class")
        axis.set_title(f"{DISPLAY[system]} focused confusion matrix", loc="left")
        fig.colorbar(image, ax=axis, label="Count")
        save(fig, matrix_root / f"{system}_focused_matrix.png")

    def caption(row):
        return f"Actual  {row['actual_label']}\nPredicted  {row['predicted_label']}"

    for correct, suffix in [(True, "correct"), (False, "incorrect")]:
        selected = []
        seen = set()
        for row in records:
            key = (row["actual_index"], row["predicted_index"])
            if (row["actual_index"] == row["predicted_index"]) == correct and key not in seen:
                selected.append(row)
                seen.add(key)
            if len(selected) == 8:
                break
        photo_grid(selected, f"{DISPLAY[system]} {suffix} test predictions", error_root / f"{system}_{suffix}.png", caption)
        if selected:
            write_csv(error_root / f"{system}_{suffix}_examples.csv", selected)
    counts = np.array(read_json(ROOT / "data" / "manifests" / "dataset_summary.json")["class_counts"]["train"])
    cutoff = float(np.median(counts))
    support_bands = {}
    for group, band in [("at_or_below_median", counts <= cutoff), ("above_median", counts > cutoff)]:
        chosen = np.flatnonzero(band & (matrix.sum(axis=1) > 0))
        if len(chosen):
            totals = matrix.sum(axis=1)[chosen]
            hits = matrix[chosen, chosen]
            support_bands[group] = {"classes": len(chosen), "test_images": int(totals.sum()),
                                    "mean_class_recall": float((hits / totals).mean())}
    findings = {"most_confused": [{"actual": names[i], "predicted": colnames[j], "count": count}
                                  for count, i, j in pairs[:5]], "invalid_count": int(matrix[:, -1].sum()),
                "training_support_cutoff": cutoff, "training_support_bands": support_bands}
    if system == "ensemble":
        findings["visual_review"] = visual_review(records, error_root)
    return findings


def generate(profile):
    target = output_dir(profile)
    folder = target / "figures"
    dataset_figures(folder)
    history_figures(profile, folder)
    qwen_path = target / "metrics" / "qwen_prompt_selection.json"
    if qwen_path.exists():
        prompts = read_json(qwen_path)["validation"]
        for field, label in [("macro_f1", "Macro F1"), ("accuracy", "Accuracy"), ("invalid_rate", "Invalid output rate")]:
            bar([(f"Prompt {key}", value[field]) for key, value in prompts.items()],
                f"Qwen validation {label.lower()}", label, folder / f"qwen_prompt_{field}.png", percentage=True)
    ensemble_path = target / "metrics" / "ensemble_validation.json"
    if ensemble_path.exists():
        methods = read_json(ensemble_path)
        bar([(key.replace("_", " ").title(), val["macro_f1"]) for key, val in methods["metrics"].items()],
            "Voting methods on validation images", "Validation macro F1", folder / "ensemble_methods.png", percentage=True)
    final_path = target / "metrics" / "final_comparison.json"
    if not final_path.exists():
        return
    final = read_json(final_path)
    for key, label, percentage in [("accuracy", "Accuracy", True), ("macro_f1", "Macro F1", True),
                                    ("inference_ms", "Mean single-image latency (ms)", False)]:
        values = [(row["model"], row[key]) for row in final if key in row]
        if values:
            bar(values, f"{profile.capitalize()} held-out test {label.lower()}", label, folder / f"final_{key}.png", percentage)
    lookup = {row["system"]: row for row in final}
    if "ensemble" in lookup and "accuracy" in lookup["ensemble"]:
        comparisons = []
        for arch in ARCHITECTURES:
            if arch in lookup:
                row, ensemble = lookup[arch], lookup["ensemble"]
                comparisons.append({"cnn": DISPLAY[arch], "accuracy_difference_pp": 100 * (ensemble["accuracy"] - row["accuracy"]),
                                    "macro_f1_difference_pp": 100 * (ensemble["macro_f1"] - row["macro_f1"]),
                                    "additional_latency_ms": ensemble["inference_ms"] - row["inference_ms"]})
        write_csv(target / "metrics" / "ensemble_vs_cnns.csv", comparisons)
        fig, (perf, latency) = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
        labels = [row["cnn"] for row in comparisons]
        positions = np.arange(len(labels))
        for shift, key, label, color in [(-0.17, "accuracy_difference_pp", "Accuracy", GREEN), (0.17, "macro_f1_difference_pp", "Macro F1", BLUE)]:
            perf.barh(positions + shift, [row[key] for row in comparisons], height=0.32, color=color, label=label)
        perf.set_yticks(positions, labels)
        perf.axvline(0, color=DARK, lw=0.8)
        perf.set_xlabel("Ensemble minus individual (percentage points)")
        perf.legend(frameon=False)
        latency.barh(positions, [row["additional_latency_ms"] for row in comparisons], color=ORANGE)
        latency.set_yticks(positions, labels)
        latency.set_xlabel("Additional mean latency (ms)")
        fig.suptitle("Cost and performance differences for the selected ensemble", fontweight="bold")
        save(fig, folder / "ensemble_vs_cnns.png")
    names = names_from_manifest()
    findings = {}
    for system, result in lookup.items():
        stem = f"qwen_test_{result['prompt']}" if system == "qwen" else f"{system}_test"
        records = read_csv(target / "predictions" / (stem + ".csv"))
        if all(row["actual_index"] for row in records):
            findings[system] = confusion_figures(system, records, target, names)
    write_json(target / "error_analysis" / "observed_confusions.json", findings)
