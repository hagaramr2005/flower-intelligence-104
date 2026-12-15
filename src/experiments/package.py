import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import nbformat

from src.experiments.registry import ARCHITECTURES, checkpoint_dir, log_dir, output_dir, registry
from src.utils.io import ROOT, fingerprint, read_json


def evidence(profile):
    target = output_dir(profile)
    actual = ROOT / "data" / "manifests" / "dataset_summary.json"
    summary = read_json(actual) if actual.exists() else {}
    runs = registry(profile)
    finished = []
    outstanding = []
    failures = []
    for run in runs:
        h = log_dir(profile, "histories") / f"{run.id}.json"
        outcome = log_dir(profile, "logs") / f"{run.id}.json"
        if outcome.exists() and read_json(outcome)["status"] == "failed":
            failures.append((run.id, read_json(outcome).get("error", "")))
        if h.exists() and len(read_json(h)["epochs"]) == run.epochs:
            folder = checkpoint_dir(profile, run)
            required = [folder / f"epoch-{i:03}.pt" for i in range(1, run.epochs + 1)]
            required.extend((folder / "latest.json", folder / "best.json"))
            if all(file.exists() and file.stat().st_size > 0 for file in required):
                finished.append(run.id)
                continue
        outstanding.append(run.id)
    comparison = target / "metrics" / "final_comparison.json"
    models = read_json(comparison) if comparison.exists() else []
    notebooks = [nbformat.read(path, as_version=4) for path in sorted((ROOT / "notebooks").glob("[01][0-9]_*.ipynb"))]
    digest = fingerprint(comparison) if comparison.exists() else None
    outputs_verified = len(notebooks) == 12 and all(
        book.metadata.get("flower104", {}).get("comparison_sha256") == digest
        and book.metadata.get("flower104", {}).get("profile") == profile
        and all(cell.execution_count is not None and all(output.output_type != "error" for output in cell.outputs)
                for cell in book.cells if cell.cell_type == "code") for book in notebooks)
    test_path = ROOT / "experiments" / "logs" / "tests.xml"
    tests = {}
    if test_path.exists():
        suites = ET.parse(test_path).getroot()
        suite = suites if suites.tag == "testsuite" else next(iter(suites))
        tests = {key: int(suite.get(key, "0")) for key in ("tests", "failures", "errors", "skipped")}
    qwen = (target / "metrics" / "qwen_prompt_selection.json").exists()
    ensemble = (target / "metrics" / "ensemble_validation.json").exists()
    final = (len(models) == 6 and bool(summary) and all(
        row.get("images") == summary["counts"]["test"] and all(m in row for m in ("accuracy", "macro_f1", "inference_ms"))
        for row in models))
    figures = all((target / "figures" / name).exists() for name in (
        "dataset_class_distribution.png", "dataset_sample_grid.png", "dataset_image_dimensions.png",
        "augmentation_comparison.png", "transfer_learning_comparison.png", "hyperparameter_comparison.png",
        "cnn_loss_curves.png", "cnn_accuracy_curves.png", "qwen_prompt_macro_f1.png", "ensemble_methods.png",
        "final_accuracy.png", "final_macro_f1.png", "final_inference_ms.png", "ensemble_vs_cnns.png"))
    confusion = all((target / "confusion_matrices" / f"{key}_{kind}.png").exists()
                    for key in (*ARCHITECTURES, "ensemble", "qwen") for kind in ("full", "focused_matrix"))
    examples = all((target / "error_analysis" / f"{key}_{kind}.png").exists()
                   for key in (*ARCHITECTURES, "ensemble", "qwen") for kind in ("correct", "incorrect"))
    report = all((ROOT / "reports" / f"Flower_Intelligence_104_Report.{ext}").exists() for ext in ("pdf", "docx"))
    complete = profile == "full" and bool(summary) and not outstanding and qwen and ensemble and final and figures \
        and confusion and examples and outputs_verified and report and bool(tests) and tests["failures"] == tests["errors"] == 0
    return locals()


def audit(profile):
    live = evidence(profile)
    complete = live["complete"]
    statuses = ROOT / "COMPLETION_STATUS.md"
    summary = live["summary"]
    tests = live["tests"]
    content = ["# Completion status", "", f"Audited the **{profile}** profile.", "",
               "The evidence satisfies the technical submission checks." if complete else "Full-project completion remains pending.", ""]
    if summary:
        content += ["## Verified dataset", "",
                    f"- The training split contains {summary['counts']['train']:,} images after quarantine.",
                    f"- The validation split contains {summary['counts']['validation']:,} images.",
                    f"- The supplied test split contains {summary['counts']['test']:,} images.",
                    f"- The development pool quarantine contains {summary['quarantined_training_images']} exact duplicate images.",
                    f"- The three splits share {summary['remaining_cross_split_exact_duplicates']} exact duplicates.", ""]
    content += ["## Experiments and evidence", "",
                f"- {len(live['finished'])} of {len(live['runs'])} CNN runs have every epoch checkpoint.",
                "- Finished CNN runs — " + (", ".join(live["finished"]) or "Pending"),
                "- Unfinished CNN runs — " + (", ".join(live["outstanding"]) or "None"),
                "- Validation prompt comparisons " + ("completed." if live["qwen"] else "pending."),
                "- Ensemble method comparison " + ("completed." if live["ensemble"] else "pending."),
                f"- {len(live['models'])} systems have recorded benchmark predictions.",
                "- Executed submission notebooks " + ("verified." if live["outputs_verified"] else "pending."),
                "- Final PDF and DOCX " + ("recorded." if live["report"] else "pending."), ""]
    if profile == "full":
        smoke = evidence("smoke")
        content += [f"The smoke profile recorded {len(smoke['finished'])} of {len(smoke['runs'])} CNN runs "
                    f"with epoch checkpoints and {len(smoke['models'])} benchmarked systems.", ""]
    content += ["## Automated tests", "",
                (f"{tests['tests']} tests, {tests['failures']} failures, {tests['errors']} errors, {tests['skipped']} skipped."
                 if tests else "Test evidence is pending."), ""]
    if live["failures"]:
        content += ["## Recorded failures", "", *[f"- `{name}` — {error}" for name, error in live["failures"]], ""]
    if not complete:
        content += ["## Remaining evidence", "",
                    "Pending stages are listed above. The final package is gated on all six held-out results, all epoch snapshots, the figures, executed notebooks, and both report formats.", ""]
    content += ["## Reproduction", "", "See [README.md](README.md) for Windows and GPU notebook commands.", "",
                "The team roster, IDs, TA registration and IS or DS department require administrative confirmation.", ""]
    statuses.write_text("\n".join(content), encoding="utf-8")

    def state(value, label):
        return "Verified" if value else label

    rows = [
        ("Cover", "Team of five to seven with one TA and department", "Report cover administrative fields", "Manual", "Administrative confirmation pending"),
        ("1–2", "104-class classification and controlled CNN, VLM and ensemble comparisons", "src/models/cnn.py, src/evaluation, NB03–10", "full/final_comparison.csv", state(live["final"], "Evaluation pending")),
        ("3", "Obtain data, format, dimensions, official labels and counts", "src/data/prepare.py, NB01", "data/manifests/dataset_summary.json and provenance.json", state(summary, "Dataset pending")),
        ("3", "Image loader, examples, distribution", "src/data/prepare.py, src/visualization/figures.py, NB01", "dataset_sample_grid.png and dataset_class_distribution.png", state((live["target"] / "figures/dataset_sample_grid.png").exists(), "Figures pending")),
        ("3", "Seed, stratification, 80/20 split, independent test, consistent mapping", "src/data/prepare.py, NB02", "split_indices.json and three manifests", state(summary, "Dataset pending")),
        ("3", "Resize, normalize and restrict random augmentation to training", "src/data/tensors.py, NB02–06", "tests/test_project.py and train registry", state(tests and not tests["failures"], "Tests pending")),
        ("4–5", "Custom 104-class CNN from scratch, augmentation and hyperparameters", "src/models/cnn.py, NB03, NB08", "custom_noaug; custom_aug; custom_lr; custom_wd", state(all(r.id in live["finished"] for r in live["runs"] if r.architecture == "custom_cnn"), "Training pending")),
        ("4–5", "ImageNet VGG, ResNet and GoogLeNet heads, frozen and fine-tuned stages", "src/models/cnn.py, NB04–06", "each *_frozen; *_fine; *_lr; *_wd", state(all(r.id in live["finished"] for r in live["runs"] if r.architecture != "custom_cnn"), "Training pending")),
        ("4–5", "Image-capable Qwen-VL basic and constrained zero-shot validation prompts", "src/inference/qwen.py, NB07", "qwen_prompt_selection.json, raw response CSVs", state(live["qwen"], "Qwen validation pending")),
        ("5", "Two learning rates and second hyperparameter for each CNN", "src/experiments/registry.py, NB08", "registry.json and per-run histories", state(not live["outstanding"], "Some CNN runs pending")),
        ("5", "Losses, accuracy, training time and every epoch checkpoint", "src/training/engine.py, NB03–08", "experiments/histories and checkpoints", state(not live["outstanding"], "Some epoch checkpoints pending")),
        ("6", "Six systems on untouched test set, accuracy, macro F1 and latency", "src/evaluation/benchmark.py, NB10", "selection.json, predictions and final_comparison.csv", state(live["final"], "Evaluation pending")),
        ("6", "Qwen invalids count as incorrect and invalid rate is reported", "src/evaluation/metrics.py, NB07, NB10", "test Qwen metrics and confusion invalid column", state(live["final"], "Qwen test pending")),
        ("6", "Confusion matrices and class pairs", "src/visualization/figures.py, NB11", "full and focused plots and pair tables", state(live["confusion"], "Figures pending")),
        ("6", "Curves, augmentation, transfer and ablation comparison", "src/visualization/figures.py, NB03–09", "cnn_loss_curves.png and comparison charts", state(live["figures"], "Figures pending")),
        ("6", "Qwen performance and hardware costs", "src/inference/qwen.py, NB07, NB10", "qwen_config.json and benchmark metrics", state(live["qwen"] and live["final"], "Evaluation pending")),
        ("6", "Correct and incorrect images, actual and predicted labels, failure analysis", "src/visualization/figures.py, NB11", "examples and report", state(live["examples"], "Error analysis pending")),
        ("7", "Executed notebooks, checkpoints, Qwen identifier, logs and figures", "notebooks, checkpoints, experiments, results", "12 notebooks, scores, weights and evidence", state(live["outputs_verified"] and not live["outstanding"] and live["qwen"] and live["figures"], "Evidence pending")),
        ("7", "Technical PDF report", "src/experiments/report.py", "reports/Flower_Intelligence_104_Report.pdf", state(live["report"], "Final report pending")),
    ]
    markdown = ["# Requirements traceability", "", "The section numbers match the instructor PDF. NB01–NB12 refer to the numbered Jupyter notebooks.", "",
                "| PDF section | Requirement | Implementation | Evidence | Verification |",
                "| --- | --- | --- | --- | --- |"]
    markdown += ["| " + " | ".join(row) + " |" for row in rows]
    (ROOT / "REQUIREMENTS_TRACEABILITY.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    return complete


def package(profile="full", progress=False):
    complete = audit(profile)
    if not complete and not progress:
        raise RuntimeError("Final ZIP withheld because the evidence audit is incomplete. See COMPLETION_STATUS.md.")
    folder = ROOT / "submission"
    folder.mkdir(exist_ok=True)
    filename = "FLOWER_INTELLIGENCE_104_FINAL_SUBMISSION.zip" if complete else "FLOWER_INTELLIGENCE_104_PROGRESS.zip"
    output = folder / filename
    temporary = output.with_suffix(".tmp")
    allowed = {"src", "tests", "notebooks", "data", "checkpoints", "experiments", "results", "reports", "scripts", "configs"}
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=3, allowZip64=True) as archive:
        for file in sorted(ROOT.rglob("*")):
            if not file.is_file():
                continue
            relative = file.relative_to(ROOT)
            parts = relative.parts
            if any(part.startswith(".") or part == "__pycache__" for part in parts) or file.suffix in {".tmp", ".pyc", ".incomplete"}:
                continue
            if len(parts) > 1 and parts[0] not in allowed:
                continue
            if parts[0] == "data" and parts[1] != "manifests":
                continue
            if "smoke" in parts and profile == "full":
                continue
            if file.name.endswith("_Progress_Report.pdf") or file.name.endswith("_Progress_Report.docx"):
                if complete:
                    continue
            path = Path(ROOT.name) / relative
            compression = ZIP_STORED if file.suffix in {".pt", ".png", ".docx", ".pdf", ".npz"} else ZIP_DEFLATED
            archive.write(file, path.as_posix(), compress_type=compression)
    with ZipFile(temporary) as archive:
        if (broken := archive.testzip()) is not None:
            raise IOError(f"ZIP CRC validation failed for {broken}")
        with TemporaryDirectory(dir=folder) as destination:
            extracted = Path(archive.extract(f"{ROOT.name}/README.md", destination))
            if extracted.read_bytes() != (ROOT / "README.md").read_bytes():
                raise IOError("Extracted README differs from the source")
    temporary.replace(output)
    return output
