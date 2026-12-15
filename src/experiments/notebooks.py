import os
from textwrap import dedent

import nbformat as nbf
from ipykernel.kernelspec import install as install_kernel
from nbclient import NotebookClient

from src.utils.io import ROOT, fingerprint

BOOTSTRAP = """
from pathlib import Path
import os, sys, subprocess
from IPython.display import Markdown, display, Image
import pandas as pd

ROOT = Path.cwd().resolve()
if not (ROOT / "flower.py").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
from src.utils.io import read_json
PROFILE = os.environ.get("FLOWER_PROFILE", {profile!r})
RESULTS = ROOT / "results" / PROFILE
MANIFESTS = ROOT / "data" / "manifests"
RERUN = os.environ.get("FLOWER_RERUN") == "1"

def command(*arguments):
    if RERUN:
        subprocess.run([sys.executable, "flower.py", *arguments, "--profile", PROFILE], cwd=ROOT, check=True)

def records(path):
    if path.exists():
        display(pd.read_csv(path))
    else:
        display(Markdown(f"Evidence unavailable for this profile: `{{path.name}}`."))

def chart(path):
    if path.exists():
        display(Image(filename=str(path), width=850))

def read(path):
    return read_json(path) if path.exists() else None
"""


def cells(profile):
    notebook_data = [
        ("01_Dataset_Exploration", "Dataset exploration",
         "Inspect the official class mapping, source dimensions, support and integrity before fitting models.",
         """
command("prepare")
summary = read(MANIFESTS / "dataset_summary.json")
print(summary)
chart(RESULTS / "figures" / "dataset_class_distribution.png")
chart(RESULTS / "figures" / "dataset_sample_grid.png")
if summary:
    display(Markdown(f"Training class support spans {summary['training_class_min']} to {summary['training_class_max']} images. Macro F1 gives the smallest classes the same metric weight as the largest classes."))
"""),
        ("02_Data_Preparation", "Reproducible data preparation",
         "Check the immutable manifests and verify that exact pixel hashes never cross partitions.",
         """
from src.data.prepare import validate_split, manifest
command("prepare")
splits = {name: manifest(name, "full") for name in ("train", "validation", "test")}
validate_split(splits)
print({name: len(rows) for name, rows in splits.items()})
display(pd.DataFrame(splits["train"]).head())
print(read(MANIFESTS / "dataset_summary.json")["quarantine_reasons"])
display(Markdown("The fixed seed and saved per-source indices make the stratified development split reproducible. Test labels are used only for final reporting."))
"""),
        ("03_Custom_CNN", "Custom CNN from scratch",
         "Compare matched runs with and without augmentation, and examine the learning-rate and weight-decay ablations.",
         "ARCH = 'custom_cnn'\n" + "{architecture}"),
        ("04_VGG_Transfer_Learning", "VGG16 transfer learning",
         "Use ImageNet VGG16 convolutional weights, global average pooling and a 104-class head. Fine-tune convolution 28 after training the frozen head.",
         "ARCH = 'vgg'\n" + "{architecture}"),
        ("05_ResNet_Transfer_Learning", "ResNet50 transfer learning",
         "Residual shortcuts preserve a path through each bottleneck. Fine-tuning releases layer4.2 and the changed output head.",
         "ARCH = 'resnet'\n" + "{architecture}"),
        ("06_GoogLeNet_Transfer_Learning", "GoogLeNet transfer learning",
         "Inception modules combine parallel paths with different receptive fields. The final Inception module is released during fine-tuning. Auxiliary heads are disabled.",
         "ARCH = 'googlenet'\n" + "{architecture}"),
        ("07_Qwen_VL_Zero_Shot", "Qwen2.5-VL zero-shot classification",
         "Compare a basic image prompt and a prompt that lists all 104 labels. Strict normalization accepts a complete matching label and counts invalid answers separately.",
         """
from src.inference.qwen import names_from_manifest, prompt_text
command("qwen")
labels = names_from_manifest()
print(prompt_text("A", labels), "\\nConstrained prompt labels:", len(labels))
value = read(RESULTS / "metrics" / "qwen_prompt_selection.json")
if value:
    display(pd.DataFrame(value["validation"]).T)
    display(Markdown(f"Validation selected prompt {value['prompt']}. Its revision and runtime are recorded in the model metadata."))
    chosen = RESULTS / "predictions" / ("qwen_validation_" + value["prompt"] + ".csv")
    display(pd.read_csv(chosen)[["actual_label", "predicted_label", "raw_response"]].head())
chart(RESULTS / "figures" / "qwen_prompt_macro_f1.png")
"""),
        ("08_Hyperparameter_Experiments", "Hyperparameter experiments",
         "Matched ablations vary learning rate or weight decay while holding stage, data and the other configuration values fixed.",
         """
from dataclasses import asdict
from src.experiments.registry import registry, log_dir
command("train")
planned = [asdict(run) for run in registry(PROFILE)]
display(pd.DataFrame(planned))
observed = []
for run in planned:
    hist = read(log_dir(PROFILE, "histories") / (run["id"] + ".json"))
    if hist:
        observed.append({"id": run["id"], "best_epoch": hist["best"]["epoch"], "macro_f1": hist["best"]["validation_macro_f1"], "seconds": hist["training_seconds"]})
if observed:
    display(pd.DataFrame(observed))
    metrics = pd.DataFrame(observed).set_index("id")["macro_f1"]
    winners = {}
    for arch in dict.fromkeys(run["architecture"] for run in planned):
        identifiers = [run["id"] for run in planned if run["architecture"] == arch and run["id"] in metrics]
        if identifiers:
            winners[arch] = metrics.loc[identifiers].idxmax()
    display(Markdown("Top observed validation macro-F1 runs by architecture: " + ", ".join(winners.values()) + "."))
chart(RESULTS / "figures" / "hyperparameter_comparison.png")
chart(RESULTS / "figures" / "augmentation_comparison.png")
"""),
        ("09_CNN_Ensemble", "CNN ensemble",
         "Compare hard, soft and validation-weighted soft voting using the same class-index order. The selected method combines four CNNs.",
         """
command("ensemble")
result = read(RESULTS / "metrics" / "ensemble_validation.json")
if result:
    display(pd.DataFrame(result["metrics"]).T)
    display(pd.DataFrame({"model": result["model_order"], "weight": result["weights"]}))
    display(Markdown(f"The validation-selected method is **{result['chosen_method']}**."))
chart(RESULTS / "figures" / "ensemble_methods.png")
"""),
        ("10_Final_Evaluation", "Final held-out evaluation",
         "The evaluation uses a validation-derived lock and a held-out manifest. Latency includes preprocessing and model execution for one warmed image at a time.",
         """
command("lock")
command("evaluate")
records(RESULTS / "metrics" / "final_comparison.csv")
table = read(RESULTS / "metrics" / "final_comparison.json")
if table and len(table) == 6 and all("macro_f1" in row for row in table):
    highest = max(table, key=lambda row: row["macro_f1"])
    display(Markdown(f"The highest held-out macro F1 in this run is {highest['model']} at {highest['macro_f1']:.2%}."))
for name in ["accuracy", "macro_f1", "inference_ms"]:
    chart(RESULTS / "figures" / f"final_{name}.png")
"""),
        ("11_Error_Analysis", "Classification error analysis",
         "Inspect directed confusion frequencies and review examples whose predicted classes did and did not match the supplied labels.",
         """
command("figures")
findings = read(RESULTS / "error_analysis" / "observed_confusions.json")
if findings:
    for model, value in findings.items():
        display(Markdown(f"### {model}"))
        display(pd.DataFrame(value["most_confused"]))
        chart(RESULTS / "confusion_matrices" / f"{model}_focused_matrix.png")
    for group in findings.get("ensemble", {}).get("visual_review", []):
        display(Markdown(group["observation"]))
chart(RESULTS / "error_analysis" / "ensemble_visual_review.png")
chart(RESULTS / "error_analysis" / "ensemble_correct.png")
chart(RESULTS / "error_analysis" / "ensemble_incorrect.png")
"""),
        ("12_Inference_Demo", "Run image inference",
         "Run a validation image through the selected CNN ensemble or choose another image and model.",
         """
from src.inference.demo import predict
from src.data.prepare import image_for, image_root, manifest
example = manifest("validation", "full")[0]
sample = image_root() / example["path"]
display(image_for(sample))
if (RESULTS / "selection.json").is_file():
    configured_image = os.environ.get("FLOWER_DEMO_IMAGE")
    output = predict(Path(configured_image) if configured_image else sample, PROFILE, os.environ.get("FLOWER_DEMO_MODEL", "ensemble"))
    display(output)
else:
    print("The model-selection lock is pending.")
"""),
    ]
    architecture = """
command("train", "--architectures", ARCH)
from src.experiments.registry import registry, log_dir
rows = []
for run in registry(PROFILE):
    if run.architecture == ARCH:
        history = read(log_dir(PROFILE, "histories") / (run.id + ".json"))
        if history:
            rows.append({"experiment": run.id, "stage": run.stage, "lr": run.learning_rate, "weight_decay": run.weight_decay,
                         "best_epoch": history["best"]["epoch"], "validation_macro_f1": history["best"]["validation_macro_f1"],
                         "parameters": history["parameters"], "trainable_parameters": sum(history["trainable"].values()),
                         "seconds": history["training_seconds"]})
if rows:
    display(pd.DataFrame(rows))
    winner = max(rows, key=lambda row: row["validation_macro_f1"])
    display(Markdown(f"Best observed validation macro F1 for this architecture: {winner['validation_macro_f1']:.2%} ({winner['experiment']})."))
else:
    print("Measured training histories for this architecture are pending.")
chart(RESULTS / "figures" / "cnn_accuracy_curves.png")
chart(RESULTS / "figures" / "cnn_loss_curves.png")
"""
    for stem, title, explanation, code in notebook_data:
        code = code.replace("{architecture}", architecture)
        yield stem, nbf.v4.new_notebook(cells=[
            nbf.v4.new_markdown_cell(f"# {title}\n\n{explanation}\n\nExecution profile defaults to **{profile}**. Set `FLOWER_DATA` to the instructor data directory. Set `FLOWER_RERUN=1` to rerun the stage."),
            nbf.v4.new_code_cell(dedent(BOOTSTRAP).format(profile=profile).strip()),
            nbf.v4.new_code_cell(dedent(code).strip()),
        ], metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})


def build(profile="full"):
    notebooks = ROOT / "notebooks"
    notebooks.mkdir(exist_ok=True)
    comparison = ROOT / "results" / profile / "metrics" / "final_comparison.json"
    comparison_sha256 = fingerprint(comparison) if comparison.exists() else None
    os.environ.setdefault("IPYTHONDIR", str(ROOT / ".cache" / "ipython"))
    kernels = ROOT / ".cache" / "notebook-kernel"
    install_kernel(prefix=str(kernels), kernel_name="python3")
    runtime_path = kernels / "share" / "jupyter"
    os.environ["JUPYTER_PATH"] = os.pathsep.join([str(runtime_path), os.environ.get("JUPYTER_PATH", "")]).rstrip(os.pathsep)
    for stem, nb in cells(profile):
        nb.metadata["flower104"] = {"profile": profile, "comparison_sha256": comparison_sha256}
        client = NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}})
        client.execute()
        nbf.write(nb, notebooks / f"{stem}.ipynb")
        print(f"Executed {stem}", flush=True)
