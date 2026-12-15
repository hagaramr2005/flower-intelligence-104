from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.prepare import image_for, image_root, manifest
from src.data.tensors import FlowerDataset, Preprocess, as_rgb
from src.evaluation.ensemble import MODES, combine
from src.evaluation.metrics import scores
from src.experiments.registry import ARCHITECTURES, DISPLAY, output_dir, registry
from src.inference.qwen import names_from_manifest
from src.models.cnn import base_path
from src.training.engine import from_checkpoint, hardware, initialize_runtime, selected_cnn
from src.utils.io import ROOT, fingerprint, read_csv, read_json, write_csv, write_json


def source_hashes():
    return {name: fingerprint(ROOT / "data" / "manifests" / name)
            for name in ("class_to_idx.json", "idx_to_class.json", "train_manifest.csv",
                         "validation_manifest.csv", "test_manifest.csv")}


def loaded_models(profile, selected, device):
    runs = {run.id: run for run in registry(profile)}
    for architecture in ARCHITECTURES:
        result = selected[architecture]
        run = runs[result["experiment"]["id"]]
        model, snapshot = from_checkpoint(run, ROOT / result["checkpoint"], device)
        processor = Preprocess(architecture, run.image_size, device)
        yield architecture, model, processor
        del snapshot


@torch.inference_mode()
def validate_ensemble(profile):
    device = initialize_runtime()
    chosen = selected_cnn(profile)
    dataset = FlowerDataset("validation", profile)
    batch = DataLoader(dataset, batch_size=24, shuffle=False, pin_memory=device.type == "cuda")
    probabilities = []
    actual = np.array([int(row["label"]) for row in dataset.rows])
    target = output_dir(profile) / "metrics"
    target.mkdir(parents=True, exist_ok=True)
    for arch, model, preprocess in loaded_models(profile, chosen, device):
        values = []
        for tensor, _ in batch:
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                out = model(preprocess(tensor))
            values.append(out.float().softmax(1).cpu().numpy())
        probabilities.append(np.concatenate(values))
    weights = np.array([chosen[arch]["best"]["validation_macro_f1"] for arch in ARCHITECTURES])
    if weights.sum() == 0:
        weights[:] = 1
    weights = weights / weights.sum()
    results = {}
    for method in MODES:
        predicted, _ = combine(probabilities, method, weights)
        results[method], _ = scores(actual, predicted)
    winner = max(MODES, key=lambda method: (results[method]["macro_f1"], results[method]["accuracy"]))
    np.savez_compressed(target / "ensemble_validation_probabilities.npz",
                        model_order=np.array(ARCHITECTURES), image_ids=np.array([row["image_id"] for row in dataset.rows]),
                        probability=np.asarray(probabilities), labels=actual)
    write_json(target / "ensemble_validation.json",
               {"model_order": ARCHITECTURES, "weights": weights.tolist(), "chosen_method": winner,
                "metrics": results, "cnn_checkpoints": {arch: chosen[arch]["checkpoint"] for arch in ARCHITECTURES}})


def freeze_selection(profile):
    output = output_dir(profile)
    cnn = selected_cnn(profile)
    ensemble = read_json(output / "metrics" / "ensemble_validation.json")
    if ensemble["cnn_checkpoints"] != {arch: cnn[arch]["checkpoint"] for arch in ARCHITECTURES}:
        raise ValueError("Ensemble validation was run with different CNN checkpoints")
    qwen = read_json(output / "metrics" / "qwen_prompt_selection.json")
    qwen["runtime"] = read_json(output / "qwen_config.json")
    lock = {"profile": profile, "selection_split": "validation", "dataset_sha256": source_hashes(),
            "cnn": cnn, "cnn_sha256": {arch: fingerprint(ROOT / cnn[arch]["checkpoint"]) for arch in ARCHITECTURES},
            "imagenet_base_sha256": {arch: fingerprint(base_path(arch)) for arch in ARCHITECTURES if arch != "custom_cnn"},
            "ensemble": ensemble, "qwen": qwen}
    path = output / "selection.json"
    if path.exists() and read_json(path) != lock:
        raise RuntimeError("Existing selection lock differs. Use a fresh results directory for a new study.")
    write_json(path, lock)
    return lock


def verify_lock(profile):
    lock = read_json(output_dir(profile) / "selection.json")
    if lock["dataset_sha256"] != source_hashes() or lock["profile"] != profile:
        raise RuntimeError("Dataset or profile changed after validation selection")
    for arch, result in lock["cnn"].items():
        if fingerprint(ROOT / result["checkpoint"]) != lock["cnn_sha256"][arch]:
            raise RuntimeError(f"Locked checkpoint changed for {arch}")
    for arch, sha256 in lock["imagenet_base_sha256"].items():
        if fingerprint(base_path(arch)) != sha256:
            raise RuntimeError(f"Locked ImageNet base changed for {arch}")
    return lock


def predict_cnn(model, preprocess, image, device):
    synchronize(device)
    start = perf_counter()
    tensor = torch.from_numpy(as_rgb(image).copy()).unsqueeze(0)
    processed = preprocess(tensor)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
        result = model(processed).float().softmax(1).cpu().numpy()[0]
    synchronize(device)
    return result, (perf_counter() - start) * 1000


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def packet(row, model, prediction, confidence, milliseconds, names):
    actual = int(row["label"]) if row["label"] else None
    return {"image_id": row["image_id"], "actual_index": actual, "actual_label": row["class_name"],
            "predicted_index": int(prediction), "predicted_label": names[prediction], "confidence": float(confidence),
            "correct": actual == prediction if actual is not None else None, "inference_ms": milliseconds,
            "model": model, "path": row["path"]}


def benchmark_cnns(profile):
    lock = verify_lock(profile)
    device = initialize_runtime()
    names = names_from_manifest()
    rows = manifest("test", profile)
    root = image_root()
    target = output_dir(profile)
    models = list(loaded_models(profile, lock["cnn"], device))
    predictions = {arch: [] for arch in (*ARCHITECTURES, "ensemble")}
    warm = image_for(root / manifest("validation", profile)[0]["path"])
    for _ in range(8):
        for _, model, preprocess in models:
            predict_cnn(model, preprocess, warm, device)
    for index, row in enumerate(rows, 1):
        image = image_for(root / row["path"])
        probabilities, durations = [], []
        for arch, model, preprocess in models:
            vector, elapsed = predict_cnn(model, preprocess, image, device)
            prediction = int(vector.argmax())
            probabilities.append(vector)
            durations.append(elapsed)
            predictions[arch].append(packet(row, arch, prediction, vector[prediction], elapsed, names))
        start = perf_counter()
        predicted, ensemble = combine(probabilities, lock["ensemble"]["chosen_method"], lock["ensemble"]["weights"])
        total = sum(durations) + (perf_counter() - start) * 1000
        predictions["ensemble"].append(packet(row, "ensemble", int(predicted), ensemble[predicted], total, names))
        if index % 500 == 0 or index == len(rows):
            print(f"{profile} CNN test: {index}/{len(rows)}", flush=True)
    for key, table in predictions.items():
        write_csv(target / "predictions" / f"{key}_test.csv", table)
    write_json(target / "metrics" / "cnn_test_hardware.json", hardware(device))


def collect_test(profile):
    lock = verify_lock(profile)
    target = output_dir(profile)
    names = names_from_manifest()
    rows = []
    for system in (*ARCHITECTURES, "qwen", "ensemble"):
        stem = f"qwen_test_{lock['qwen']['prompt']}" if system == "qwen" else f"{system}_test"
        prediction_file = target / "predictions" / (stem + ".csv")
        if not prediction_file.exists():
            continue
        records = read_csv(prediction_file)
        actual_ids = [row["image_id"] for row in manifest("test", profile)]
        if [row["image_id"] for row in records] != actual_ids:
            raise ValueError(f"Test predictions for {system} are incomplete or out of order")
        actual = [int(row["actual_index"]) for row in records if row["actual_index"]]
        result = {"images": len(records), "invalid_rate": sum(int(row["predicted_index"]) < 0 for row in records) / len(records)}
        if len(actual) == len(records):
            result, per_class = scores(actual, [int(row["predicted_index"]) for row in records])
            write_csv(target / "metrics" / f"{system}_per_class.csv",
                      [{"class": name, **{key: values[index].item() for key, values in per_class.items()}}
                       for index, name in enumerate(names)])
        timings = [float(row["inference_ms"]) for row in records]
        record = {"system": system, "model": DISPLAY[system], **result,
                  "inference_ms": float(np.mean(timings)), "median_inference_ms": float(np.median(timings))}
        if system in lock["cnn"]:
            cnn = lock["cnn"][system]
            record.update(parameters=cnn["parameters"], training_seconds=cnn["training_seconds"],
                          experiment_id=cnn["experiment"]["id"], checkpoint=cnn["checkpoint"])
            record["model_bytes"] = (ROOT / cnn["checkpoint"]).stat().st_size
            if system != "custom_cnn":
                record["model_bytes"] += base_path(system).stat().st_size
        elif system == "qwen":
            qwen = read_json(target / "metrics" / f"{stem}.json")
            record.update(model_id=qwen["model_id"], revision=qwen["revision"], prompt=qwen["prompt"],
                          gpu_memory_bytes=qwen["gpu_memory_bytes"],
                          gpu_memory_measurement=qwen["gpu_memory_measurement"], model_bytes=qwen["model_bytes"])
            if "parameters" in qwen:
                record["parameters"] = qwen["parameters"]
        else:
            components = [row for row in rows if row["system"] in ARCHITECTURES]
            record.update(method=lock["ensemble"]["chosen_method"],
                          parameters=sum(row["parameters"] for row in components),
                          model_bytes=sum(row["model_bytes"] for row in components))
        rows.append(record)
    if rows:
        write_csv(target / "metrics" / "final_comparison.csv", rows, list(dict.fromkeys(k for row in rows for k in row)))
        write_json(target / "metrics" / "final_comparison.json", rows)
    return rows
