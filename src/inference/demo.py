import os
from pathlib import Path

from src.data.prepare import image_for
from src.evaluation.benchmark import loaded_models, predict_cnn
from src.evaluation.ensemble import combine
from src.experiments.registry import ARCHITECTURES, output_dir
from src.inference.qwen import QwenClassifier, names_from_manifest, parse_response
from src.training.engine import initialize_runtime
from src.utils.io import read_json


def predict(image_path, profile, model_name):
    names = names_from_manifest()
    image = image_for(Path(image_path) if isinstance(image_path, (str, os.PathLike)) else image_path)
    lock = read_json(output_dir(profile) / "selection.json")
    if model_name == "qwen":
        os.environ["FLOWER_QWEN_BACKEND"] = lock["qwen"]["backend"]
        os.environ["FLOWER_QWEN_REVISION"] = lock["qwen"]["revision"]
        classifier = QwenClassifier(names)
        if classifier.revision != lock["qwen"]["revision"]:
            raise ValueError("Set FLOWER_QWEN_REVISION to the locked Qwen revision")
        responses, elapsed = classifier.infer([image], lock["qwen"]["prompt"])
        choice = parse_response(responses[0], names)
        return {"label": names[choice] if choice >= 0 else "[invalid]", "inference_ms": elapsed, "raw_response": responses[0]}
    device = initialize_runtime()
    arrays, elapsed = [], 0
    if model_name in ARCHITECTURES:
        from src.data.tensors import Preprocess
        from src.experiments.registry import registry
        from src.training.engine import from_checkpoint
        from src.utils.io import ROOT
        selected = lock["cnn"][model_name]
        run = next(run for run in registry(profile) if run.id == selected["experiment"]["id"])
        model, _ = from_checkpoint(run, ROOT / selected["checkpoint"], device)
        vector, elapsed = predict_cnn(model, Preprocess(model_name, run.image_size, device), image, device)
        choice = vector.argmax()
    else:
        from time import perf_counter
        for _, model, preprocess in loaded_models(profile, lock["cnn"], device):
            vector, duration = predict_cnn(model, preprocess, image, device)
            arrays.append(vector)
            elapsed += duration
        start = perf_counter()
        choice, vector = combine(arrays, lock["ensemble"]["chosen_method"], lock["ensemble"]["weights"])
        elapsed += (perf_counter() - start) * 1000
    return {"label": names[choice], "confidence": float(vector[choice]), "inference_ms": elapsed,
            "top_five": [(names[i], float(vector[i])) for i in vector.argsort()[-5:][::-1]]}
