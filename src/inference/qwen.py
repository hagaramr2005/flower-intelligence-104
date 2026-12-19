import base64
import hashlib
import json
import os
import re
import unicodedata
from io import BytesIO
from pathlib import Path
from time import perf_counter
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

from src.data.prepare import image_for, image_root, manifest, manifest_path
from src.evaluation.metrics import scores
from src.experiments.registry import output_dir
from src.utils.io import ROOT, fingerprint, read_json, write_csv, write_json

MODEL_ID = "unsloth/Qwen2.5-VL-3B-Instruct-bnb-4bit"
BASE_MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
OLLAMA_ID = "qwen2.5vl:3b"
PROMPTS = {
    "A": "Identify the flower species visible in this image. Return only its class name.",
    "B": (
        "Identify the flower species visible in this image. "
        "Choose the single best matching label from the allowed list below and copy it verbatim. "
        "Return ONLY the exact label text with no punctuation, quotes, or explanation.\n"
        "You are an expert botanist. Carefully examine the flower's petal shape, petal count, color pattern, center structure, and leaves. "
        "Choose the single best matching species from the allowed list below and copy its label verbatim. "
        "Output ONLY the exact label text with no quotes, punctuation, or explanation.\n"
        "Allowed labels:\n{labels}"
    ),
}
GENERATION = {"do_sample": False, "max_new_tokens": 16, "use_cache": True}
MIN_PIXELS = 4 * 28 * 28
MAX_PIXELS = 256 * 28 * 28


def normalize(text):
    clean = unicodedata.normalize("NFKC", text).casefold().strip()
    clean = clean.replace("’", "'").replace("‘", "'").replace("–", "-").replace("—", "-")
    clean = clean.strip(" \"'\u201c\u201d`*.;:")
    clean = re.sub(r"\s+", " ", clean)
    return clean


def parse_response(response, names):
    lookup = {normalize(label): idx for idx, label in enumerate(names)}
    if len(lookup) != len(names):
        raise ValueError("The normalized labels are ambiguous")
    return lookup.get(normalize(response), -1)


def prompt_text(prompt, names):
    return PROMPTS[prompt].format(labels="\n".join(names))
    return PROMPTS[prompt].format(labels="\n".join(sorted(names)))


class TransformersQwen:
    def __init__(self, names):
        import torch
        import transformers
        from huggingface_hub import HfApi
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

        if not torch.cuda.is_available():
            raise RuntimeError("The selected 4-bit Qwen vision checkpoint requires CUDA for this benchmark")
        self.torch = torch
        self.names = names
        self.device = "cuda:0"
        self.model_id = os.environ.get("FLOWER_QWEN_MODEL", MODEL_ID)
        self.base_model_id = os.environ.get("FLOWER_QWEN_BASE_MODEL", BASE_MODEL_ID)
        self.cache = Path(os.environ.get("HF_HOME", ROOT / ".cache" / "hf")) / "hub"
        revision_path = ROOT / ".cache" / "qwen_revision.txt"
        self.revision = os.environ.get("FLOWER_QWEN_REVISION") or (
            revision_path.read_text().strip() if revision_path.exists() else HfApi().model_info(self.model_id).sha
        )
        kwargs = {"revision": self.revision, "cache_dir": str(self.cache)}
        self.processor = AutoProcessor.from_pretrained(self.model_id, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS, **kwargs)
        self.processor.tokenizer.padding_side = "left"
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        dtype_kwarg = {"dtype": dtype} if int(transformers.__version__.split(".")[0]) >= 5 else {"torch_dtype": dtype}
        if "bnb-4bit" not in self.model_id.lower() and "awq" not in self.model_id.lower():
            dtype_kwarg["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True
            )
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_id, device_map={"": 0}, attn_implementation="sdpa", **dtype_kwarg, **kwargs
        ).eval()
        snapshot = self.cache / ("models--" + self.model_id.replace("/", "--")) / "snapshots" / self.revision
        self.metadata = {
            "model_id": self.model_id, "base_model_id": self.base_model_id, "revision": self.revision, "dtype": str(dtype),
            "weight_quantization": "bitsandbytes NF4 4-bit", "generation": GENERATION, "attention": "sdpa",
            "processor_id": self.model_id, "min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS,
            "padding_side": "left", "transformers": transformers.__version__,
            "image_processor": type(self.processor.image_processor).__name__,
            "chat_template_sha256": hashlib.sha256(str(self.processor.chat_template).encode()).hexdigest(),
            "model_bytes": sum(file.stat().st_size for file in snapshot.glob("*.safetensors")),
            "parameters": sum(parameter.numel() for parameter in self.model.parameters()),
            "gpu": torch.cuda.get_device_name(0), "gpu_vram_bytes": torch.cuda.get_device_properties(0).total_memory,
            "backend": "transformers", "gpu_memory_measurement": "peak torch CUDA allocated bytes",
        }

    def start_measurement(self):
        self.torch.cuda.reset_peak_memory_stats()

    def memory(self):
        return self.torch.cuda.max_memory_allocated()

    def close(self):
        del self.model
        self.torch.cuda.empty_cache()

    def infer(self, images, prompt):
        text = prompt_text(prompt, self.names)
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        self.torch.cuda.synchronize()
        start = perf_counter()
        formatted = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[formatted] * len(images), images=images, padding=True, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, **GENERATION)
        new_tokens = output[:, inputs["input_ids"].shape[1]:]
        raw = self.processor.batch_decode(new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        self.torch.cuda.synchronize()
        elapsed = (perf_counter() - start) * 1000
        return raw, elapsed


class OllamaQwen:
    options = {"temperature": 0, "seed": 104, "num_predict": 16, "num_ctx": 2048}
    max_batch = 1

    def __init__(self, names):
        self.names = names
        self.client = build_opener(ProxyHandler({}))
        self.memory_bytes = 0
        self.model_id = os.environ.get("FLOWER_QWEN_OLLAMA_MODEL", OLLAMA_ID)
        self.base_model_id = os.environ.get("FLOWER_QWEN_BASE_MODEL", BASE_MODEL_ID)
        listing = self.request("/api/tags")
        available = next((row for row in listing["models"] if row["name"] == self.model_id), None)
        if available is None:
            raise RuntimeError(f"The local Ollama server does not have {self.model_id}")
        info = self.request("/api/show", {"model": self.model_id})
        if "vision" not in info.get("capabilities", []):
            raise ValueError("The installed Ollama checkpoint does not advertise image support")
        self.revision = available["digest"]
        requested = os.environ.get("FLOWER_QWEN_REVISION")
        if requested and requested != self.revision:
            raise ValueError("The installed Ollama model digest differs from FLOWER_QWEN_REVISION")
        self.metadata = {
            "model_id": self.model_id, "base_model_id": self.base_model_id, "revision": self.revision, "backend": "ollama",
            "weight_quantization": info["details"]["quantization_level"], "processor_id": self.model_id,
            "processor": "Ollama bundled vision projector and image processor, original RGB encoded lossless PNG",
            "chat_template_sha256": hashlib.sha256(info.get("template", "").encode()).hexdigest(),
            "runtime_version": self.request("/api/version")["version"], "generation": self.options,
            "model_bytes": available["size"], "gpu_memory_measurement": "Ollama model residency in VRAM in bytes",
            "model_info": info.get("model_info", {}), "prompt_role": "system",
            "parameters": info.get("model_info", {}).get("general.parameter_count"),
        }

    def request(self, path, payload=None):
        encoded = None if payload is None else json.dumps(payload).encode("utf-8")
        request = Request("http://127.0.0.1:11434" + path, data=encoded, headers={"Content-Type": "application/json"})
        try:
            with self.client.open(request, timeout=240) as response:
                return json.load(response)
        except URLError as error:
            raise RuntimeError(f"Local Ollama request failed for {path}: {error}") from error

    def infer(self, images, prompt):
        if len(images) != 1:
            raise ValueError("Ollama timing uses exactly one image per request")
        start = perf_counter()
        buffer = BytesIO()
        images[0].save(buffer, format="PNG", compress_level=1)
        payload = {
            "model": self.model_id, "stream": False, "keep_alive": "20m", "options": self.options,
            "messages": [{"role": "system", "content": prompt_text(prompt, self.names)},
                         {"role": "user", "content": "Classify this image.",
                          "images": [base64.b64encode(buffer.getvalue()).decode("ascii")]}],
        }
        response = self.request("/api/chat", payload)
        return [response["message"]["content"]], (perf_counter() - start) * 1000

    def start_measurement(self):
        self.memory_bytes = 0
        for model in self.request("/api/ps")["models"]:
            if model["name"] == self.model_id:
                self.memory_bytes = model.get("size_vram", 0)

    def memory(self):
        return self.memory_bytes

    def close(self):
        self.request("/api/generate", {"model": self.model_id, "keep_alive": 0, "stream": False})


def QwenClassifier(names):
    backend = os.environ.get("FLOWER_QWEN_BACKEND", "ollama")
    if backend == "llama_cpp":
        from src.inference.llama_vision import LlamaVisionQwen

        return LlamaVisionQwen(names)
    if backend == "ollama":
        return OllamaQwen(names)
    if backend == "transformers":
        return TransformersQwen(names)
    raise ValueError(f"Unknown Qwen backend {backend}")


def names_from_manifest():
    mapping = read_json(ROOT / "data" / "manifests" / "idx_to_class.json")
    return [mapping[str(index)] for index in range(len(mapping))]


def run_prompt(profile, split, prompt, classifier):
    if split == "test":
        lock = read_json(output_dir(profile) / "selection.json")
        if lock["qwen"]["prompt"] != prompt or lock["qwen"]["revision"] != classifier.revision:
            raise ValueError("Qwen test must use the prompt and revision locked on validation")
        if "runtime" in lock["qwen"] and lock["qwen"]["runtime"] != classifier.metadata:
            raise ValueError("Qwen test runtime and processor settings differ from the validation lock")
    root = image_root()
    rows = manifest(split, profile)
    target = output_dir(profile) / "predictions" / f"qwen_{split}_{prompt}"
    target.parent.mkdir(parents=True, exist_ok=True)
    journal = target.with_suffix(".jsonl")
    metadata_path = target.with_suffix(".json")
    batch = 1 if split == "test" else int(os.environ.get("FLOWER_QWEN_VALIDATION_BATCH", "6"))
    batch = min(batch, getattr(classifier, "max_batch", batch))
    if profile == "smoke":
        batch = min(batch, 3)
    configuration = {**classifier.metadata, "prompt": prompt, "prompt_text": prompt_text(prompt, classifier.names),
                     "requested_batch": batch, "manifest": fingerprint(manifest_path(split, profile))}
    if metadata_path.exists() and read_json(metadata_path) != configuration:
        raise ValueError(f"Inference configuration changed for {target.name}")
    write_json(metadata_path, configuration)
    predictions = []
    if journal.exists():
        # Recover a partial final line if a process was interrupted during the write.
        with journal.open("rb+") as stream:
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    if stream.read():
                        raise ValueError("Malformed Qwen prediction journal")
                    stream.seek(-len(line), os.SEEK_CUR)
                    stream.truncate()
                    break
                predictions.append(json.loads(line))
    if [p["image_id"] for p in predictions] != [r["image_id"] for r in rows[:len(predictions)]]:
        raise ValueError("Qwen journal is not aligned with the current manifest")
    if len(predictions) < len(rows):
        with journal.open("a", encoding="utf-8") as handle:
            warm_row = manifest("validation", profile)[0]
            warm = image_for(root / warm_row["path"])
            for _ in range(3):
                classifier.infer([warm], prompt)
            classifier.start_measurement()
            import torch
            index = len(predictions)
            while index < len(rows):
                group = rows[index:index + batch]
                images = [image_for(root / row["path"]) for row in group]
                try:
                    raw, elapsed = classifier.infer(images, prompt)
                except torch.OutOfMemoryError:
                    if batch == 1:
                        raise
                    batch = max(1, batch // 2)
                    torch.cuda.empty_cache()
                    continue
                for row, answer in zip(group, raw, strict=True):
                    predicted = parse_response(answer, classifier.names)
                    actual = int(row["label"]) if row["label"] else None
                    record = {
                        "image_id": row["image_id"], "actual_index": actual, "actual_label": row["class_name"],
                        "predicted_index": predicted, "predicted_label": classifier.names[predicted] if predicted >= 0 else "[invalid]",
                        "confidence": None, "correct": actual == predicted if actual is not None else None,
                        "inference_ms": elapsed / len(group), "batch_size": len(group), "model": classifier.metadata["model_id"],
                        "raw_response": answer, "path": row["path"], "gpu_memory_bytes": classifier.memory(),
                    }
                    predictions.append(record)
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                index += len(group)
                if index % 120 < len(group) or index == len(rows):
                    print(f"{profile} Qwen {split} prompt {prompt}: {index}/{len(rows)}", flush=True)
    write_csv(target.with_suffix(".csv"), predictions)
    actual = [p["actual_index"] for p in predictions]
    if any(label is None for label in actual):
        measured = {"images": len(actual), "invalid_rate": sum(p["predicted_index"] < 0 for p in predictions) / len(actual)}
    else:
        measured, _ = scores(actual, [p["predicted_index"] for p in predictions])
    measured["inference_ms"] = sum(p["inference_ms"] for p in predictions) / len(predictions)
    measured["gpu_memory_bytes"] = max(p["gpu_memory_bytes"] for p in predictions)
    measured["gpu_memory_measurement"] = classifier.metadata["gpu_memory_measurement"]
    measured["model_bytes"] = classifier.metadata["model_bytes"]
    if classifier.metadata["parameters"] is not None:
        measured["parameters"] = classifier.metadata["parameters"]
    measured["model_id"] = classifier.metadata["model_id"]
    measured["revision"] = classifier.revision
    measured["prompt"] = prompt
    write_json(output_dir(profile) / "metrics" / f"qwen_{split}_{prompt}.json", measured)
    return measured


def validate_prompts(profile):
    classifier = QwenClassifier(names_from_manifest())
    write_json(output_dir(profile) / "qwen_config.json", classifier.metadata)
    try:
        results = {prompt: run_prompt(profile, "validation", prompt, classifier) for prompt in PROMPTS}
    finally:
        classifier.close()
    best = max(results, key=lambda p: (results[p]["macro_f1"], results[p]["accuracy"], p == "B"))
    write_json(output_dir(profile) / "metrics" / "qwen_prompt_selection.json",
               {"prompt": best, "revision": classifier.revision, "backend": classifier.metadata["backend"],
                "validation": results})


def refresh_qwen_only(profile="full"):
    """Run Qwen validation (A/B), lock the winning prompt in selection.json without touching CNNs,
    evaluate on test, and update only the Qwen row in final_comparison.{csv,json}."""
    import numpy as np
    from src.utils.io import read_csv

    target = output_dir(profile)
    names = names_from_manifest()
    classifier = QwenClassifier(names)
    write_json(target / "qwen_config.json", classifier.metadata)
    try:
        val_results = {prompt: run_prompt(profile, "validation", prompt, classifier) for prompt in PROMPTS}
        best = max(val_results, key=lambda p: (val_results[p]["macro_f1"], val_results[p]["accuracy"], p == "B"))
        selection_payload = {
            "prompt": best, "revision": classifier.revision, "backend": classifier.metadata["backend"],
            "validation": val_results,
        }
        write_json(target / "metrics" / "qwen_prompt_selection.json", selection_payload)

        lock_path = target / "selection.json"
        lock = read_json(lock_path)
        lock["qwen"] = {**selection_payload, "runtime": classifier.metadata}
        write_json(lock_path, lock)

        test_metrics = run_prompt(profile, "test", best, classifier)
    finally:
        classifier.close()

    records = read_csv(target / "predictions" / f"qwen_test_{best}.csv")
    actual = [int(row["actual_index"]) for row in records]
    predicted = [int(row["predicted_index"]) for row in records]
    measured, per_class = scores(actual, predicted)
    write_csv(target / "metrics" / "qwen_per_class.csv",
              [{"class": name, **{key: values[i].item() for key, values in per_class.items()}}
               for i, name in enumerate(names)])
    timings = [float(row["inference_ms"]) for row in records]
    qwen_row = {
        "system": "qwen", "model": "Qwen2.5-VL", **measured,
        "inference_ms": float(np.mean(timings)), "median_inference_ms": float(np.median(timings)),
        "model_id": test_metrics["model_id"], "revision": test_metrics["revision"], "prompt": best,
        "gpu_memory_bytes": test_metrics["gpu_memory_bytes"],
        "gpu_memory_measurement": test_metrics["gpu_memory_measurement"],
        "model_bytes": test_metrics["model_bytes"],
    }
    if "parameters" in test_metrics:
        qwen_row["parameters"] = test_metrics["parameters"]

    final_path = target / "metrics" / "final_comparison.json"
    rows = read_json(final_path)
    updated = [qwen_row if row["system"] == "qwen" else row for row in rows]
    if not any(row["system"] == "qwen" for row in updated):
        updated.append(qwen_row)
    write_json(final_path, updated)
    write_csv(target / "metrics" / "final_comparison.csv", updated, list(dict.fromkeys(k for r in updated for k in r)))
    return val_results, test_metrics
