import gc
import math
import os
import platform
import random
import shutil
from dataclasses import asdict
from time import perf_counter

import numpy as np
import psutil
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader

from src.data.tensors import FlowerDataset, Preprocess
from src.evaluation.metrics import scores
from src.experiments.registry import LEGACY, checkpoint_dir, log_dir, save_registry
from src.models.cnn import make_with_base, configure, matches, prefixes, tensor_layout, training_mode
from src.utils.io import ROOT, fingerprint, read_json, write_json


def initialize_runtime():
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("high")
    return torch.device(os.environ.get("FLOWER_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))


def hardware(device):
    result = {"os": platform.platform(), "python": platform.python_version(), "cpu": platform.processor(),
              "logical_cpu_count": psutil.cpu_count(), "physical_cpu_count": psutil.cpu_count(logical=False),
              "ram_bytes": psutil.virtual_memory().total, "ram_available_bytes": psutil.virtual_memory().available,
              "disk_free_bytes": shutil.disk_usage(ROOT).free, "torch": torch.__version__,
              "torchvision": torchvision.__version__, "torch_cuda": torch.version.cuda, "device": str(device),
              "cnn_amp": "float16" if device.type == "cuda" else "disabled",
              "cudnn_deterministic": torch.backends.cudnn.deterministic}
    if device.type == "cuda":
        info = torch.cuda.get_device_properties(device)
        result.update(gpu=info.name, vram_bytes=info.total_memory, cudnn=torch.backends.cudnn.version())
    return result


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_save(value, path):
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def make_loader(dataset, batch, seed, training, gpu):
    workers = int(os.environ.get("FLOWER_WORKERS", "0" if os.name == "nt" else "2"))
    # With memory-mapped pixels, a worker pool is optional and low RAM systems can use zero.
    return DataLoader(dataset, batch_size=batch, shuffle=training, generator=torch.Generator().manual_seed(seed),
                      pin_memory=gpu, num_workers=workers, persistent_workers=workers > 0)


def partial_state(model, run):
    if run.stage == "scratch":
        return model.state_dict()
    names = prefixes(run.architecture, run.stage)
    return {key: value for key, value in model.state_dict().items() if matches(key, names)}


def from_checkpoint(run, path, device):
    model = make_with_base(run.architecture, run.dropout)
    snapshot = torch.load(path, map_location="cpu", weights_only=False)
    if snapshot["config"]["id"] != run.id:
        raise ValueError("Checkpoint belongs to a different experiment")
    model.load_state_dict(snapshot["model"], strict=run.stage == "scratch")
    return model.to(device=device, memory_format=tensor_layout(run.architecture)).eval(), snapshot


def scheduled_rate(run, progress):
    """Learning rate at `progress` (0..1) of the whole run. Stateless, so resuming needs no scheduler state."""
    if run.schedule != "cosine":
        return run.learning_rate
    warmup = 0.05
    if progress < warmup:
        return run.learning_rate * max(progress / warmup, 0.05)
    cosine = 0.5 * (1 + math.cos(math.pi * min(1.0, (progress - warmup) / (1 - warmup))))
    return run.learning_rate * (0.01 + 0.99 * cosine)


def pass_data(model, loader, preprocessor, device, optimizer=None, scaler=None, augment=False, accumulation=1,
              rate=None, smoothing=0.0):
    is_training = optimizer is not None
    loss_fn = nn.CrossEntropyLoss(label_smoothing=smoothing if is_training else 0.0)
    losses = []
    actual, predicted = [], []
    if is_training:
        optimizer.zero_grad(set_to_none=True)
    for index, (images, labels) in enumerate(loader):
        inputs = preprocessor(images, training=is_training and augment)
        labels = labels.to(device, non_blocking=True)
        with torch.set_grad_enabled(is_training), torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(inputs)
            loss = loss_fn(logits, labels)
        if is_training:
            first_sample = (index // accumulation) * accumulation * loader.batch_size
            samples_in_update = min(accumulation * loader.batch_size, len(loader.dataset) - first_sample)
            scaler.scale(loss * (len(labels) / samples_in_update)).backward()
            if (index + 1) % accumulation == 0 or index + 1 == len(loader):
                if rate is not None:
                    for group in optimizer.param_groups:
                        group["lr"] = rate((index + 1) / len(loader))
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        # Logged loss is always plain cross-entropy so curves stay comparable across smoothing settings.
        losses.append(nn.functional.cross_entropy(logits.detach().float(), labels, reduction="sum"))
        actual.append(labels.detach())
        predicted.append(logits.detach().argmax(1))
    measured, _ = scores(torch.cat(actual).cpu().numpy(), torch.cat(predicted).cpu().numpy())
    measured["loss"] = float(torch.stack(losses).sum().item() / len(loader.dataset))
    return measured


def train_one(run, profile, datasets, device):
    folder = checkpoint_dir(profile, run)
    folder.mkdir(parents=True, exist_ok=True)
    history_path = log_dir(profile, "histories") / f"{run.id}.json"
    logger = log_dir(profile, "logs") / f"{run.id}.json"
    files = sorted(folder.glob("epoch-*.pt"))
    dataset_fingerprints = {split: fingerprint(ROOT / "data" / "manifests" / f"{split}_manifest.csv")
                            for split in ("train", "validation")}
    snapshot = torch.load(files[-1], map_location="cpu", weights_only=False) if files else None
    # Checkpoints written before the schedule fields existed lack them; fill in their legacy defaults.
    if snapshot and ({**LEGACY, **snapshot["config"]} != asdict(run) or snapshot["dataset"] != dataset_fingerprints):
        raise ValueError(f"{run.id} checkpoint registry or dataset changed")
    if snapshot and snapshot["epoch"] == run.epochs:
        publish_state(run, profile, snapshot, folder, history_path, logger)
        return

    seed_all(run.seed)
    model = make_with_base(run.architecture, run.dropout)
    if snapshot:
        model.load_state_dict(snapshot["model"], strict=run.stage == "scratch")
    elif run.parent:
        parent = folder.parent / run.parent
        choice = read_json(parent / "best.json")
        model.load_state_dict(torch.load(parent / choice["file"], map_location="cpu", weights_only=False)["model"], strict=False)
    configure(model, run.architecture, run.stage)
    layout = tensor_layout(run.architecture)
    model = model.to(device=device, memory_format=layout)
    parameters = [value for value in model.parameters() if value.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=run.learning_rate, weight_decay=run.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    if snapshot:
        optimizer.load_state_dict(snapshot["optimizer"])
        scaler.load_state_dict(snapshot["scaler"])
    history = snapshot["history"] if snapshot else []
    batch_size = snapshot["microbatch"] if snapshot else run.batch_size
    retry = folder / "batch_retry.json"
    if retry.exists():
        batch_size = min(batch_size, read_json(retry)["microbatch"])
    processor = Preprocess(run.architecture, run.image_size, device)
    for epoch in range(len(history) + 1, run.epochs + 1):
        start = perf_counter()
        seed_all(run.seed + epoch)
        write_json(logger, {"status": "running", "epoch": epoch, "config": asdict(run)})
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        training_mode(model, run.architecture, run.stage)
        rate = None if run.schedule == "constant" else (
            lambda fraction, epoch=epoch: scheduled_rate(run, (epoch - 1 + fraction) / run.epochs))
        try:
            train_loader = make_loader(datasets["train"], batch_size, run.seed + epoch, True, device.type == "cuda")
            train = pass_data(model, train_loader, processor, device, optimizer, scaler, run.augmentation,
                              accumulation=max(1, run.batch_size // batch_size),
                              rate=rate, smoothing=run.label_smoothing)
            model.eval()
            with torch.inference_mode():
                val_loader = make_loader(datasets["validation"], batch_size, run.seed, False, device.type == "cuda")
                val = pass_data(model, val_loader, processor, device)
        except torch.OutOfMemoryError as error:
            if batch_size <= 2:
                raise
            raise RetryBatch(batch_size // 2) from error
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        history.append({"epoch": epoch, "train_loss": train["loss"], "validation_loss": val["loss"],
                        "train_accuracy": train["accuracy"], "validation_accuracy": val["accuracy"],
                        "validation_macro_f1": val["macro_f1"], "seconds": perf_counter() - start,
                        "gpu_peak_allocated_bytes": peak, "microbatch": batch_size,
                        "tensor_layout": "NCHW" if layout == torch.contiguous_format else "channels-last"})
        record = {"epoch": epoch, "config": asdict(run), "dataset": dataset_fingerprints, "model": partial_state(model, run),
                  "optimizer": optimizer.state_dict(), "scheduler": None, "scaler": scaler.state_dict(),
                  "history": history, "microbatch": batch_size, "torch_rng": torch.get_rng_state(),
                  "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                  "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
                  "parameters": sum(value.numel() for value in model.parameters()),
                  "trainable": {name: value.numel() for name, value in model.named_parameters() if value.requires_grad}}
        atomic_save(record, folder / f"epoch-{epoch:03d}.pt")
        publish_state(run, profile, record, folder, history_path, logger)
        print(f"{profile} {run.id} epoch {epoch}/{run.epochs}  val acc {val['accuracy']:.4f}  F1 {val['macro_f1']:.4f}  {history[-1]['seconds']:.1f}s", flush=True)


def publish_state(run, profile, state, folder, history_path, logger):
    history = state["history"]
    best = max(history, key=lambda row: (row["validation_macro_f1"], row["validation_accuracy"], -row["epoch"]))
    filename = f"epoch-{best['epoch']:03d}.pt"
    write_json(folder / "best.json", {"file": filename, **best})
    write_json(folder / "latest.json", {"file": f"epoch-{state['epoch']:03d}.pt", "epoch": state["epoch"]})
    write_json(history_path, {"experiment": asdict(run), "epochs": history,
                             "best": best, "checkpoint": (folder / filename).relative_to(ROOT).as_posix(),
                             "training_seconds": sum(row["seconds"] for row in history),
                             "parameters": state["parameters"], "trainable": state["trainable"]})
    write_json(logger, {"status": "completed" if len(history) == run.epochs else "in progress",
                        "config": asdict(run), "best_epoch": best["epoch"], "last_epoch": len(history)})


class RetryBatch(RuntimeError):
    pass


def train(profile, architectures=None):
    device = initialize_runtime()
    torch.hub.set_dir(str(ROOT / ".cache" / "torch" / "hub"))
    runs = save_registry(profile)
    write_json(log_dir(profile, "logs") / "hardware.json", hardware(device))
    datasets = {split: FlowerDataset(split, profile) for split in ("train", "validation")}
    for run in runs:
        if architectures and run.architecture not in architectures:
            continue
        while True:
            try:
                train_one(run, profile, datasets, device)
                break
            except RetryBatch as error:
                reduced = int(error.args[0])
                write_json(checkpoint_dir(profile, run) / "batch_retry.json", {"microbatch": reduced})
            except Exception as error:
                write_json(log_dir(profile, "logs") / f"{run.id}.json",
                           {"status": "failed", "error": repr(error), "config": asdict(run)})
                raise
            gc.collect()
            torch.cuda.empty_cache()


def selected_cnn(profile):
    histories = log_dir(profile, "histories")
    selected = {}
    for run in save_registry(profile):
        result = read_json(histories / f"{run.id}.json")
        if len(result["epochs"]) != run.epochs:
            raise RuntimeError(f"{run.id} needs to finish before model selection")
        incumbent = selected.get(run.architecture)
        if incumbent is None or validation_key(result) > validation_key(incumbent):
            selected[run.architecture] = result
    return selected


def validation_key(history):
    return history["best"]["validation_macro_f1"], history["best"]["validation_accuracy"]