from dataclasses import asdict, dataclass, replace

from src.utils.io import ROOT, SEED, write_json

ARCHITECTURES = ("custom_cnn", "vgg", "resnet", "googlenet")
DISPLAY = {"custom_cnn": "Custom CNN", "vgg": "VGG16", "resnet": "ResNet50", "googlenet": "GoogLeNet",
           "qwen": "Qwen2.5-VL", "ensemble": "CNN Ensemble"}
# Values for fields added after the first experiments were checkpointed.
LEGACY = {"schedule": "constant", "label_smoothing": 0.0}


@dataclass(frozen=True)
class Experiment:
    id: str
    architecture: str
    pretrained: bool
    augmentation: bool
    stage: str
    learning_rate: float
    batch_size: int
    weight_decay: float
    dropout: float
    epochs: int
    image_size: int
    seed: int = SEED
    optimizer: str = "AdamW"
    parent: str | None = None
    schedule: str = "constant"
    label_smoothing: float = 0.0


def registry(profile):
    base = Experiment("custom_noaug", "custom_cnn", False, False, "scratch", 0.001, 64, 0.0001, 0.25, 4, 128)
    augmented = replace(base, id="custom_aug", augmentation=True)
    runs = [base, augmented, replace(augmented, id="custom_lr", learning_rate=0.0003),
            replace(augmented, id="custom_wd", weight_decay=0.01)]
    # The 4-epoch custom runs are under-trained, so the augmentation comparison is
    # repeated with a converged schedule.
    longer = replace(augmented, epochs=30, schedule="cosine", label_smoothing=0.1)
    runs.extend([replace(longer, id="custom_long"), replace(longer, id="custom_long_noaug", augmentation=False)])
    for architecture, size, batch in [("vgg", 128, 48), ("resnet", 160, 48), ("googlenet", 160, 64)]:
        frozen = Experiment(f"{architecture}_frozen", architecture, True, True, "frozen", 0.001, batch, 0.0001, 0.25, 3, size)
        fine = replace(frozen, id=f"{architecture}_fine", stage="finetune", parent=frozen.id, learning_rate=0.0001, epochs=3)
        deep = replace(fine, id=f"{architecture}_deep", stage="deep", learning_rate=0.0003, epochs=8, image_size=160,
                       schedule="cosine", label_smoothing=0.1)
        runs.extend([frozen, fine, replace(fine, id=f"{architecture}_lr", learning_rate=0.0003),
                     replace(fine, id=f"{architecture}_wd", weight_decay=0.01), deep])
        if architecture == "googlenet":
            runs.append(replace(deep, id="googlenet_extended", stage="extended", learning_rate=0.0003, epochs=12))
    if profile == "smoke":
        runs = [replace(run, epochs=1, batch_size=min(16, run.batch_size), image_size=96) for run in runs]
    return runs


def output_dir(profile):
    return ROOT / "results" / profile


def checkpoint_dir(profile, run):
    return ROOT / "checkpoints" / run.architecture / profile / run.id


def log_dir(profile, category):
    return ROOT / "experiments" / category / profile


def save_registry(profile):
    runs = registry(profile)
    folder = log_dir(profile, "configs")
    for run in runs:
        write_json(folder / f"{run.id}.json", asdict(run))
    write_json(folder / "registry.json", [asdict(run) for run in runs])
    return runs