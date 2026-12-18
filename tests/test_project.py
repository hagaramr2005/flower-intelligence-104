from dataclasses import replace, asdict
from io import BytesIO
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pytest
import torch

from src.data.prepare import clean_and_split, image_for, labels_from_file, validate_split
from src.data.tensors import Preprocess, as_rgb
from src.evaluation.benchmark import predict_cnn
from src.evaluation.ensemble import combine
from src.evaluation.metrics import confusion, scores
from src.experiments.registry import LEGACY, ARCHITECTURES, registry
from src.inference.qwen import parse_response, prompt_text
from src.models.cnn import configure, create, training_mode
from src.training.engine import atomic_save, pass_data, scheduled_rate

def example(number, label, signature=None):
    return {"source_index": number, "image_id": str(number), "label": label,
            "pixel_sha256": str(number if signature is None else signature)}


def test_image_and_official_label_loading(tmp_path):
    image = tmp_path / "input.png"
    Image.new("L", (12, 14), 100).save(image)
    rgb = image_for(image)
    assert rgb.mode == "RGB"
    assert as_rgb(rgb).shape == (160, 160, 3)
    label_file = tmp_path / "Classes.txt"
    label_file.write_text("CLASSES = " + repr([str(i) for i in range(104)]))
    assert labels_from_file(label_file)[17] == "17"


def test_image_loading_from_instructor_archive(tmp_path, monkeypatch):
    from src.data import prepare

    source = tmp_path / "instructor.zip"
    buffer = BytesIO()
    Image.new("RGB", (12, 14), (20, 100, 80)).save(buffer, format="PNG")
    with ZipFile(source, "w") as archive:
        archive.writestr("Data/test/0/trial.png", buffer.getvalue())
        archive.writestr("Data/train/0/trial.png", buffer.getvalue())
    monkeypatch.setattr(prepare, "data_root", lambda: source)
    result = image_for(prepare.image_root() / "test/0/trial.png")
    assert result.size == (12, 14) and result.getpixel((0, 0)) == (20, 100, 80)


def test_stratification_quarantines_development_duplicates():
    source = [example(i, i // 12) for i in range(48)]
    test = [example(77, 0, signature=4)]
    source.append(example(60, 3, signature=47))
    train, val, quarantine = clean_and_split(source, test)
    assert (train, val, quarantine) == clean_and_split(source, test)
    assert len(train) + len(val) == 47
    assert {row["label"] for row in val} == set(range(4))
    assert len(quarantine) == 2
    validate_split({"train": train, "validation": val, "test": test})
    with pytest.raises(ValueError, match="share"):
        validate_split({"train": train + test, "validation": val, "test": test})


def test_smoke_holdout_uses_development_without_reusing_validation(monkeypatch):
    from src.data import prepare

    rows = [{"label": str(i), "image_id": str(i)} for i in range(104)]
    monkeypatch.setattr(prepare, "read_csv", lambda path: rows)
    assert prepare.manifest_path("test", "smoke").name == "validation_manifest.csv"
    assert prepare.manifest_path("test", "full").name == "test_manifest.csv"
    validation = {row["image_id"] for row in prepare.manifest("validation", "smoke")}
    holdout = {row["image_id"] for row in prepare.manifest("test", "smoke")}
    assert len(validation) == 24 and len(holdout) == 12 and validation.isdisjoint(holdout)


def test_evaluation_preprocessing_is_deterministic():
    p = Preprocess("resnet", 96, torch.device("cpu"))
    images = torch.randint(0, 255, (4, 160, 160, 3), dtype=torch.uint8)
    assert torch.equal(p(images), p(images))
    torch.manual_seed(7)
    first = p(images, training=True)
    torch.manual_seed(8)
    assert not torch.equal(first, p(images, training=True))
    assert first.shape == (4, 3, 96, 96)


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_each_architecture_outputs_104_logits(architecture):
    torch.set_num_threads(2)
    model = create(architecture, 0.25, pretrained=False).eval()
    with torch.inference_mode():
        assert model(torch.rand(2, 3, 96, 96)).shape == (2, 104)


@pytest.mark.parametrize("architecture,layer,head", [
    ("vgg", "features.28", "classifier"),
    ("resnet", "layer4.2", "fc"),
    ("googlenet", "inception5b", "fc"),
])
def test_freeze_and_fine_tune(architecture, layer, head):
    model = create(architecture, 0.25)
    configure(model, architecture, "frozen")
    training_mode(model, architecture, "frozen")
    assert all(name.startswith(head + ".") for name, param in model.named_parameters() if param.requires_grad)
    assert model.get_submodule(head).training
    assert not model.get_submodule(layer).training
    configure(model, architecture, "finetune")
    training_mode(model, architecture, "finetune")
    assert all(param.requires_grad for param in model.get_submodule(layer).parameters())
    assert model.get_submodule(layer).training


def test_training_and_checkpoint_recovery(tmp_path):
    torch.set_num_threads(2)
    model = create("custom_cnn", 0)
    optimizer = torch.optim.AdamW(model.parameters())
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    seed = torch.get_rng_state()
    images = torch.randint(0, 256, (4, 160, 160, 3), dtype=torch.uint8)
    labels = torch.arange(4)
    data = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(images, labels), batch_size=2)
    p = Preprocess("custom_cnn", 64, torch.device("cpu"))
    initial = model.classifier[-1].weight.detach().clone()
    result = pass_data(model, data, p, torch.device("cpu"), optimizer, scaler, augment=True)
    assert np.isfinite(result["loss"]) and not torch.equal(initial, model.classifier[-1].weight)
    file = tmp_path / "epoch-001.pt"
    atomic_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": seed, "epoch": 1}, file)
    saved = torch.load(file, weights_only=True)
    restored = create("custom_cnn", 0)
    restored.load_state_dict(saved["model"])
    resumed_optimizer = torch.optim.AdamW(restored.parameters())
    resumed_optimizer.load_state_dict(saved["optimizer"])
    model.eval()
    restored.eval()
    with torch.inference_mode():
        np.testing.assert_allclose(restored(p(images)).numpy(), model(p(images)).numpy())
    assert saved["epoch"] == 1 and len(resumed_optimizer.state) > 0


def test_trainer_resumes_after_checkpoint_write(tmp_path, monkeypatch):
    from src.training import engine
    from src.utils.io import read_json

    folder = tmp_path / "checkpoints"
    manifests = tmp_path / "data" / "manifests"
    manifests.mkdir(parents=True)
    for split in ("train", "validation"):
        (manifests / f"{split}_manifest.csv").write_text("id\n0\n", encoding="utf-8")
    monkeypatch.setattr(engine, "ROOT", tmp_path)
    monkeypatch.setenv("FLOWER_WORKERS", "0")
    monkeypatch.setattr(engine, "checkpoint_dir", lambda profile, run: folder)
    monkeypatch.setattr(engine, "log_dir", lambda profile, category: tmp_path / category)
    original = engine.publish_state
    run = replace(registry("smoke")[0], epochs=2, image_size=48, batch_size=2)
    images = torch.randint(0, 256, (4, 48, 48, 3), generator=torch.Generator().manual_seed(1), dtype=torch.uint8)
    dataset = torch.utils.data.TensorDataset(images, torch.arange(4))
    datasets = {"train": dataset, "validation": dataset}
    device = torch.device("cpu")

    def interrupt(*args):
        raise RuntimeError("simulated interruption after atomic save")

    monkeypatch.setattr(engine, "publish_state", interrupt)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        engine.train_one(run, "smoke", datasets, device)
    assert (folder / "epoch-001.pt").is_file()
    first_stamp = (folder / "epoch-001.pt").stat().st_mtime_ns
    monkeypatch.setattr(engine, "publish_state", original)
    engine.train_one(run, "smoke", datasets, device)
    assert (folder / "epoch-001.pt").stat().st_mtime_ns == first_stamp
    assert read_json(folder / "latest.json")["epoch"] == 2
    assert len(read_json(tmp_path / "histories" / f"{run.id}.json")["epochs"]) == 2


def test_inference_preprocess_and_probability_order():
    device = torch.device("cpu")
    model = create("custom_cnn", 0).eval()
    image = Image.new("RGB", (192, 192), (200, 25, 34))
    vector, elapsed = predict_cnn(model, Preprocess("custom_cnn", 64, device), image, device)
    assert vector.shape == (104,)
    assert vector.sum() == pytest.approx(1.0, abs=1e-6)
    assert elapsed > 0


def test_confusion_invalid_counts_against_actual_class():
    y, p = [0, 0, 1, 1], [0, -1, 0, 1]
    matrix = confusion(y, p, 2)
    assert matrix.tolist() == [[1, 0, 1], [1, 1, 0]]
    measured, _ = scores(y, p, 2)
    assert measured["accuracy"] == 0.5
    assert measured["invalid_rate"] == 0.25
    assert measured["macro_f1"] == pytest.approx(7 / 12)


def test_probability_alignment_and_hard_tie():
    probabilities = [[0.51, 0.49], [0.20, 0.80]]
    assert combine(probabilities, "hard")[0] == 1
    assert combine(probabilities, "soft")[0] == 1
    assert combine(probabilities, "weighted_soft", [40, 1])[0] == 0
    with pytest.raises(ValueError, match="sum"):
        combine([[0.8, 0.8]], "soft")


def test_qwen_parser_requires_one_official_label():
    choices = ["colt's foot", "poppy", "rose"]
    assert parse_response(" **Colt’s Foot.** ", choices) == 0
    assert parse_response("Possible label is poppy", choices) == -1
    assert parse_response("poppy\nrose", choices) == -1
    assert parse_response("unknown", choices) == -1
    assert "colt's foot\npoppy\nrose" in prompt_text("B", choices)
    assert "rose" not in prompt_text("A", choices)


def test_registry_ablation_controls_and_test_exclusion():
    runs = {run.id: run for run in registry("full")}
    baseline = runs["custom_aug"]
    assert replace(runs["custom_noaug"], id=baseline.id, augmentation=True) == baseline
    for arch in ARCHITECTURES:
        prefix = "custom" if arch == "custom_cnn" else arch
        baseline = runs[prefix + ("_aug" if arch == "custom_cnn" else "_fine")]
        assert replace(runs[prefix + "_lr"], id=baseline.id, learning_rate=baseline.learning_rate) == baseline
        assert replace(runs[prefix + "_wd"], id=baseline.id, weight_decay=baseline.weight_decay) == baseline

@pytest.mark.parametrize("architecture,layers,head", [
    ("vgg", ("features.24", "features.26", "features.28"), "classifier"),
    ("resnet", ("layer4",), "fc"),
    ("googlenet", ("inception5a", "inception5b"), "fc"),
])
def test_deep_stage_unfreezes_expected_layers(architecture, layers, head):
    model = create(architecture, 0.25)
    configure(model, architecture, "deep")
    training_mode(model, architecture, "deep")
    allowed = (head, *layers)
    for name, param in model.named_parameters():
        expected = any(name == prefix or name.startswith(prefix + ".") for prefix in allowed)
        assert param.requires_grad == expected, name
    for layer in layers:
        assert model.get_submodule(layer).training


def test_cosine_schedule_warms_up_then_decays():
    run = replace(registry("smoke")[0], learning_rate=1.0, schedule="cosine")
    assert scheduled_rate(run, 0.0) == pytest.approx(0.05)
    assert scheduled_rate(run, 0.05) == pytest.approx(1.0)
    assert scheduled_rate(run, 1.0) == pytest.approx(0.01)
    decay = [scheduled_rate(run, p / 20) for p in range(1, 21)]
    assert all(a >= b for a, b in zip(decay, decay[1:]))
    constant = replace(run, schedule="constant", learning_rate=0.3)
    assert scheduled_rate(constant, 0.7) == 0.3


def test_registry_extended_runs_and_legacy_config():
    runs = {run.id: run for run in registry("full")}
    assert len(runs) == 21
    assert replace(runs["custom_long_noaug"], id="custom_long", augmentation=True) == runs["custom_long"]
    for arch in ("vgg", "resnet", "googlenet"):
        deep = runs[f"{arch}_deep"]
        assert deep.stage == "deep" and deep.parent == f"{arch}_frozen" and deep.label_smoothing == 0.1
    # Checkpoints written before the schedule fields existed must still match their registry entry.
    original = runs["vgg_fine"]
    old_config = {key: value for key, value in asdict(original).items() if key not in LEGACY}
    assert {**LEGACY, **old_config} == asdict(original)


def test_pass_data_applies_schedule_and_smoothing():
    torch.set_num_threads(2)
    model = create("custom_cnn", 0)
    optimizer = torch.optim.AdamW(model.parameters())
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    images = torch.randint(0, 256, (4, 160, 160, 3), dtype=torch.uint8)
    data = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(images, torch.arange(4)), batch_size=2)
    p = Preprocess("custom_cnn", 64, torch.device("cpu"))
    result = pass_data(model, data, p, torch.device("cpu"), optimizer, scaler, augment=False,
                       rate=lambda fraction: 0.123, smoothing=0.1)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.123)
    assert np.isfinite(result["loss"])