import ast
import hashlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split

from src.utils.io import CLASSES, ROOT, SEED, data_root, fingerprint, read_csv, read_json, write_csv, write_json

EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
FIELDS = ["source_index", "image_id", "path", "label", "class_name", "width", "height", "pixel_sha256"]


@dataclass(frozen=True)
class ArchivedImage:
    archive: ZipFile
    member: str


class ArchivedImages:
    def __init__(self, path):
        self.archive = ZipFile(path)
        splits = {name.split("/", 2)[1] for name in self.archive.namelist() if name.startswith("Data/")}
        if not {"train", "test"}.issubset(splits):
            raise ValueError("The instructor ZIP must contain Data/train and Data/test")

    def __truediv__(self, relative):
        return ArchivedImage(self.archive, f"Data/{Path(relative).as_posix()}")


def labels_from_file(path):
    text = path.read_text(encoding="utf-8-sig")
    if text.lstrip().startswith("CLASSES"):
        statement = ast.parse(text).body[0]
        labels = ast.literal_eval(statement.value)
    else:
        labels = [line.strip() for line in text.splitlines() if line.strip()]
    if len(labels) != CLASSES or len(set(labels)) != CLASSES or not all(isinstance(v, str) for v in labels):
        raise ValueError(f"Expected {CLASSES} unique class names in {path}")
    return labels


def image_for(path):
    if isinstance(path, ArchivedImage):
        with path.archive.open(path.member) as handle:
            return image_for(handle)
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def resolve_source(source):
    for root in (source, source / "Data"):
        if (root / "train").is_dir() and (root / "test").is_dir():
            return root
    if any(source.rglob("*.tfrec")) or any(source.rglob("*.tfrecord")):
        return source
    raise FileNotFoundError(f"Expected train and test directories at {source}")


def read_tfrecords(source, cache):
    import tensorflow as tf

    known_splits = {"train", "test"}
    candidates = defaultdict(lambda: defaultdict(list))
    for shard in sorted(source.rglob("*.tfrec")) + sorted(source.rglob("*.tfrecord")):
        if shard.parent.name.lower() in known_splits:
            candidates[shard.parent.parent][shard.parent.name.lower()].append(shard)
    usable = [root for root, splits in candidates.items() if set(splits) == known_splits]
    if len(usable) != 1:
        raise ValueError("Point FLOWER_DATA to one resolution containing train and test TFRecord shards")
    splits = candidates[usable[0]]
    class_file = next(iter(sorted(source.rglob("[Cc]lasses.txt"))), None)
    if class_file is None:
        raise FileNotFoundError("Provide the official Classes.txt alongside the TFRecords")
    digest = hashlib.sha256(class_file.read_bytes())
    for split in sorted(splits):
        digest.update(split.encode("ascii"))
        for shard in splits[split]:
            digest.update(fingerprint(shard).encode("ascii"))
    cache.mkdir(parents=True, exist_ok=True)
    extracted = cache / digest.hexdigest()[:24]
    if extracted.is_dir():
        return extracted
    with TemporaryDirectory(prefix="extract-", dir=cache) as working:
        local = Path(working) / "images"
        local.mkdir()
        (local / "Classes.txt").write_bytes(class_file.read_bytes())
        for split, shards in splits.items():
            stream = tf.data.TFRecordDataset([str(shard) for shard in shards])
            for ordinal, tensor in enumerate(stream):
                record = tf.train.Example.FromString(bytes(tensor.numpy())).features.feature
                label = next((record[k].int64_list.value[0] for k in ("class", "label")
                              if k in record and record[k].int64_list.value), "")
                identifier = record["id"].bytes_list.value[0].decode() if "id" in record and record["id"].bytes_list.value else str(ordinal)
                if not identifier or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for char in identifier):
                    raise ValueError(f"Unsupported TFRecord image ID {identifier!r}")
                path = local / split / str(label) / (identifier + ".jpg")
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists():
                    raise ValueError(f"Repeated TFRecord image ID {identifier}")
                path.write_bytes(record["image"].bytes_list.value[0])
        try:
            local.rename(extracted)
        except FileExistsError:
            if not extracted.is_dir():
                raise
    return extracted


def inspect_one(task):
    root, split, path, ordinal, labels = task
    relative = path.relative_to(root)
    folder = path.parent.name
    label = int(folder) if folder.isdecimal() and int(folder) < len(labels) else None
    if label is None and folder in labels:
        label = labels.index(folder)
    row = {"source_index": ordinal, "image_id": path.stem, "path": relative.as_posix(),
           "label": label, "class_name": labels[label] if label is not None else ""}
    try:
        rgb = image_for(path)
        dimensions = f"{rgb.width}x{rgb.height}".encode("ascii")
        digest = hashlib.sha256(dimensions + b":" + rgb.tobytes()).hexdigest()
        row.update(width=rgb.width, height=rgb.height, pixel_sha256=digest)
        return split, row, None
    except (OSError, ValueError) as error:
        return split, row, str(error)


def clean_and_split(pool, test):
    # All official test rows stay eligible for evaluation. Exact test image
    # copies are quarantined from the development pool before the split.
    by_pixel = defaultdict(list)
    for row in pool:
        by_pixel[row["pixel_sha256"]].append(row)
    test_hashes = {row["pixel_sha256"] for row in test}
    unique = []
    quarantined = []
    for digest, rows in by_pixel.items():
        reasons = []
        if digest in test_hashes:
            reasons.append("exact pixel duplicate of supplied test image")
        if len({row["label"] for row in rows}) > 1:
            reasons.append("conflicting development labels for the same pixels")
        if reasons:
            quarantined.extend(dict(row, reason="; ".join(reasons)) for row in rows)
        else:
            unique.append(rows[0])
            quarantined.extend(dict(row, reason="same-class exact pixel duplicate") for row in rows[1:])
    train, validation = train_test_split(unique, test_size=0.20, random_state=SEED, stratify=[row["label"] for row in unique])
    return sorted(train, key=lambda row: row["source_index"]), sorted(validation, key=lambda row: row["source_index"]), quarantined


def validate_split(rows):
    signatures = {split: {row["pixel_sha256"] for row in values} for split, values in rows.items()}
    for left, right in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        overlap = signatures[left] & signatures[right]
        if overlap:
            raise ValueError(f"{left} and {right} share {len(overlap)} pixel hashes")
    for split, values in rows.items():
        if len({row["image_id"] for row in values}) != len(values):
            raise ValueError(f"{split} contains repeated image identifiers")


def prepare(source=None, output=None):
    supplied = Path(source or data_root())
    output = Path(output or ROOT / "data" / "manifests")
    if not supplied.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {supplied}")
    root = resolve_source(supplied)
    kind = "image folders"
    extensions = Counter(path.suffix.lower() for path in root.rglob("*") if path.is_file())
    if sum(extensions[e] for e in EXTENSIONS) == 0 and (extensions[".tfrec"] or extensions[".tfrecord"]):
        root = read_tfrecords(root, ROOT / "data" / "processed" / "tfrecord_images")
        kind = "TFRecord (extracted to image files)"
    class_path = next((p for p in (root / "Classes.txt", root / "train" / "Classes.txt") if p.is_file()), None)
    if class_path is None:
        raise FileNotFoundError("The instructor's Classes.txt was not found")
    labels = labels_from_file(class_path)
    tasks = []
    for split in ("train", "test"):
        paths = [p for p in sorted((root / split).rglob("*")) if p.is_file() and p.suffix.lower() in EXTENSIONS]
        tasks.extend((root, split, path, index, labels) for index, path in enumerate(paths))

    good = defaultdict(list)
    issues = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        for split, row, error in executor.map(inspect_one, tasks):
            if error or row["label"] is None:
                issues.append({"path": row["path"], "reason": error or "missing label",
                               "excluded": bool(error or split == "train")})
            if not error and (split == "test" or row["label"] is not None):
                good[split].append(row)
    if not good["train"] or not good["test"]:
        raise ValueError("Both train and test splits must contain readable images")
    train, validation, quarantine = clean_and_split(good["train"], good["test"])
    rows = {"train": train, "validation": validation, "test": good["test"]}
    validate_split(rows)
    if len({r["label"] for r in train}) != CLASSES:
        raise ValueError("The prepared training split does not cover all 104 classes")
    counts = {split: [sum(row["label"] == idx for row in values) for idx in range(CLASSES)] for split, values in rows.items()}
    summary = {
        "format": kind, "seed": SEED, "classes": len(labels), "candidate_files": dict(Counter(task[1] for task in tasks)),
        "counts": {split: len(values) for split, values in rows.items()}, "class_counts": counts,
        "dimensions": {split: dict(Counter(f"{r['width']}x{r['height']}" for r in values)) for split, values in rows.items()},
        "missing_labels": sum(issue["reason"] == "missing label" for issue in issues),
        "corrupt_images": sum(issue["reason"] != "missing label" for issue in issues),
        "quarantined_training_images": len(quarantine), "quarantine_reasons": dict(Counter(r["reason"] for r in quarantine)),
        "test_internal_duplicate_count": len(rows["test"]) - len({r["pixel_sha256"] for r in rows["test"]}),
        "remaining_cross_split_exact_duplicates": 0,
        "test_labeled": all(row["label"] is not None for row in rows["test"]),
        "training_class_min": min(counts["train"]), "training_class_max": max(counts["train"]),
        "training_imbalance_ratio": max(counts["train"]) / min(counts["train"]),
    }
    if kind.startswith("TFRecord"):
        summary["image_cache"] = root.relative_to(ROOT).as_posix()
    for split, values in rows.items():
        write_csv(output / f"{split}_manifest.csv", values, FIELDS)
    write_csv(output / "quarantined.csv", quarantine, FIELDS + ["reason"])
    write_csv(output / "integrity_issues.csv", issues, ["path", "reason", "excluded"])
    write_json(output / "class_to_idx.json", {label: i for i, label in enumerate(labels)})
    write_json(output / "idx_to_class.json", dict(enumerate(labels)))
    write_json(output / "split_indices.json", {split: [r["source_index"] for r in values] for split, values in rows.items()})
    write_json(output / "dataset_summary.json", summary)
    print(summary["counts"], summary["quarantine_reasons"], flush=True)
    return summary


def image_root():
    source = data_root()
    if source.is_file() and source.suffix.lower() == ".zip":
        return ArchivedImages(source)
    root = resolve_source(source)
    if not any(path.suffix.lower() in EXTENSIONS for path in (root / "train").rglob("*") if path.is_file()):
        summary = read_json(ROOT / "data" / "manifests" / "dataset_summary.json")
        cache = ROOT / summary.get("image_cache", "data/processed/tfrecord_images")
        if not (cache / "train").is_dir():
            raise FileNotFoundError("Run data preparation to recreate the TFRecord image cache")
        return cache
    return root


def manifest_path(split, profile="full"):
    source_split = "validation" if profile == "smoke" and split == "test" else split
    return ROOT / "data" / "manifests" / f"{source_split}_manifest.csv"


def manifest(split, profile="full"):
    rows = read_csv(manifest_path(split, profile))
    if profile == "full":
        return rows
    per_class = 3 if split == "train" else 1
    counts = Counter()
    chosen = []
    for row in rows:
        key = row["label"]
        if key and counts[key] < per_class:
            chosen.append(row)
            counts[key] += 1
    if split == "validation":
        return chosen[:24]
    if split == "test":
        # Exercise the evaluation code on a development holdout. The
        # instructor's test images are reserved for the full benchmark.
        return chosen[24:36]
    return chosen
