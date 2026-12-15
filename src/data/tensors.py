import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from src.data.prepare import image_for, image_root, manifest, manifest_path
from src.models.cnn import tensor_layout
from src.utils.io import ROOT, fingerprint

CACHE_SIZE = 160
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
CUSTOM = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))


def as_rgb(image):
    return np.asarray(image.resize((CACHE_SIZE, CACHE_SIZE), Image.Resampling.BILINEAR), dtype=np.uint8)


class FlowerDataset(Dataset):
    def __init__(self, split, profile, cache=True):
        self.rows = manifest(split, profile)
        self.root = image_root()
        self.pixels = None
        if cache:
            source = manifest_path(split, profile)
            signature = fingerprint(source)[:12]
            target = ROOT / "data" / "processed" / f"{profile}-{split}-{signature}-{CACHE_SIZE}.npy"
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                temp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
                pixels = np.lib.format.open_memmap(temp, mode="w+", dtype=np.uint8,
                                                  shape=(len(self.rows), CACHE_SIZE, CACHE_SIZE, 3))
                with ThreadPoolExecutor(max_workers=4) as executor:
                    for index, array in enumerate(executor.map(self._load, self.rows)):
                        pixels[index] = array
                pixels.flush()
                del pixels
                os.replace(temp, target)
            self.pixels = np.load(target, mmap_mode="r")

    def _load(self, row):
        return as_rgb(image_for(self.root / row["path"]))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        image = self._load(self.rows[index]) if self.pixels is None else self.pixels[index]
        label = self.rows[index]["label"]
        return torch.from_numpy(image.copy()), int(label) if label else -1


class Preprocess:
    def __init__(self, architecture, size, device):
        mean, std = CUSTOM if architecture == "custom_cnn" else IMAGENET
        self.mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=device).view(1, 3, 1, 1)
        self.size = size
        self.device = device
        self.layout = tensor_layout(architecture)

    def __call__(self, images, training=False):
        tensor = images.to(self.device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
        if tensor.shape[-2:] != (self.size, self.size):
            tensor = torch.nn.functional.interpolate(tensor, size=(self.size, self.size),
                                                     mode="bilinear", align_corners=False, antialias=True)
        if training:
            samples = torch.rand((tensor.size(0), 8), device=self.device)
            angle = (samples[:, 0] - 0.5) * 0.35
            zoom = 0.8 + 0.2 * samples[:, 1]
            flip = torch.where(samples[:, 2] > 0.5, -1, 1)
            cosine, sine = angle.cos() * zoom, angle.sin() * zoom
            shift = (samples[:, 3:5] - 0.5) * 0.15
            affine = torch.stack((flip * cosine, -sine, shift[:, 0], flip * sine, cosine, shift[:, 1]), dim=1)
            grid = torch.nn.functional.affine_grid(affine.reshape(-1, 2, 3), tensor.shape, align_corners=False)
            tensor = torch.nn.functional.grid_sample(tensor, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
            brightness, contrast, saturation = (0.85 + 0.30 * samples[:, 5:]).view(-1, 3, 1, 1).unbind(1)
            luminance = (0.299 * tensor[:, :1] + 0.587 * tensor[:, 1:2] + 0.114 * tensor[:, 2:])
            tensor = luminance + saturation[:, None] * (tensor - luminance)
            tensor = ((tensor - 0.5) * contrast[:, None] + 0.5) * brightness[:, None]
            tensor.clamp_(0, 1)
        return ((tensor - self.mean) / self.std).contiguous(memory_format=self.layout)
