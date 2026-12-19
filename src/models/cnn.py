from collections import OrderedDict

import torch
from torch import nn
from torchvision import models

from src.utils.io import CLASSES, ROOT

HEADS = {"vgg": ("classifier",), "resnet": ("fc",), "googlenet": ("fc",)}
FINE = {"vgg": ("features.28",), "resnet": ("layer4.2",), "googlenet": ("inception5b",)}
# Deeper fine-tuning: all of VGG block 5, the whole last ResNet stage, and both final Inception modules.
DEEP = {"vgg": ("features.24", "features.26", "features.28"), "resnet": ("layer4",),
        "googlenet": ("inception5a", "inception5b")}
# Extended fine-tuning: upper four Inception modules (4d..5b) for GoogLeNet.
EXTENDED = {"googlenet": ("inception4d", "inception4e", "inception5a", "inception5b")}


def tensor_layout(architecture):
    # On the RTX 3050, contiguous tensors were faster for the custom CNN
    # and GoogLeNet. VGG16 and ResNet50 were faster with channels last.
    return torch.contiguous_format if architecture in ("custom_cnn", "googlenet") else torch.channels_last


class CustomCNN(nn.Module):
    def __init__(self, dropout):
        super().__init__()
        layers = []
        channels = 3
        for width in (32, 64, 128, 256):
            layers.extend([nn.Conv2d(channels, width, 3, padding=1, bias=False),
                           nn.BatchNorm2d(width), nn.ReLU(inplace=True),
                           nn.Conv2d(width, width, 3, padding=1, bias=False, groups=4),
                           nn.BatchNorm2d(width), nn.ReLU(inplace=True), nn.MaxPool2d(2)])
            channels = width
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                                        nn.Linear(channels, CLASSES))

    def forward(self, x):
        return self.classifier(self.features(x))


def head(in_features, dropout):
    return nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, CLASSES))


def create(architecture, dropout, pretrained=False):
    if architecture == "custom_cnn":
        return CustomCNN(dropout)
    if architecture == "vgg":
        # Build the VGG16 D convolutional stack without allocating the
        # discarded 123-million-parameter ImageNet classifier.
        features = models.vgg.make_layers(models.vgg.cfgs["D"])
        if pretrained:
            state = models.VGG16_Weights.IMAGENET1K_V1.get_state_dict(progress=True, check_hash=True)
            features.load_state_dict({name.removeprefix("features."): value for name, value in state.items()
                                      if name.startswith("features.")})
        return nn.Sequential(OrderedDict([
            ("features", features), ("avgpool", nn.AdaptiveAvgPool2d(1)), ("flatten", nn.Flatten()),
            ("classifier", head(512, dropout)),
        ]))
    if architecture == "resnet":
        net = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        net.fc = head(net.fc.in_features, dropout)
        return net
    if architecture == "googlenet":
        weights = models.GoogLeNet_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.googlenet(weights=weights, aux_logits=bool(weights), transform_input=True, init_weights=False)
        net.aux_logits = False
        net.aux1 = net.aux2 = None
        net.dropout = nn.Identity()
        net.fc = head(net.fc.in_features, dropout)
        return net
    raise ValueError(f"Unknown architecture {architecture}")


def prefixes(architecture, stage):
    if stage == "finetune":
        return (*HEADS[architecture], *FINE[architecture])
    if stage == "deep":
        return (*HEADS[architecture], *DEEP[architecture])
    if stage == "extended":
        return (*HEADS[architecture], *EXTENDED[architecture])
    return HEADS[architecture]


def matches(name, names):
    return any(name == prefix or name.startswith(prefix + ".") for prefix in names)


def configure(net, architecture, stage):
    if stage != "scratch":
        trainable = prefixes(architecture, stage)
        for name, parameter in net.named_parameters():
            parameter.requires_grad_(matches(name, trainable))


def training_mode(net, architecture, stage):
    net.train()
    if stage != "scratch":
        # Keep frozen batch-normalization statistics fixed.
        net.eval()
        for name in prefixes(architecture, stage):
            net.get_submodule(name).train()


def base_path(architecture):
    return ROOT / "checkpoints" / architecture / "imagenet_base.pt"


def make_with_base(architecture, dropout):
    if architecture == "custom_cnn":
        return create(architecture, dropout)
    path = base_path(architecture)
    if path.exists():
        model = create(architecture, dropout)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=False)
        return model
    model = create(architecture, dropout, pretrained=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    from src.training.engine import atomic_save

    atomic_save({key: value for key, value in model.state_dict().items()
                 if not matches(key, HEADS[architecture])}, path)
    return model