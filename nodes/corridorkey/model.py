"""CorridorKey's network (GreenFormer), reduced to what keying needs.

By Niko Pueringer / Corridor Digital, https://github.com/nikopueringer/CorridorKey. See LICENSE.
The attribute names match those in the published checkpoints.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

ENCODER = "hiera_base_plus_224.mae_in1k_ft_in1k"


def _resize(x: torch.Tensor, size: torch.Size) -> torch.Tensor:
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class Projection(nn.Module):
    def __init__(self, channels: int, width: int):
        super().__init__()
        self.proj = nn.Linear(channels, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x.movedim(1, -1)).movedim(-1, 1)


class Decoder(nn.Module):
    """Merge the encoder's four feature maps into one prediction at a quarter of the resolution."""

    def __init__(self, channels: list[int], outputs: int, width: int = 256):
        super().__init__()
        self.linear_c1, self.linear_c2, self.linear_c3, self.linear_c4 = (
            Projection(count, width) for count in channels
        )
        self.linear_fuse = nn.Conv2d(width * 4, width, 1, bias=False)
        self.bn = nn.BatchNorm2d(width)
        self.classifier = nn.Conv2d(width, outputs, 1)

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        size = features[0].shape[2:]
        projections = (self.linear_c1, self.linear_c2, self.linear_c3, self.linear_c4)
        maps = [_resize(project(x), size) for project, x in zip(projections, features)]
        return self.classifier(F.relu(self.bn(self.linear_fuse(torch.cat(maps[::-1], dim=1)))))


class RefinerBlock(nn.Module):
    def __init__(self, width: int, dilation: int):
        super().__init__()
        self.conv1 = nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation)
        self.gn1 = nn.GroupNorm(8, width)
        self.conv2 = nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation)
        self.gn2 = nn.GroupNorm(8, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Changing tensors in place saves a lot of memory here, at full resolution.
        out = self.gn2(self.conv2(self.gn1(self.conv1(x)).relu_()))
        return out.add_(x).relu_()


class Refiner(nn.Module):
    """Correct the upscaled prediction at full resolution, using the image itself."""

    def __init__(self, width: int = 64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(7, width, 3, padding=1), nn.GroupNorm(8, width), nn.ReLU(inplace=True)
        )
        self.res1 = RefinerBlock(width, dilation=1)
        self.res2 = RefinerBlock(width, dilation=2)
        self.res3 = RefinerBlock(width, dilation=4)
        self.res4 = RefinerBlock(width, dilation=8)
        self.final = nn.Conv2d(width, 4, 1)

    def forward(self, image: torch.Tensor, prediction: torch.Tensor) -> torch.Tensor:
        x = self.stem(torch.cat([image, prediction], dim=1))
        for block in (self.res1, self.res2, self.res3, self.res4):
            x = block(x)
        return self.final(x) * 10.0


class GreenFormer(nn.Module):
    def __init__(self, resolution: int):
        import timm  # slow to import, so only when the model is used

        super().__init__()
        self.resolution = resolution
        self.encoder = timm.create_model(
            ENCODER, features_only=True, img_size=resolution, in_chans=4
        )
        channels = self.encoder.feature_info.channels()
        self.alpha_decoder = Decoder(channels, outputs=1)
        self.fg_decoder = Decoder(channels, outputs=3)
        self.refiner = Refiner()

    def forward(self, image: torch.Tensor, guide: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the alpha (B, 1, H, W) and foreground (B, 3, H, W) of a normalized image."""
        features = self.encoder(torch.cat([image, guide], dim=1))
        logits = torch.cat([self.alpha_decoder(features), self.fg_decoder(features)], dim=1)
        logits = _resize(logits, image.shape[2:])
        logits = logits + self.refiner(image, logits.sigmoid())
        return logits.sigmoid().split([1, 3], dim=1)


def load_weights(model: GreenFormer, weights: dict[str, torch.Tensor]) -> None:
    """Load a checkpoint, resizing its position embedding to the model's resolution."""
    weights = {name.removeprefix("_orig_mod."): weight for name, weight in weights.items()}
    name = "encoder.model.pos_embed"
    size = round(model.get_parameter(name).shape[1] ** 0.5)
    embedding = weights[name]
    if embedding.shape[1] != size * size:
        grid = embedding.mT.unflatten(2, (round(embedding.shape[1] ** 0.5), -1))
        grid = F.interpolate(grid, size=(size, size), mode="bicubic", align_corners=False)
        weights[name] = grid.flatten(2).mT
    model.load_state_dict(weights, assign=True)
