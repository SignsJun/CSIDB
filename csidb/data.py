"""Memory-mapped paired physical fields and shared train/inference preprocessing."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset


class VorticityWindows(Dataset):
    def __init__(self, reference, coarse, split, held_out_fraction, window, stride):
        self.reference = np.load(reference, mmap_mode="r")
        self.coarse = np.load(coarse, mmap_mode="r")
        if self.reference.ndim != 4 or self.reference.shape[:2] != self.coarse.shape[:2]:
            raise ValueError("Expected paired vorticity arrays with shape [trajectory, time, H, W].")
        count, frames = self.reference.shape[:2]
        held_out = max(1, int(count * held_out_fraction))
        if held_out >= count or stride < 1 or window < 1:
            raise ValueError("Invalid vorticity split or temporal window.")
        self.trajectories = range(count - held_out) if split == "train" else range(count - held_out, count)
        self.starts = range(0, frames - (window - 1) * stride, stride)
        if not self.starts:
            raise ValueError("The vorticity sequence is shorter than the temporal window.")
        self.offsets = np.arange(window) * stride

    def __len__(self):
        return len(self.trajectories) * len(self.starts)

    def __getitem__(self, index):
        trajectory, offset = divmod(index, len(self.starts))
        key = self.trajectories[trajectory], self.starts[offset] + self.offsets
        return {"x_0": torch.from_numpy(self.reference[key].astype(np.float32)),
                "coarse": torch.from_numpy(self.coarse[key].astype(np.float32))}


class OceanFields(Dataset):
    def __init__(self, base, split, variables, coarse_product):
        folder = base / "datasets" / split
        self.reference = [np.load(folder / "hr" / f"{var}_hr.npy", mmap_mode="r") for var in variables]
        self.coarse = [
            np.load(folder / coarse_product / f"{var}_{coarse_product}.npy", mmap_mode="r")
            for var in variables
        ]
        if any(field.ndim != 3 or field.shape[0] != len(self.reference[0])
               for field in self.reference + self.coarse):
            raise ValueError("Expected paired ocean arrays with shape [time, H, W].")
        if any(field.shape != self.reference[0].shape for field in self.reference):
            raise ValueError("Ocean reference fields must share a grid.")
        if any(field.shape != self.coarse[0].shape for field in self.coarse):
            raise ValueError("Ocean coarse fields must share a grid.")

    def __len__(self):
        return len(self.reference[0])

    def __getitem__(self, index):
        return {
            key: torch.from_numpy(np.stack([field[index] for field in fields]).astype(np.float32))
            for key, fields in (("x_0", self.reference), ("coarse", self.coarse))
        }


class CoarseFields(Dataset):
    def __init__(self, fields):
        self.fields = fields

    def __len__(self):
        return len(self.fields)

    def __getitem__(self, index):
        return {"coarse": torch.from_numpy(self.fields[index].astype(np.float32))}


def open_dataset(config, root, split):
    data = config["data"]
    base = Path(root) / data["directory"]
    if data["kind"] == "vorticity":
        coarse = data.get("test_coarse", data["coarse"]) if split == "test" else data["coarse"]
        return VorticityWindows(base / data["reference"], base / coarse, split,
                                data["held_out_fraction"], data["window"], data["stride"])
    if data["kind"] == "ocean":
        return OceanFields(base, split, data["variables"], data["coarse_product"])
    raise ValueError(f"Unknown field dataset {data['kind']!r}.")


class FieldTransform:
    def __init__(self, config, root, device, mask_path=None):
        data = config["data"]
        size = config["model"]["grid_size"]
        self.grid = (size, size)
        self.channels = config["model"]["in_channels"]
        self.mean = torch.as_tensor(data["mean"], device=device, dtype=torch.float32).reshape(1, -1, 1, 1)
        self.std = torch.as_tensor(data["std"], device=device, dtype=torch.float32).reshape(1, -1, 1, 1)
        if self.mean.numel() != self.channels or self.std.numel() != self.channels or (self.std <= 0).any():
            raise ValueError("Normalization requires one mean and positive standard deviation per channel.")
        self.mask = None
        if config["model"].get("condition_on_mask", False):
            base = Path(root) / data["directory"]
            mask = np.load(mask_path or base / data["mask"])
            if mask.shape != self.grid:
                raise ValueError(f"Expected an ocean mask of shape {self.grid}, got {mask.shape}.")
            self.mask = torch.as_tensor(mask == data["ocean_mask_value"], device=device)[None, None]

    def normalize(self, field):
        if field.ndim != 4 or field.shape[1] != self.channels:
            raise ValueError(f"Expected physical fields in [N, {self.channels}, H, W] order.")
        field = field.to(device=self.mean.device, dtype=torch.float32)
        return (torch.nan_to_num(field, nan=0.0) - self.mean) / self.std

    def prepare(self, batch):
        y = self.normalize(batch["coarse"])
        if y.shape[-2:] != self.grid:
            y = F.interpolate(y, size=self.grid, mode="bicubic", align_corners=False)
        x_0 = self.normalize(batch["x_0"]) if "x_0" in batch else None
        if x_0 is not None and x_0.shape != y.shape:
            raise ValueError(f"Reference shape {tuple(x_0.shape)} does not match target {tuple(y.shape)}.")
        ocean_mask = self.mask.expand(y.shape[0], -1, -1, -1) if self.mask is not None else None
        return x_0, y, ocean_mask

    def physical_units(self, field):
        return (field * self.std + self.mean).cpu().numpy()
