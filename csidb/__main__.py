"""Shared train and inference entry points for the paper's physical fields."""

import argparse
import copy
import math
import os
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Subset

from .data import CoarseFields, FieldTransform, open_dataset
from .diffusion_bridge import CoarseStateBridge
from .network import SwinUNet


def load_weights(model, checkpoint, prefer_ema=True):
    state = checkpoint.get("ema", checkpoint) if prefer_ema else checkpoint
    state = state.get("model", state.get("state_dict", state))
    state = {name.removeprefix("module.").removeprefix("_orig_mod."): tensor
             for name, tensor in state.items()}
    if "head.weight" in state:
        # The archived auxiliary head stores the endpoint in its first C channels.
        state["out.0.weight"] = state.pop("out_norm.weight")
        state["out.0.bias"] = state.pop("out_norm.bias")
        state["out.2.weight"] = state.pop("head.weight")[:model.out_channels]
        state["out.2.bias"] = state.pop("head.bias")[:model.out_channels]
    model.load_state_dict(state)


def learning_rate(settings, step):
    warmup = settings["warmup_iterations"]
    peak = settings["learning_rate"]
    if step <= warmup:
        return peak * step / warmup
    if settings.get("schedule") == "cosine":
        duration = max(1, settings["iterations"] - warmup)
        fraction = min((step - warmup) / duration, 1)
        floor = settings["min_learning_rate"]
        return floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * fraction))
    return peak


def train(args, config, model, bridge, transform, device, rank, world_size):
    settings = config["training"]
    dataset = open_dataset(config, args.data_root, "train")
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, seed=args.seed)
    if args.batch_size is None and settings["batch_size"] % world_size:
        raise ValueError("The configured global batch size must be divisible by the number of workers.")
    batch_size = args.batch_size or settings["batch_size"] // world_size
    microbatch = min(batch_size, args.microbatch_size or settings["microbatch_size"])
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=args.workers,
                        drop_last=True, pin_memory=device.type == "cuda",
                        persistent_workers=args.workers > 0)
    if len(loader) == 0:
        raise ValueError("There are fewer training pairs than the requested batch size.")

    predictor = DistributedDataParallel(
        model, device_ids=[device.index] if device.type == "cuda" else None
    ) if world_size > 1 else model
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings.get("weight_decay", 0))
    amp = settings.get("amp", False) and device.type == "cuda" and not args.no_amp
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    ema = copy.deepcopy(model).eval().requires_grad_(False) if rank == 0 else None
    step = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        if checkpoint.get("config") != config or "optimizer" not in checkpoint:
            raise ValueError("--resume requires a checkpoint from this trainer with the same configuration.")
        step = checkpoint["step"]
        load_weights(model, checkpoint, prefer_ema=False)
        optimizer.load_state_dict(checkpoint["optimizer"])
        if amp and checkpoint["amp"]:
            scaler.load_state_dict(checkpoint["amp"])
        if ema is not None:
            load_weights(ema, checkpoint)
    if args.init_weights:
        load_weights(model, torch.load(args.init_weights, map_location="cpu", weights_only=True))
        if ema is not None:
            ema.load_state_dict(model.state_dict())

    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
    iterations = args.iterations or settings["iterations"]
    if step >= iterations:
        raise ValueError("The target iteration must be greater than the checkpoint iteration.")
    start_epoch, skip_batches = divmod(step, len(loader))
    for epoch in range(start_epoch, math.ceil(iterations / len(loader))):
        sampler.set_epoch(epoch)
        for index, batch in enumerate(loader):
            if epoch == start_epoch and index < skip_batches:
                continue
            step += 1
            x_0, y, ocean_mask = transform.prepare(batch)
            optimizer.param_groups[0]["lr"] = learning_rate(settings, step)
            optimizer.zero_grad(set_to_none=True)
            loss_sum = torch.zeros((), device=device)
            for begin in range(0, len(y), microbatch):
                end = min(begin + microbatch, len(y))
                mask = ocean_mask[begin:end] if ocean_mask is not None else None
                sync = predictor.no_sync() if world_size > 1 and end < len(y) else nullcontext()
                with sync:
                    with torch.autocast(device.type, enabled=amp):
                        loss = bridge.endpoint_loss(predictor, x_0[begin:end], y[begin:end], mask)
                    weight = (end - begin) / len(y)
                    scaler.scale(loss * weight).backward()
                loss_sum += loss.detach() * weight
            scaler.step(optimizer)
            scaler.update()
            if rank == 0:
                with torch.no_grad():
                    for target, parameter in zip(ema.parameters(), model.parameters()):
                        target.lerp_(parameter, 1 - settings["ema_decay"])
                if step == 1 or step % settings["log_every"] == 0 or step == iterations:
                    print(f"step={step} endpoint_loss={loss_sum.item():.6g}", flush=True)
                if step % settings["save_every"] == 0 or step == iterations:
                    path = args.output / f"step_{step:06d}.pt"
                    temporary = path.with_suffix(f".{os.getpid()}.tmp")
                    torch.save({"model": model.state_dict(), "ema": ema.state_dict(),
                                "optimizer": optimizer.state_dict(), "amp": scaler.state_dict(),
                                "step": step, "config": config}, temporary)
                    temporary.replace(path)
            if step == iterations:
                return


def infer(args, config, model, bridge, transform, device):
    load_weights(model, torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    if args.coarse is None:
        dataset = open_dataset(config, args.data_root, args.split)
    else:
        array = np.load(args.coarse, mmap_mode="r")
        if array.ndim == 3:
            array = array[None]
        if array.ndim != 4:
            raise ValueError("--coarse must be a .npy array with shape [C,H,W] or [N,C,H,W].")
        dataset = CoarseFields(array)
    stop = min(len(dataset), args.start + args.limit) if args.limit else len(dataset)
    if not 0 <= args.start < stop:
        raise ValueError(f"No samples selected from {len(dataset)} available fields.")
    loader = DataLoader(Subset(dataset, range(args.start, stop)), batch_size=1)
    args.output.mkdir(parents=True, exist_ok=True)
    amp = args.amp and device.type == "cuda"
    for index, batch in enumerate(loader, start=args.start):
        x_0, y, ocean_mask = transform.prepare(batch)
        result = {"coarse_on_target_grid": transform.physical_units(y)[0],
                  "seeds": np.asarray([args.seed + member for member in range(args.members)])}
        fields = []
        for seed in result["seeds"]:
            generator = torch.Generator(device=device).manual_seed(int(seed))
            with torch.autocast(device.type, enabled=amp):
                sample = bridge.sample(model, y, ocean_mask, generator)
            fields.append(transform.physical_units(sample)[0])
        result["reconstruction"] = np.stack(fields)
        if ocean_mask is not None:
            result["ocean_mask"] = ocean_mask[0, 0].cpu().numpy()
        if x_0 is not None:
            reference = transform.physical_units(x_0)[0]
            result["reference"] = reference
            valid = result.get("ocean_mask", np.ones(reference.shape[-2:], dtype=bool))
            if valid.any():
                error = result["reconstruction"].mean(axis=0)[:, valid] - reference[:, valid]
                result["rmse"] = np.sqrt(np.mean(error ** 2))
                norm = np.linalg.norm(reference[:, valid])
                result["relative_l2"] = np.linalg.norm(error) / norm if norm else np.nan
        path = args.output / f"field_{index:05d}.npz"
        np.savez(path, **result)
        metrics = f" rmse={result['rmse']:.6g} relative_l2={result['relative_l2']:.6g}" if "rmse" in result else ""
        print(f"{path}{metrics}", flush=True)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    training = commands.add_parser("train", help="Train a coarse-state-informed bridge.")
    inference = commands.add_parser("infer", help="Reconstruct physical fields with a saved checkpoint.")
    for command in (training, inference):
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--data-root", type=Path)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--device", help="Defaults to CUDA when available, otherwise CPU.")
        command.add_argument("--seed", type=int)
    start_weights = training.add_mutually_exclusive_group()
    start_weights.add_argument("--resume", type=Path)
    start_weights.add_argument("--init-weights", type=Path)
    training.add_argument("--iterations", type=positive_int)
    training.add_argument("--batch-size", type=positive_int, help="Overrides the batch size per worker.")
    training.add_argument("--microbatch-size", type=positive_int)
    training.add_argument("--workers", type=int, default=0)
    training.add_argument("--no-amp", action="store_true")
    inference.add_argument("--checkpoint", type=Path)
    inference.add_argument("--coarse", type=Path, help="Coarse NPY in physical units, with optional batch dimension.")
    inference.add_argument("--mask", type=Path, help="Override the configured ocean mask.")
    inference.add_argument("--split", choices=("val", "test"), default="test")
    inference.add_argument("--start", type=int, default=0)
    inference.add_argument("--limit", type=positive_int)
    inference.add_argument("--members", type=positive_int, default=1)
    inference.add_argument("--amp", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    args.data_root = args.data_root or Path(config["data_root"])
    if args.seed is None:
        args.seed = config["training"].get("seed", 123456) if args.action == "train" else 42
    if args.action == "infer" and args.checkpoint is None:
        if not config.get("checkpoint"):
            parser.error("Supply --checkpoint for this configuration.")
        args.checkpoint = args.data_root / config["checkpoint"]

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if world_size > 1 and args.action != "train":
        parser.error("Run inference in a single process.")
    if device.type == "cuda":
        device = torch.device("cuda", device.index if device.index is not None and world_size == 1 else local_rank)
        torch.cuda.set_device(device)
    if world_size > 1:
        torch.distributed.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")

    try:
        torch.manual_seed(args.seed + rank)
        model = SwinUNet(**config["model"]).to(device)
        bridge = CoarseStateBridge(**config["bridge"]).to(device)
        transform = FieldTransform(config, args.data_root, device, getattr(args, "mask", None))
        if args.action == "train":
            train(args, config, model, bridge, transform, device, rank, world_size)
        else:
            infer(args, config, model, bridge, transform, device)
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
