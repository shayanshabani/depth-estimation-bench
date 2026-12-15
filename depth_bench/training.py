"""Shared training and test evaluation for the NYU Depth V2 models."""

import argparse
import csv
from functools import partial
from pathlib import Path
import random

import torch
from torch.utils.data import DataLoader

from .data import DEFAULT_ROOT, NYUDepthDataset


METRICS = ("mae", "abs_rel", "rmse", "log10", "delta1", "delta2", "delta3")


def make_loader(manifest, args, device, *, train=False):
    return DataLoader(
        NYUDepthDataset(manifest, augment=train),
        batch_size=args.batch_size,
        shuffle=train,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )


def move_batch(batch, device):
    return tuple(batch[key].to(device, non_blocking=True) for key in ("rgb", "depth", "valid"))


def predict_batch(model, batch, device, amp):
    rgb, depth, valid = move_batch(batch, device)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
        prediction = model(rgb)
    return prediction, depth, valid


def train_epoch(model, loader, optimizer, scaler, device, amp, loss_fn, *, diffusion=False):
    model.train()
    totals = torch.zeros(3, device=device, dtype=torch.float64)
    for step, batch in enumerate(loader, start=1):
        if not batch["valid"].any():
            continue

        optimizer.zero_grad(set_to_none=True)
        rgb, target, valid = move_batch(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            if diffusion:
                prediction, loss = model.training_loss(rgb, target, valid)
            else:
                prediction = model(rgb)
        error_sum = ((prediction - target).abs() * valid).sum()
        count = valid.sum()
        if not diffusion:
            loss = error_sum / count if loss_fn is None else loss_fn(prediction, target, valid)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        totals += torch.stack((error_sum.detach(), count, loss.detach() * count))

        if step % 250 == 0:
            print(f"  {step}/{len(loader)} batches", flush=True)

    error, count, loss_total = totals.tolist()
    if not count:
        raise ValueError("The training split has no valid depth pixels.")
    return error / count, loss_total / count


@torch.inference_mode()
def evaluate(model, loader, device, amp, *, ddim_steps=None, sample_seed=42):
    model.eval()
    predict = model
    if ddim_steps is not None:
        generator = torch.Generator(device=device).manual_seed(sample_seed)
        predict = partial(model, steps=ddim_steps, generator=generator)
    totals = torch.zeros(len(METRICS) + 1, device=device, dtype=torch.float64)
    for batch in loader:
        prediction, target, valid = predict_batch(predict, batch, device, amp)
        prediction, target = prediction[valid], target[valid]
        error = (prediction - target).abs()
        ratio = torch.maximum(prediction / target, target / prediction)
        totals += torch.stack((
            error.sum(),
            (error / target).sum(),
            error.square().sum(),
            (prediction.log10() - target.log10()).abs().sum(),
            (ratio < 1.25).sum(),
            (ratio < 1.25**2).sum(),
            (ratio < 1.25**3).sum(),
            valid.sum(),
        ))

    sums = totals.tolist()
    count = sums.pop()
    if not count:
        raise ValueError("The evaluation split has no valid depth pixels.")
    scores = {name: total / count for name, total in zip(METRICS, sums)}
    scores["rmse"] **= 0.5
    return scores


def train(model, args, device, amp, model_name, loss_fn):
    train_folder = "prepared" if args.train_set == "labeled" else "prepared_50k"
    train_loader = make_loader(args.root / train_folder / "train.csv", args, device, train=True)
    val_loader = make_loader(args.root / "prepared" / "val.csv", args, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    init_suffix = "-scratch" if args.from_scratch else ""
    gate_suffix = "-gated" if args.attention_gates else ""
    output = args.output or Path("runs") / f"{model_name}-{args.train_set}-seed{args.seed}{init_suffix}{gate_suffix}"
    output.mkdir(parents=True, exist_ok=False)
    best_mae = float("inf")
    diffusion = args.ddim_steps is not None
    log_loss = diffusion or loss_fn is not None
    print(f"Training {model_name} on {device} with {len(train_loader.dataset)} pairs. "
          f"FP16: {amp}. Attention gates: {args.attention_gates}", flush=True)
    with (output / "history.csv").open("w", newline="", encoding="utf-8") as history:
        writer = csv.writer(history)
        loss_column = ["train_loss"] if log_loss else []
        writer.writerow(["epoch", "train_mae", *loss_column, *(f"val_{name}" for name in METRICS)])
        for epoch in range(1, args.epochs + 1):
            train_mae, train_loss = train_epoch(
                model, train_loader, optimizer, scaler, device, amp, loss_fn, diffusion=diffusion
            )
            scores = evaluate(
                model, val_loader, device, amp, ddim_steps=args.ddim_steps, sample_seed=args.sample_seed
            )
            extra = [train_loss] if log_loss else []
            writer.writerow([epoch, train_mae, *extra, *(scores[name] for name in METRICS)])
            history.flush()
            val_mae = scores["mae"]
            print(f"Epoch {epoch}/{args.epochs}  train MAE {train_mae:.4f} m  val MAE {val_mae:.4f} m", flush=True)

            if val_mae < best_mae:
                best_mae = val_mae
                checkpoint = output / "best.pt"
                torch.save(model.state_dict(), checkpoint.with_suffix(".tmp"))
                checkpoint.with_suffix(".tmp").replace(checkpoint)

    print(f"Run saved in {output}")


def run(model_name, build_model, *, loss_fn=None, diffusion_steps=None, supports_random_init=False):
    parser = argparse.ArgumentParser(description=f'Train {model_name} or evaluate a saved checkpoint.')
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Same root as the dataset prep scripts")
    parser.add_argument("--train-set", choices=("labeled", "50k"), default="labeled")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--no-amp", action="store_true", help="Use full precision on CUDA")
    parser.add_argument("--output", type=Path, help="New directory for the checkpoint and history")
    parser.add_argument("--attention-gates", action="store_true", help="Enable attention gates on decoder skips")
    parser.add_argument("--evaluate", type=Path, metavar="CHECKPOINT", help="Evaluate this checkpoint on test.csv")
    parser.set_defaults(ddim_steps=None, sample_seed=42, from_scratch=False)
    if supports_random_init:
        parser.add_argument("--from-scratch", action="store_true", help="Train with a randomly initialized encoder")
    if diffusion_steps is not None:
        parser.add_argument("--ddim-steps", type=int, default=10, help="Sampling steps for validation and test")
        parser.add_argument("--sample-seed", type=int, default=42, help="Seed for the initial DDIM noise")
    args = parser.parse_args()

    if args.evaluate and args.from_scratch:
        parser.error("--from-scratch only applies to training. Pass the saved checkpoint to --evaluate.")
    if diffusion_steps is not None and not 1 <= args.ddim_steps <= diffusion_steps:
        parser.error(f"DDIM needs between 1 and {diffusion_steps} steps.")
    if min(args.epochs, args.batch_size, args.lr) <= 0 or args.workers < 0:
        parser.error("Epochs, batch size, and learning rate must be positive. Workers cannot be negative.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Check your NVIDIA driver and PyTorch install.")
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    amp = device.type == "cuda" and not args.no_amp
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    try:
        if args.evaluate:
            weights = torch.load(args.evaluate, map_location="cpu", weights_only=True)
            gated = any(key.startswith("attention.gates.") for key in weights)
            if args.attention_gates and not gated:
                parser.error("This checkpoint was trained without attention gates.")
            model = build_model(False, attention_gates=gated)
            model.load_state_dict(weights)
            model.to(device)
            test_loader = make_loader(args.root / "prepared" / "test.csv", args, device)
            scores = evaluate(
                model, test_loader, device, amp, ddim_steps=args.ddim_steps, sample_seed=args.sample_seed
            )
            print(f"Test results on {len(test_loader.dataset)} pairs")
            for name, value in scores.items():
                print(f"{name}: {value:.6f}")
        else:
            pretrained = not args.from_scratch
            if supports_random_init:
                print(f"Encoder initialization: {'ImageNet' if pretrained else 'random'}", flush=True)
            model = build_model(pretrained, attention_gates=args.attention_gates).to(device)
            train(model, args, device, amp, model_name, loss_fn)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{model_name} run failed: {error}\n")
