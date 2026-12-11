"""Train the small U-Net or score a saved checkpoint on the labeled test set."""

import argparse
import csv
from pathlib import Path
import random

import torch
from torch.utils.data import DataLoader

from depth_bench.data import DEFAULT_ROOT, NYUDepthDataset
from depth_bench.unet import SmallUNet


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


def predict_batch(model, batch, device, amp):
    rgb = batch["rgb"].to(device, non_blocking=True)
    depth = batch["depth"].to(device, non_blocking=True)
    valid = batch["valid"].to(device, non_blocking=True)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
        prediction = model(rgb)
    return prediction, depth, valid


def train_epoch(model, loader, optimizer, scaler, device, amp):
    model.train()
    totals = torch.zeros(2, device=device, dtype=torch.float64)
    for step, batch in enumerate(loader, start=1):
        if not batch["valid"].any():
            continue

        optimizer.zero_grad(set_to_none=True)
        prediction, target, valid = predict_batch(model, batch, device, amp)
        error_sum = ((prediction - target).abs() * valid).sum()
        count = valid.sum()
        loss = error_sum / count
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        totals += torch.stack((error_sum.detach(), count))

        if step % 250 == 0:
            print(f"  {step}/{len(loader)} batches", flush=True)

    error, count = totals.tolist()
    if not count:
        raise ValueError("The training split has no valid depth pixels.")
    return error / count


@torch.inference_mode()
def evaluate(model, loader, device, amp):
    model.eval()
    totals = torch.zeros(len(METRICS) + 1, device=device, dtype=torch.float64)
    for batch in loader:
        prediction, target, valid = predict_batch(model, batch, device, amp)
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


def train(model, args, device, amp):
    train_folder = "prepared" if args.train_set == "labeled" else "prepared_50k"
    train_loader = make_loader(args.root / train_folder / "train.csv", args, device, train=True)
    val_loader = make_loader(args.root / "prepared" / "val.csv", args, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    output = args.output or Path("runs") / f"unet-{args.train_set}-seed{args.seed}"
    output.mkdir(parents=True, exist_ok=False)
    best_mae = float("inf")
    print(f"Training on {device} with {len(train_loader.dataset)} pairs. FP16: {amp}", flush=True)
    with (output / "history.csv").open("w", newline="", encoding="utf-8") as history:
        writer = csv.writer(history)
        writer.writerow(["epoch", "train_mae", *(f"val_{name}" for name in METRICS)])
        for epoch in range(1, args.epochs + 1):
            train_mae = train_epoch(model, train_loader, optimizer, scaler, device, amp)
            scores = evaluate(model, val_loader, device, amp)
            writer.writerow([epoch, train_mae, *(scores[name] for name in METRICS)])
            history.flush()
            val_mae = scores["mae"]
            print(f"Epoch {epoch}/{args.epochs}  train MAE {train_mae:.4f} m  val MAE {val_mae:.4f} m", flush=True)

            if val_mae < best_mae:
                best_mae = val_mae
                checkpoint = output / "best.pt"
                torch.save(model.state_dict(), checkpoint.with_suffix(".tmp"))
                checkpoint.with_suffix(".tmp").replace(checkpoint)

    print(f"Run saved in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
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
    parser.add_argument("--evaluate", type=Path, metavar="CHECKPOINT", help="Evaluate this checkpoint on test.csv")
    args = parser.parse_args()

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
    model = SmallUNet().to(device)

    try:
        if args.evaluate:
            model.load_state_dict(torch.load(args.evaluate, map_location=device, weights_only=True))
            test_loader = make_loader(args.root / "prepared" / "test.csv", args, device)
            scores = evaluate(model, test_loader, device, amp)
            print(f"Test results on {len(test_loader.dataset)} pairs")
            for name, value in scores.items():
                print(f"{name}: {value:.6f}")
        else:
            train(model, args, device, amp)
    except (OSError, ValueError) as error:
        parser.exit(1, f"U-Net run failed: {error}\n")


if __name__ == "__main__":
    main()
