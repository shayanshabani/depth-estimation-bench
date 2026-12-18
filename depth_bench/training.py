"""Shared training and test evaluation for the NYU Depth V2 models."""

import argparse
import csv
from functools import partial
import math
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from .data import DEFAULT_ROOT, MAX_DEPTH_M, NYUDepthDataset


METRICS = ("mae", "abs_rel", "rmse", "log10", "delta1", "delta2", "delta3")
ERROR_MAX_M = 2.0
COLOR_STOPS = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
COLOR_VALUES = np.array(
    [[15, 12, 45], [95, 24, 125], [185, 55, 85], [245, 140, 40], [252, 245, 165]],
    dtype=np.float32,
)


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
        if not torch.isfinite(torch.stack((loss.detach(), error_sum.detach()))).all():
            raise ValueError(f"Non-finite loss or depth error at batch {step}.")
        scaler.scale(loss).backward()
        if not amp:
            # With AMP, GradScaler already skips overflowing updates.
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            torch.nn.utils.get_total_norm(grads, error_if_nonfinite=True)
            del grads
        scaler.step(optimizer)
        scaler.update()
        totals += torch.stack((error_sum.detach(), count, loss.detach() * count))

        if step % 250 == 0:
            print(f"  {step}/{len(loader)} batches", flush=True)

    error, count, loss_total = totals.tolist()
    if not count:
        raise ValueError("The training split has no valid depth pixels.")
    return error / count, loss_total / count


def metric_sums(prediction, target, valid):
    prediction, target = prediction[valid], target[valid]
    error = (prediction - target).abs()
    ratio = torch.maximum(prediction / target, target / prediction)
    return torch.stack((
        error.sum(),
        (error / target).sum(),
        error.square().sum(),
        (prediction.log10() - target.log10()).abs().sum(),
        (ratio < 1.25).sum(),
        (ratio < 1.25**2).sum(),
        (ratio < 1.25**3).sum(),
        valid.sum(),
    )).to(torch.float64)


def sums_to_scores(totals):
    sums = totals.tolist()
    count = sums.pop()
    if not count:
        raise ValueError("The evaluation split has no valid depth pixels.")
    scores = {name: total / count for name, total in zip(METRICS, sums)}
    scores["rmse"] **= 0.5
    if not all(math.isfinite(value) for value in scores.values()):
        raise ValueError("Non-finite evaluation metric. Check the predictions and depth values.")
    return scores


def colorize_map(values, scale, valid=None):
    normalized = np.clip(values / scale, 0.0, 1.0)
    channels = [np.interp(normalized, COLOR_STOPS, COLOR_VALUES[:, c]) for c in range(3)]
    image = np.stack(channels, axis=-1).round().astype(np.uint8)
    if valid is not None:
        image[~valid] = 0
    return image


def save_example(folder, frame_id, rgb, target, prediction, valid):
    folder.mkdir(parents=True, exist_ok=True)
    target_np = target.squeeze(0).float().cpu().numpy()
    pred_np = prediction.squeeze(0).float().cpu().numpy()
    valid_np = valid.squeeze(0).cpu().numpy()
    rgb_np = (rgb.permute(1, 2, 0).cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)
    rgb_size = (pred_np.shape[1], pred_np.shape[0])
    rgb_panel = np.asarray(Image.fromarray(rgb_np).resize(rgb_size, Image.Resampling.BILINEAR))

    millimeters = np.maximum(1, np.rint(np.clip(pred_np, 0.0, MAX_DEPTH_M) * 1000)).astype(np.uint16)
    Image.fromarray(millimeters).save(folder / f"{frame_id}_pred_mm.png")

    strip = np.concatenate((
        rgb_panel,
        colorize_map(target_np, MAX_DEPTH_M, valid_np),
        colorize_map(pred_np, MAX_DEPTH_M),
        colorize_map(np.abs(pred_np - target_np), ERROR_MAX_M, valid_np),
    ), axis=1)
    Image.fromarray(strip).save(folder / f"{frame_id}_preview.png")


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
        totals += metric_sums(prediction, target, valid)
    return sums_to_scores(totals)


@torch.inference_mode()
def evaluate_test(model, loader, device, amp, output_dir, *, ddim_steps=None, sample_seed=42):
    model.eval()
    rows = loader.dataset.rows
    total_items = len(rows)
    example_indices = {round(i * (total_items - 1) / 4) for i in range(5)} if total_items > 1 else {0}

    if device.type == "cuda":
        warmup_batch = min(loader.batch_size, total_items)
        warmup_rgb = torch.zeros((warmup_batch, *loader.dataset[0]["rgb"].shape), device=device)
        warmup_predict = model
        if ddim_steps is not None:
            warmup_gen = torch.Generator(device=device).manual_seed(0)
            warmup_predict = partial(model, steps=ddim_steps, generator=warmup_gen)
        for _ in range(2):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                warmup_predict(warmup_rgb)
        torch.cuda.synchronize(device)

    predict = model
    if ddim_steps is not None:
        generator = torch.Generator(device=device).manual_seed(sample_seed)
        predict = partial(model, steps=ddim_steps, generator=generator)

    suffix = ""
    if ddim_steps is not None:
        suffix = f"_ddim{ddim_steps}" if sample_seed == 42 else f"_ddim{ddim_steps}_seed{sample_seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    examples_dir = output_dir / f"examples{suffix}"

    totals = torch.zeros(len(METRICS) + 1, device=device, dtype=torch.float64)
    per_image_rows = []
    elapsed = 0.0
    offset = 0
    for batch in loader:
        rgb, target, valid = move_batch(batch, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            prediction = predict(rgb)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed += time.perf_counter() - start

        totals += metric_sums(prediction, target, valid)
        for index in range(rgb.shape[0]):
            item_index = offset + index
            row = rows[item_index]
            item_totals = metric_sums(prediction[index], target[index], valid[index])
            valid_pixels = int(item_totals[-1].item())
            item_scores = sums_to_scores(item_totals) if valid_pixels else dict.fromkeys(METRICS, 0.0)
            per_image_rows.append([
                row["id"], row["scene"], valid_pixels, *(item_scores[name] for name in METRICS)
            ])
            if item_index in example_indices:
                save_example(examples_dir, row["id"], rgb[index], target[index], prediction[index], valid[index])
        offset += rgb.shape[0]

    scores = sums_to_scores(totals)
    params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    fps = total_items / max(elapsed, 1e-9)

    extra_headers = ["ddim_steps", "sample_seed"] if ddim_steps is not None else []
    extra_values = [ddim_steps, sample_seed] if ddim_steps is not None else []
    summary_path = output_dir / f"test_metrics{suffix}.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as summary_file:
        writer = csv.writer(summary_file)
        writer.writerow([*METRICS, "params", "trainable_params", "fps", *extra_headers])
        writer.writerow([*(scores[name] for name in METRICS), params, trainable_params, fps, *extra_values])

    per_image_path = output_dir / f"test_per_image{suffix}.csv"
    with per_image_path.open("w", newline="", encoding="utf-8") as per_image_file:
        writer = csv.writer(per_image_file)
        writer.writerow(["id", "scene", "valid_pixels", *METRICS])
        writer.writerows(per_image_rows)

    return scores, params, trainable_params, fps, summary_path


def train(model, args, device, amp, model_name, loss_fn):
    train_folder = "prepared" if args.train_set == "labeled" else "prepared_50k"
    train_loader = make_loader(args.root / train_folder / "train.csv", args, device, train=True)
    val_loader = make_loader(args.root / "prepared" / "val.csv", args, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    init_suffix = "-scratch" if args.from_scratch else ""
    if args.predict_depth:
        init_suffix = "-x0"
    gate_suffix = "-gated" if args.attention_gates else ""
    run_name = f"{model_name}-{args.train_set}-seed{args.seed}{init_suffix}{gate_suffix}"
    output = args.output or Path("runs/manual") / run_name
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
            print(f"Starting epoch {epoch}/{args.epochs}", flush=True)
            train_mae, train_loss = train_epoch(
                model, train_loader, optimizer, scaler, device, amp, loss_fn, diffusion=diffusion
            )
            if not math.isfinite(train_mae) or not math.isfinite(train_loss):
                raise ValueError(f"Non-finite training result in epoch {epoch}.")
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
    parser.add_argument("--output", type=Path, help="Directory for training or evaluation outputs")
    parser.add_argument("--attention-gates", action="store_true", help="Enable attention gates on decoder skips")
    parser.add_argument("--evaluate", type=Path, metavar="CHECKPOINT", help="Evaluate this checkpoint on test.csv")
    parser.set_defaults(ddim_steps=None, sample_seed=42, from_scratch=False, predict_depth=False)
    if supports_random_init:
        parser.add_argument("--from-scratch", action="store_true", help="Train with a randomly initialized encoder")
    if diffusion_steps is not None:
        parser.add_argument("--predict-depth", action="store_true",
                            help="Train diffusion to predict normalized clean depth (x0) instead of noise")
        parser.add_argument("--ddim-steps", type=int, default=10, help="Sampling steps for validation and test")
        parser.add_argument("--sample-seed", type=int, default=42, help="Seed for the initial DDIM noise")
    args = parser.parse_args()

    if args.evaluate and args.predict_depth:
        parser.error("--predict-depth only applies to training. Evaluation reads the checkpoint target.")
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
            if diffusion_steps is not None:
                build_model = partial(build_model, predict_depth="depth_target" in weights)
            model = build_model(False, attention_gates=gated)
            model.load_state_dict(weights)
            model.to(device)
            test_loader = make_loader(args.root / "prepared" / "test.csv", args, device)
            eval_dir = args.output or args.evaluate.parent
            scores, params, trainable_params, fps, summary_path = evaluate_test(
                model,
                test_loader,
                device,
                amp,
                eval_dir,
                ddim_steps=args.ddim_steps,
                sample_seed=args.sample_seed,
            )
            print(f"Test results on {len(test_loader.dataset)} pairs")
            print(f"params: {params} (trainable: {trainable_params})")
            print(f"fps: {fps:.2f}")
            for name, value in scores.items():
                print(f"{name}: {value:.6f}")
            print(f"Saved {summary_path}")
        else:
            if diffusion_steps is not None:
                print("Diffusion target:", "clean depth" if args.predict_depth else "noise", flush=True)
                build_model = partial(build_model, predict_depth=args.predict_depth)
            pretrained = not args.from_scratch
            if supports_random_init:
                print(f"Encoder initialization: {'ImageNet' if pretrained else 'random'}", flush=True)
            model = build_model(pretrained, attention_gates=args.attention_gates).to(device)
            train(model, args, device, amp, model_name, loss_fn)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{model_name} run failed: {error}\n")
