from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

if __package__:
    from .common import data, losses, metrics, utils
    from .model import OutputSpaceDiscriminator, build_generator
else:
    from common import data, losses, metrics, utils
    from model import OutputSpaceDiscriminator, build_generator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TCASNet")
    parser.add_argument("--stage", choices=["supervised", "adversarial", "self_train", "full"], default="supervised")
    parser.add_argument("--source-images", type=Path, required=True, help="有标签源域影像目录")
    parser.add_argument("--source-labels", type=Path, required=True, help="有标签源域标签目录")
    parser.add_argument("--target-images", type=Path, help="无标签目标域影像目录；非 supervised 阶段必填")
    parser.add_argument("--target-train-split", type=Path, help="只使用此清单中的目标域影像训练，避免验证/测试泄漏")
    parser.add_argument("--eval-images", type=Path, help="独立验证集影像目录")
    parser.add_argument("--eval-labels", type=Path, help="独立验证集标签目录")
    parser.add_argument("--eval-split", type=Path, help="独立验证集清单")
    parser.add_argument("--split-dir", type=Path, help="preprocess.py 生成的 train.txt/val.txt 所在目录")
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    parser.add_argument(
        "--init-checkpoint",
        "--fine-tune-checkpoint",
        dest="init_checkpoint",
        type=Path,
        help="加载已有生成器权重进行微调；网络结构会自动从检查点读取",
    )
    parser.add_argument("--epochs", type=int, default=30, help="监督/对抗训练轮数")
    parser.add_argument("--self-epochs", type=int, default=10, help="full 模式下第二阶段自训练轮数")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument(
        "--base-channels", type=int, default=None,
        help="从零训练默认 64；微调时自动从检查点读取，不建议手工指定",
    )
    parser.add_argument(
        "--window-size", type=int, default=None,
        help="从零训练默认 8；微调时自动从检查点读取，不建议手工指定",
    )
    parser.add_argument(
        "--lr", type=float, default=None,
        help="从零训练默认 2.5e-4；加载检查点微调时默认 5e-5",
    )
    parser.add_argument("--disc-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--lambda-adv", type=float, default=0.8)
    parser.add_argument("--class-weights", choices=["auto", "none"], default="auto")
    parser.add_argument("--pseudo-ratio-start", type=float, default=0.2)
    parser.add_argument("--pseudo-ratio-end", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--multi-gpu",
        action="store_true",
        help="使用所有可见 CUDA 显卡进行 DataParallel 并行；batch-size 为所有显卡的总批量",
    )
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="amp", action="store_false")

    parser.add_argument("--max-train-samples", type=int, help="限制参与运行的样本数")
    parser.add_argument("--max-val-samples", type=int, help="限制参与运行的样本数")
    return parser.parse_args()


def make_loaders(args: argparse.Namespace):
    pairs = data.pair_images_and_masks(args.source_images, args.source_labels)
    if args.split_dir and (args.split_dir / "train.txt").exists():
        train_pairs = data.load_split_pairs(args.source_images, args.source_labels, args.split_dir / "train.txt")
        val_pairs = data.load_split_pairs(args.source_images, args.source_labels, args.split_dir / "val.txt")
    else:
        splits = data.split_pairs_by_scene(pairs, val_ratio=args.val_ratio, test_ratio=0.0, seed=args.seed)
        train_pairs, val_pairs = splits["train"], splits["val"]
    if args.max_train_samples:
        train_pairs = train_pairs[: args.max_train_samples]
    if args.max_val_samples:
        val_pairs = val_pairs[: args.max_val_samples]
    train_loader = DataLoader(
        data.SegmentationDataset(train_pairs, args.image_size, augment=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=len(train_pairs) >= args.batch_size,
    )
    if args.eval_split:
        if not args.eval_images or not args.eval_labels:
            raise ValueError("--eval-split 需要同时提供 --eval-images 和 --eval-labels")
        val_pairs = data.load_split_pairs(args.eval_images, args.eval_labels, args.eval_split)
    val_loader = DataLoader(
        data.SegmentationDataset(val_pairs, args.image_size, augment=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )
    target_loader = None
    if args.target_images:
        target_paths = data.list_images(args.target_images)
        if args.target_train_split:
            wanted = {s.strip() for s in args.target_train_split.read_text(encoding="utf-8").splitlines() if s.strip()}
            target_paths = [p for p in target_paths if p.stem in wanted]
            if len(target_paths) != len(wanted):
                raise ValueError("目标域训练清单中的影像名称未全部找到，或名称不唯一")
        if args.eval_split and args.target_train_split:
            eval_names = {s.strip() for s in args.eval_split.read_text(encoding="utf-8").splitlines() if s.strip()}
            if wanted & eval_names:
                raise ValueError("目标域训练集与验证集存在重叠")
        if args.max_train_samples:
            target_paths = target_paths[: args.max_train_samples]
        target_loader = DataLoader(
            data.ImageDataset(target_paths, args.image_size, augment=True),
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.workers,
            pin_memory=True,
            drop_last=len(target_paths) >= args.batch_size,
        )
    return train_pairs, train_loader, val_loader, target_loader


@torch.inference_mode()
def validate(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    scores = metrics.SegmentationMetrics(4)
    loss_sum, batches = 0.0, 0
    for images, labels, _ in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss_sum += float(F.cross_entropy(logits, labels).cpu())
        scores.update(logits.argmax(1), labels)
        batches += 1
    result = scores.compute()
    result["loss"] = loss_sum / max(1, batches)
    return result


def _next_target(iterator, loader):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def train_supervised_epoch(model, loader, optimizer, criterion, scaler, device, amp_enabled, step_state):
    model.train()
    total = 0.0
    for images, labels, _ in loader:
        step_state["step"] += 1
        utils.poly_lr(optimizer, step_state["base_lr"], step_state["step"], step_state["total_steps"])
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            loss = criterion(model(images), labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += float(loss.detach().cpu())
    return {"train_loss": total / max(1, len(loader))}


def train_adversarial_epoch(
    model, discriminator, source_loader, target_loader, optimizer_g, optimizer_d, criterion, scaler, device, amp_enabled, args, step_state
):
    model.train()
    discriminator.train()
    totals = {"seg_loss": 0.0, "adv_loss": 0.0, "disc_loss": 0.0}
    target_iterator = iter(target_loader)
    for source_images, source_labels, _ in source_loader:
        (target_images, _), target_iterator = _next_target(target_iterator, target_loader)
        step_state["step"] += 1
        utils.poly_lr(optimizer_g, args.lr, step_state["step"], step_state["total_steps"])
        utils.poly_lr(optimizer_d, args.disc_lr, step_state["step"], step_state["total_steps"])
        source_images = source_images.to(device, non_blocking=True)
        source_labels = source_labels.to(device, non_blocking=True)
        target_images = target_images.to(device, non_blocking=True)

        optimizer_d.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            with torch.no_grad():
                source_prob = model(source_images).softmax(1)
                target_prob = model(target_images).softmax(1)
            disc_loss = 0.5 * (
                losses.masked_bce_with_logits(discriminator(source_prob), 1.0)
                + losses.masked_bce_with_logits(discriminator(target_prob), 0.0)
            )
        scaler.scale(disc_loss).backward()
        scaler.step(optimizer_d)
        scaler.update()

        for parameter in discriminator.parameters():
            parameter.requires_grad_(False)
        optimizer_g.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            source_logits = model(source_images)
            target_logits = model(target_images)
            seg_loss = criterion(source_logits, source_labels)
            adv_loss = losses.masked_bce_with_logits(discriminator(target_logits.softmax(1)), 1.0)
            generator_loss = seg_loss + args.lambda_adv * adv_loss
        scaler.scale(generator_loss).backward()
        scaler.step(optimizer_g)
        scaler.update()
        for parameter in discriminator.parameters():
            parameter.requires_grad_(True)

        totals["seg_loss"] += float(seg_loss.detach().cpu())
        totals["adv_loss"] += float(adv_loss.detach().cpu())
        totals["disc_loss"] += float(disc_loss.detach().cpu())
    return {key: value / max(1, len(source_loader)) for key, value in totals.items()}


def train_self_epoch(model, target_loader, optimizer, scaler, device, amp_enabled, keep_ratio, step_state):
    model.train()
    total_loss, used = 0.0, 0
    threshold_sums = torch.zeros(4)
    for images, _ in target_loader:
        step_state["step"] += 1
        utils.poly_lr(optimizer, step_state["base_lr"], step_state["step"], step_state["total_steps"])
        images = images.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            pseudo, thresholds = losses.class_balanced_pseudo_labels(logits.detach().softmax(1), keep_ratio)
            if (pseudo != 255).any():
                loss = F.cross_entropy(logits, pseudo, ignore_index=255)
            else:
                loss = logits.sum() * 0.0
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += float(loss.detach().cpu())
        threshold_sums += torch.tensor(thresholds)
        used += 1
    return {
        "self_loss": total_loss / max(1, used),
        "keep_ratio": keep_ratio,
        "class_thresholds": (threshold_sums / max(1, used)).tolist(),
    }


def main() -> None:
    args = parse_args()
    utils.set_seed(args.seed)
    device = utils.choose_device(args.device)
    amp_enabled = bool(args.amp and device.type == "cuda")
    if args.stage != "supervised" and args.target_images is None:
        raise ValueError("adversarial/self_train/full 阶段必须提供 --target-images")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_pairs, source_loader, val_loader, target_loader = make_loaders(args)
    if not source_loader:
        raise ValueError("训练集为空")

    checkpoint_metadata: dict = {}
    if args.init_checkpoint:
        if not args.init_checkpoint.exists():
            raise FileNotFoundError(f"微调权重不存在: {args.init_checkpoint}")
        loaded = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        checkpoint_metadata = loaded if isinstance(loaded, dict) else {}
        architecture = checkpoint_metadata.get("architecture", {})
        checkpoint_base = architecture.get("base_channels")
        checkpoint_window = architecture.get("window_size")
        checkpoint_classes = architecture.get("num_classes", 4)
        if checkpoint_classes != 4:
            raise ValueError(f"检查点类别数为 {checkpoint_classes}，当前任务要求 4 类")
        if args.base_channels is not None and checkpoint_base is not None and args.base_channels != checkpoint_base:
            raise ValueError(
                f"--base-channels={args.base_channels} 与检查点中的 {checkpoint_base} 不一致；"
                "微调时请省略该参数"
            )
        if args.window_size is not None and checkpoint_window is not None and args.window_size != checkpoint_window:
            raise ValueError(
                f"--window-size={args.window_size} 与检查点中的 {checkpoint_window} 不一致；"
                "微调时请省略该参数"
            )
        args.base_channels = checkpoint_base or args.base_channels or 64
        args.window_size = checkpoint_window or args.window_size or 8
    else:
        args.base_channels = args.base_channels or 64
        args.window_size = args.window_size or 8

    args.lr = args.lr if args.lr is not None else (5e-5 if args.init_checkpoint else 2.5e-4)
    model = build_generator(4, args.base_channels, args.window_size).to(device)
    discriminator = OutputSpaceDiscriminator(4, max(16, args.base_channels)).to(device)
    if args.init_checkpoint:
        utils.load_model_state(model, args.init_checkpoint, device)
        print(
            f"已加载微调权重: {args.init_checkpoint} "
            f"(原 epoch={checkpoint_metadata.get('epoch', 'unknown')}, "
            f"stage={checkpoint_metadata.get('stage', 'unknown')})"
        )

    gpu_count = torch.cuda.device_count() if device.type == "cuda" else 0
    if args.multi_gpu and gpu_count > 1:
        model = torch.nn.DataParallel(model)
        discriminator = torch.nn.DataParallel(discriminator)
        print(f"多卡并行已启用：{gpu_count} 张 GPU，总 batch-size={args.batch_size}")
    elif args.multi_gpu:
        print(f"当前检测到 {gpu_count} 张 CUDA GPU，继续使用单卡模式")

    weights = data.compute_class_weights(train_pairs).to(device) if args.class_weights == "auto" else None
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    optimizer_g = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay)
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=args.disc_lr, betas=(0.9, 0.999), weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    phases = [(args.stage, args.epochs)]
    if args.stage == "full":
        phases = [("adversarial", args.epochs), ("self_train", args.self_epochs)]
    total_steps = sum(
        epochs * (len(target_loader) if phase == "self_train" else len(source_loader)) for phase, epochs in phases
    )
    step_state = {"step": 0, "total_steps": max(1, total_steps), "base_lr": args.lr}
    best_miou = -1.0
    global_epoch = 0
    print(
        f"device={device}, train={len(source_loader.dataset)}, val={len(val_loader.dataset)}, "
        f"stage={args.stage}, base_channels={args.base_channels}, window_size={args.window_size}, lr={args.lr:g}"
    )
    if weights is not None:
        print("class weights:", {name: round(float(value), 3) for name, value in zip(data.CLASS_NAMES, weights.cpu())})

    for phase, epochs in phases:
        for phase_epoch in range(epochs):
            global_epoch += 1
            if phase == "supervised":
                train_log = train_supervised_epoch(
                    model, source_loader, optimizer_g, criterion, scaler, device, amp_enabled, step_state
                )
            elif phase == "adversarial":
                train_log = train_adversarial_epoch(
                    model, discriminator, source_loader, target_loader, optimizer_g, optimizer_d,
                    criterion, scaler, device, amp_enabled, args, step_state
                )
            else:
                progress = phase_epoch / max(1, epochs - 1)
                keep_ratio = args.pseudo_ratio_start + progress * (args.pseudo_ratio_end - args.pseudo_ratio_start)
                train_log = train_self_epoch(
                    model, target_loader, optimizer_g, scaler, device, amp_enabled, keep_ratio, step_state
                )

            val_log = validate(model, val_loader, device)
            log = {"epoch": global_epoch, "phase": phase, **train_log, "val": val_log}
            rounded_log = utils.round_floats(log, 3)
            utils.append_jsonl(args.output_dir / "history.jsonl", rounded_log)
            console_log = {
                **rounded_log,
                "val": {
                    key: value
                    for key, value in rounded_log["val"].items()
                    if key != "confusion_matrix"
                },
            }
            print(json.dumps(console_log, ensure_ascii=False))
            metadata = {
                "epoch": global_epoch,
                "stage": phase,
                "architecture": utils.unwrap_model(model).architecture_config(),
                "output_label_encoding": {"background": 0, "tree": 1, "shrub": 2, "grass": 3},
                "class_names": data.CLASS_NAMES,
                "metrics": utils.round_floats(val_log, 3),
            }
            if args.init_checkpoint:
                metadata["initialized_from"] = str(args.init_checkpoint.resolve())
                metadata["source_checkpoint_epoch"] = checkpoint_metadata.get("epoch")
            utils.save_checkpoint(args.output_dir / "last.pt", model, optimizer_g, **metadata)
            if val_log["miou_vegetation"] > best_miou:
                best_miou = float(val_log["miou_vegetation"])
                utils.save_checkpoint(args.output_dir / "best.pt", model, optimizer_g, **metadata)
    print(f"训练完成，最佳植被 mIoU={best_miou:.3f}，权重位于 {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
