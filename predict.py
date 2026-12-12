from __future__ import annotations

import argparse
from pathlib import Path

import torch

if __package__:
    from .common import inference, utils
    from .model import build_generator
else:
    from common import inference, utils
    from model import build_generator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TCASNet 滑窗预测")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="输出灰度掩膜，建议 .tif")
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--base-channels", type=int, default=None, help="通常从权重自动读取")
    parser.add_argument("--window-size", type=int, default=None, help="通常从权重自动读取")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--save-probabilities", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = utils.choose_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    architecture = checkpoint.get("architecture", {}) if isinstance(checkpoint, dict) else {}
    base_channels = args.base_channels or architecture.get("base_channels", 64)
    window_size = args.window_size or architecture.get("window_size", 8)
    model = build_generator(4, base_channels, window_size).to(device)
    utils.load_model_state(model, args.checkpoint, device)
    outputs = inference.predict_file(
        model,
        args.input,
        args.output,
        device,
        tile_size=args.tile_size,
        overlap=args.overlap,
        batch_size=args.batch_size,
        save_probabilities=args.save_probabilities,
    )
    print("预测完成：")
    for path in outputs:
        print(path.resolve())


if __name__ == "__main__":
    main()
