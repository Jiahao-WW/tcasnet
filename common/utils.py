from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, "module") else model


def round_floats(value, digits: int = 3):
    if isinstance(value, float):
        return round(value, digits)
    if isinstance(value, dict):
        return {key: round_floats(item, digits) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [round_floats(item, digits) for item in value]
    return value


def save_checkpoint(path: str | Path, model: torch.nn.Module, optimizer=None, **metadata) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model_state": unwrap_model(model).state_dict(), **metadata}
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    torch.save(payload, path)


def load_model_state(model: torch.nn.Module, checkpoint_path: str | Path, device: torch.device, strict: bool = True) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = checkpoint.get("model_state", checkpoint)
    unwrap_model(model).load_state_dict(state, strict=strict)
    return checkpoint if isinstance(checkpoint, dict) else {}


def append_jsonl(path: str | Path, values: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(values, ensure_ascii=False) + "\n")


def poly_lr(optimizer: torch.optim.Optimizer, base_lr: float, step: int, total_steps: int, power: float = 0.9) -> float:
    lr = base_lr * max(0.0, 1.0 - step / max(1, total_steps)) ** power
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr
