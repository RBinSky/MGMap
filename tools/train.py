"""Minimal training entrypoint for MGMap-lite."""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
from typing import Any, Dict

import torch
from torch.utils.data import DataLoader

from mgmap import DATASETS, MODELS, build_from_cfg


def load_config(path: Path) -> Dict[str, Any]:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)  # type: ignore[attr-defined]
    return {k: getattr(module, k) for k in dir(module) if not k.startswith("__")}


def main():
    parser = argparse.ArgumentParser(description="Train MGMap-lite on dummy data")
    parser.add_argument("config", type=str, help="Path to config python file")
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    dataset = build_from_cfg(cfg["dataset"], DATASETS)
    dataloader = DataLoader(dataset, batch_size=cfg["train"].get("batch_size", 1))

    model = build_from_cfg(cfg["model"], MODELS)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["train"].get("lr", 1e-3), weight_decay=cfg["train"].get("weight_decay", 0.0)
    )

    model.train()
    for epoch in range(cfg["train"].get("epochs", 1)):
        total_loss = 0.0
        for batch in dataloader:
            optimizer.zero_grad()
            losses = model(batch)
            loss = sum(v for v in losses.values())
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}: loss={total_loss/len(dataloader):.4f}")

    checkpoint = {
        "model_state": model.state_dict(),
        "cfg": cfg,
    }
    ckpt_path = Path("work_dirs") / "mgmap_minimal.pth"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, ckpt_path)
    print(f"Saved checkpoint to {ckpt_path}")


if __name__ == "__main__":
    main()
