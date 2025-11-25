"""Run a saved MGMap-lite checkpoint for inference."""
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
    parser = argparse.ArgumentParser(description="Test MGMap-lite checkpoint")
    parser.add_argument("config", type=str)
    parser.add_argument("checkpoint", type=str)
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    dataset = build_from_cfg(cfg["dataset"], DATASETS)
    dataloader = DataLoader(dataset, batch_size=1)

    model = build_from_cfg(cfg["model"], MODELS)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            outputs = model(batch)
            print(f"Sample {i}: points shape {outputs['points'].shape}, logits shape {outputs['logits'].shape}")
            if i >= 2:
                break


if __name__ == "__main__":
    main()
