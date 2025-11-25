from pathlib import Path

import pytest

try:
    import torch
except ImportError:  # pragma: no cover - handled by pytest skip
    pytest.skip("torch is required for smoke test", allow_module_level=True)

from mgmap import build_from_cfg, DATASETS, MODELS
from tools.train import load_config


def test_training_smoke(tmp_path):
    cfg = load_config(Path("configs/mgmap_minimal.py"))
    cfg["train"]["epochs"] = 1
    cfg["train"]["batch_size"] = 1

    dataset = build_from_cfg(cfg["dataset"], DATASETS)
    model = build_from_cfg(cfg["model"], MODELS)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    model.train()
    for batch in [dataset[0]]:
        losses = model(batch)
        loss = sum(v for v in losses.values())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    assert loss.item() >= 0
