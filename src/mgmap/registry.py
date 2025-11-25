"""Lightweight registry utilities inspired by MMCV.

These helpers allow modules to be registered under string keys and then
constructed from configuration dictionaries, mirroring a subset of the
MMCV/MMDetection API surface used by MGMap. The implementation is intentionally
minimal: it only supports basic class registration and instantiation via
``build_from_cfg``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Type


class Registry:
    """A minimal registry for storing callables by name."""

    def __init__(self, name: str):
        self._name = name
        self._module_dict: Dict[str, Callable[..., Any]] = {}

    def register_module(self, cls: Optional[Callable[..., Any]] = None, *, name: Optional[str] = None):
        """Register a callable.

        This can be used as a decorator or a direct call.
        """

        def _register(obj):
            key = name or obj.__name__
            if key in self._module_dict:
                raise KeyError(f"{key} is already registered in {self._name}")
            self._module_dict[key] = obj
            return obj

        if cls is not None:
            return _register(cls)
        return _register

    def get(self, key: str) -> Callable[..., Any]:
        if key not in self._module_dict:
            raise KeyError(f"{key} is not registered in {self._name}")
        return self._module_dict[key]


@dataclass
class Config:
    type: str
    kwargs: Dict[str, Any]


def build_from_cfg(cfg: Dict[str, Any], registry: Registry, default_args: Optional[Dict[str, Any]] = None):
    """Instantiate an object from a config dictionary.

    Args:
        cfg: configuration with a mandatory ``type`` key.
        registry: the :class:`Registry` containing available callables.
        default_args: optional arguments that override or extend ``cfg``.
    """
    if "type" not in cfg:
        raise KeyError("Config must contain the key `type`.")
    args = dict(cfg)
    obj_type = args.pop("type")
    if default_args:
        args = {**args, **default_args}
    cls_or_fn = registry.get(obj_type)
    return cls_or_fn(**args)


# Common registries used throughout the lightweight MGMap stack.
DATASETS = Registry("datasets")
MODELS = Registry("models")
BACKBONES = Registry("backbones")
HEADS = Registry("heads")
LOSSES = Registry("losses")
ASSIGNERS = Registry("assigners")
TRANSFORMERS = Registry("transformers")
