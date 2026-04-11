"""Model registry.

DL models register via decorator and receive (num_channels, window_size, num_classes).
Classical ML models are handled separately by the engine.
"""

from typing import Dict, Optional, Type

import torch.nn as nn

_REGISTRY: Dict[str, Type[nn.Module]] = {}
_CLASSICAL = {"random_forest", "xgboost", "svm"}


def register_model(name: str):
    """Decorator to register a PyTorch model class."""
    def wrapper(cls: Type[nn.Module]):
        _REGISTRY[name] = cls
        return cls
    return wrapper


def create_model(
    name: str,
    num_channels: int,
    window_size: int,
    num_classes: int,
    **kwargs,
) -> nn.Module:
    """Instantiate a registered DL model."""
    if name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY.keys()))
        raise ValueError(
            f"Unknown model '{name}'. Registered DL models: {available}"
        )
    return _REGISTRY[name](
        num_channels=num_channels,
        window_size=window_size,
        num_classes=num_classes,
        **kwargs,
    )


def list_models():
    """Return names of all registered DL models."""
    return sorted(_REGISTRY.keys())


def is_classical(name: str) -> bool:
    """Check if a model name refers to a classical ML model."""
    return name in _CLASSICAL
