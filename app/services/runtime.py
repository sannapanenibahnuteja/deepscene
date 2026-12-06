"""Lazy inference runtime shared by the real model services."""

from __future__ import annotations

import gc
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.core.config import Settings

logger = logging.getLogger(__name__)


class InferenceRuntime:
    """Import torch only when inference starts, never during API startup."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._device: str | None = None

    @property
    def device(self) -> str:
        if self._device is None:
            import torch

            torch.set_num_threads(self.settings.torch_num_threads)
            available = torch.cuda.is_available()
            requested = self.settings.device
            if requested == "cuda" and not available:
                logger.warning("CUDA requested but unavailable; using CPU float32")
            self._device = "cuda" if available and requested != "cpu" else "cpu"
        return self._device

    @property
    def dtype(self) -> Any:
        import torch

        return torch.float16 if self.device == "cuda" else torch.float32

    def pretrained_options(self) -> dict[str, Any]:
        self.settings.model_cache_dir.mkdir(parents=True, exist_ok=True)
        return {
            "cache_dir": str(self.settings.model_cache_dir),
            "token": self.settings.hf_token or None,
            "local_files_only": self.settings.model_local_files_only,
        }

    def model_path(self, model_id: str) -> str:
        """Resolve cached snapshots first; local paths prevent metadata HTTP calls."""
        from huggingface_hub import snapshot_download
        from app.services.errors import ModelCacheError

        if Path(model_id).is_dir():
            return model_id
        try:
            return snapshot_download(repo_id=model_id, cache_dir=str(self.settings.model_cache_dir), local_files_only=True)
        except (OSError, ValueError):
            if self.settings.model_local_files_only:
                raise ModelCacheError("Required model is not cached. Connect once and run scripts/download_models.py --download, then retry offline.") from None
        return model_id

    def clear_memory(self) -> None:
        gc.collect()
        if self._device == "cuda":
            import torch

            torch.cuda.empty_cache()


def move_inputs(inputs: Any, device: str, dtype: Any) -> dict[str, Any]:
    """Keep point labels and image dimensions integer while moving tensors."""
    import torch

    return {
        name: value.to(device=device, dtype=dtype if value.is_floating_point() else value.dtype)
        if isinstance(value, torch.Tensor)
        else value
        for name, value in inputs.items()
    }
