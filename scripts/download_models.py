"""Populate the shared Hugging Face cache without starting a job."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from huggingface_hub import snapshot_download

from app.core.config import get_settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=["all", "analysis", "generation"], default="all")
    parser.add_argument("--download", action="store_true", help="Explicitly allow network downloads; default checks the cache")
    parser.add_argument("--controlnet", action="store_true", help="Include optional depth ControlNet")
    args = parser.parse_args()
    settings = get_settings()
    ids = []
    if args.group in {"all", "analysis"}:
        ids.extend([settings.sam2_model_id, settings.depth_model_id])
    if args.group in {"all", "generation"}:
        ids.append(settings.inpaint_model_id)
        if args.controlnet:
            ids.append(settings.controlnet_model_id)
    for model_id in ids:
        print(f"Caching {model_id}", flush=True)
        snapshot_download(
            repo_id=model_id,
            cache_dir=str(settings.model_cache_dir),
            token=settings.hf_token or None,
            local_files_only=not args.download,
            allow_patterns=["*.json", "*.txt", "*.model", "*.safetensors"],
        )


if __name__ == "__main__":
    main()
