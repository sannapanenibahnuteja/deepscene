"""RealVisXL nine-channel inpainting with SDXL depth ControlNet."""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Callable

import numpy as np
from PIL import Image

from app.services.fusion import depth_control_image
from app.services.runtime import InferenceRuntime

logger = logging.getLogger(__name__)


class GenerationService:
    def __init__(self, runtime: InferenceRuntime) -> None:
        self.runtime = runtime
        self.pipeline: Any = None
        self.controlnet_enabled = False
        self.last_metadata: dict[str, Any] = {}

    def load(self, use_controlnet: bool = False) -> None:
        if self.pipeline is not None and self.controlnet_enabled == use_controlnet:
            return
        if self.pipeline is not None:
            self.unload()
        from diffusers import (
            ControlNetModel,
            StableDiffusionXLControlNetInpaintPipeline,
            StableDiffusionXLInpaintPipeline,
        )

        options = self.runtime.pretrained_options()
        pipeline_class = StableDiffusionXLInpaintPipeline
        extra = {}
        if use_controlnet:
            controlnet = ControlNetModel.from_pretrained(
                self.runtime.settings.controlnet_model_id,
                torch_dtype=self.runtime.dtype,
                variant=self.runtime.settings.controlnet_variant or None,
                use_safetensors=True,
                **options,
            )
            if controlnet.config.conditioning_channels != 3 or controlnet.config.in_channels != 4:
                raise ValueError("This adapter requires an SDXL depth ControlNet with 3 condition channels and 4 latent channels")
            extra["controlnet"] = controlnet
            pipeline_class = StableDiffusionXLControlNetInpaintPipeline
        self.pipeline = pipeline_class.from_pretrained(
            self.runtime.settings.inpaint_model_id,
            **extra,
            torch_dtype=self.runtime.dtype,
            variant=self.runtime.settings.inpaint_variant or None,
            use_safetensors=True,
            add_watermarker=False,
            **options,
        )
        self.controlnet_enabled = use_controlnet
        if self.pipeline.unet.config.in_channels != 9:
            self.unload()
            raise ValueError("INPAINT_MODEL_ID must be a nine-channel SDXL inpainting checkpoint")
        self.pipeline.enable_vae_slicing()
        self.pipeline.enable_vae_tiling()
        self.pipeline.set_progress_bar_config(disable=True)
        if self.runtime.device == "cuda" and self.runtime.settings.enable_cpu_offload:
            self.pipeline.enable_model_cpu_offload()
        else:
            self.pipeline.to(self.runtime.device)

    def generate(
        self,
        image: Image.Image,
        mask: np.ndarray,
        scene_tensor: Any,
        params: dict[str, Any],
        progress: Callable[[str, int], None],
    ) -> Image.Image:
        import torch

        if mask.shape != (image.height, image.width) or not np.any(mask):
            raise ValueError("Generation requires a nonempty mask matching the image")
        if image.width % 8 or image.height % 8:
            raise ValueError("Generation image dimensions must be multiples of eight")
        seed = int(params["seed"])
        strength = float(params.get("strength", 1.0))
        # The source depth describes the empty surface, not the requested object.
        # Applying it strongly can force inpainting to reconstruct the empty plane.
        # Keep depth conditioning opt-in until a target-object depth map is supplied.
        control_scale = float(params.get("controlnet_conditioning_scale", 0.0))
        self.load(use_controlnet=control_scale > 0)
        requested_steps = int(params.get("steps", 30))
        # Diffusers floors steps * strength. Ensure legal API combinations such
        # as one step with strength 0.5 still execute one denoising step.
        actual_steps = max(requested_steps, math.ceil(1 / strength))
        effective_steps = max(1, int(actual_steps * strength))
        started = time.monotonic()
        logger.info("Generation starting: pipeline=%s size=%sx%s steps=%s controlnet=%s",
                    type(self.pipeline).__name__, image.width, image.height, effective_steps, self.controlnet_enabled)

        def on_step_end(_pipeline: Any, step: int, _timestep: Any, values: dict[str, Any]) -> dict[str, Any]:
            progress("generation", min(80, 40 + int(40 * (step + 1) / effective_steps)))
            logger.info("Generation step %s/%s completed after %.1fs", step + 1, effective_steps, time.monotonic() - started)
            return values

        generator = torch.Generator(device="cpu").manual_seed(seed)
        control_args = {}
        if self.controlnet_enabled:
            control_args = {
                "control_image": depth_control_image(scene_tensor),
                "controlnet_conditioning_scale": control_scale,
                "control_guidance_end": 0.8,
            }
        with torch.inference_mode():
            result = self.pipeline(
                prompt=str(params["prompt"]),
                negative_prompt=str(params.get("negative_prompt", "")),
                image=image.convert("RGB"),
                mask_image=Image.fromarray(np.where(mask, 255, 0).astype(np.uint8)),
                width=image.width,
                height=image.height,
                strength=strength,
                guidance_scale=float(params.get("guidance_scale", 7.0)),
                num_inference_steps=actual_steps,
                generator=generator,
                **control_args,
                callback_on_step_end=on_step_end,
                callback_on_step_end_tensor_inputs=["latents"],
            ).images[0]
        self.last_metadata = {
            "pipeline": type(self.pipeline).__name__,
            "controlnet_enabled": self.controlnet_enabled,
            "inpaint_model": self.runtime.settings.inpaint_model_id,
            "inpaint_variant": self.runtime.settings.inpaint_variant or None,
            "controlnet_model": self.runtime.settings.controlnet_model_id,
            "controlnet_variant": self.runtime.settings.controlnet_variant or None,
            "control_adapter": "depth channel repeated RGB; segmentation controls occlusion, lighting controls postprocessing",
            "seed": seed,
            "requested_steps": requested_steps,
            "scheduler_steps": actual_steps,
            "denoising_steps": effective_steps,
            "strength": strength,
            "controlnet_conditioning_scale": control_scale,
            "device": self.runtime.device,
            "dtype": str(self.runtime.dtype),
        }
        return result.convert("RGB")

    def unload(self) -> None:
        self.pipeline = None
        self.controlnet_enabled = False
        self.runtime.clear_memory()
