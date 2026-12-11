"""Dedicated text-to-image generation; never conditions on a blank photo."""
from __future__ import annotations


def scene_parameters(params):
    quality = params.get("quality", "detail")
    # RealVisXL V5 recommends 50+ steps for DPM++ 2M Karras.
    # Preview modes deliberately trade detail for speed; metadata reports this.
    minimum = {"draft": 20, "balanced": 35, "detail": 50}[quality]
    return {
        "steps": max(int(params.get("steps", minimum)), minimum),
        "guidance_scale": float(params.get("guidance_scale", 5.0)),
        "sampler": "dpmpp_2m_karras",
    }


class SceneGenerationService:
    def __init__(self, runtime):
        self.runtime = runtime
        self.pipeline = None
        self.last_metadata = {}

    def load(self):
        if self.pipeline is not None:
            return
        from diffusers import StableDiffusionXLPipeline, DPMSolverMultistepScheduler
        settings = self.runtime.settings
        pipeline = StableDiffusionXLPipeline.from_pretrained(
            self.runtime.model_path(settings.scene_model_id),
            variant=settings.scene_variant or None, torch_dtype=self.runtime.dtype,
            use_safetensors=True, add_watermarker=False,
            **self.runtime.pretrained_options(),
        )
        if pipeline.unet.config.in_channels != 4:
            raise ValueError("SCENE_MODEL_ID must be a four-channel SDXL text-to-image model")
        pipeline.scheduler = DPMSolverMultistepScheduler.from_config(
            pipeline.scheduler.config, algorithm_type="dpmsolver++", solver_order=2,
            use_karras_sigmas=True,
        )
        pipeline.enable_vae_slicing()
        pipeline.enable_vae_tiling()
        pipeline.set_progress_bar_config(disable=True)
        if self.runtime.device == "cuda" and settings.enable_cpu_offload:
            pipeline.enable_model_cpu_offload()
        else:
            pipeline.to(self.runtime.device)
        self.pipeline = pipeline

    def generate(self, size, params, progress):
        import torch
        self.load()
        options = scene_parameters(params)
        prompt = str(params["prompt"]).strip()
        positive = prompt + ", photograph, natural material textures, coherent perspective, realistic proportions, balanced exposure"
        from app.services.spatial import constraints
        layout = constraints(prompt)
        if layout:
            positive += ". Composition from the viewer's viewpoint: " + "; ".join(
                f"the {item['subject']} occupies the {item['side']} side of the image" for item in layout)
        negative = ", ".join(filter(None, [str(params.get("negative_prompt", "")).strip(),
            "illustration, cartoon, CGI, plastic textures, oversaturated, oversharpened, distorted geometry, duplicate objects, watermark, text"]))

        def step_end(_pipeline, step, _timestep, values):
            progress("generation", min(80, 40 + int(40*(step+1)/options["steps"])))
            return values

        with torch.inference_mode():
            output = self.pipeline(
                prompt=positive, negative_prompt=negative, width=size[0], height=size[1],
                original_size=(size[1], size[0]), target_size=(size[1], size[0]),
                guidance_scale=options["guidance_scale"], num_inference_steps=options["steps"],
                generator=torch.Generator(device="cpu").manual_seed(int(params["seed"])),
                callback_on_step_end=step_end, callback_on_step_end_tensor_inputs=["latents"],
            ).images[0]
        self.last_metadata = {
            "mode": "full_scene", "pipeline": type(self.pipeline).__name__,
            "scene_model": self.runtime.settings.scene_model_id,
            "scene_variant": self.runtime.settings.scene_variant,
            "seed": int(params["seed"]), "requested_steps": params.get("steps"),
            "denoising_steps": options["steps"], "sampler": options["sampler"],
            "guidance_scale": options["guidance_scale"], "inference_size": list(size),
            "positive_prompt": positive, "negative_prompt": negative,
            "device": self.runtime.device, "dtype": str(self.runtime.dtype),
            "source_pixels_used": False, "controlnet_enabled": False,
        }
        return output.convert("RGB")

    def unload(self):
        self.pipeline = None
        self.runtime.clear_memory()
