# Models, inference contracts, and quality boundaries

DeepScene loads actual model weights lazily in the worker. The API server, health
endpoint, migrations, and default tests do not download weights. The first real
job requires access to the Hugging Face repositories and adequate model-cache
disk space. `MODEL_LOCAL_FILES_ONLY=true` uses an already populated cache.

## Verified upstream interfaces

The implementation targets PyTorch 2.8.0, torchvision 0.23.0, Transformers 4.57.1,
Diffusers 0.35.1, and Accelerate 1.10.1. Model IDs are environment-configurable;
substitutions must preserve the documented input contracts.

The default RealVisXL repository stores its weights with the `fp16` filename variant.
The loader explicitly selects `INPAINT_VARIANT=fp16`; omitting it would request a
nonexistent unqualified U-Net filename. ControlNet also selects its available `fp16`
variant. CPU compute remains float32 after loading. Both variant settings can be
changed or cleared for replacement checkpoints.

- [RealVisXL U-Net weight filenames](https://huggingface.co/OzzyGT/RealVisXL_V4.0_inpainting/tree/main/unet)
- [Depth ControlNet weight filenames](https://huggingface.co/diffusers/controlnet-depth-sdxl-1.0/tree/main)

| Component | Checkpoint and interface |
| --- | --- |
| Segmentation | `facebook/sam2.1-hiera-small`, `Sam2Processor` and `Sam2Model`; `facebook/sam2.1-hiera-tiny` is a lighter compatible choice. A 6 by 6 grid prompts scene masks, decoded in batches of six while reusing image embeddings. A second box prompt extracts the inserted object's silhouette. |
| Depth | `depth-anything/Depth-Anything-V2-Small-hf`, `AutoImageProcessor` and `AutoModelForDepthEstimation`; relative inverse depth is resized, clipped at the 1st/99th percentiles, and exported as a 16-bit PNG. Larger values indicate nearer appearance, not physical meters. |
| Inpainting | `OzzyGT/RealVisXL_V4.0_inpainting`, loaded through `StableDiffusionXLControlNetInpaintPipeline`; its U-Net has nine input channels for image latents, masked-image latents, and mask. This is the actual inpainting conversion referenced in Hugging Face's own guide. |
| ControlNet | `diffusers/controlnet-depth-sdxl-1.0`, `ControlNetModel`; its configuration specifies three conditioning channels and four noisy-latent channels. The pipeline supplies RGB depth, a separate edit mask, and the source image. |

Primary sources checked when implementing these interfaces:

- [Transformers 4.57.1 SAM2 API](https://huggingface.co/docs/transformers/v4.57.1/model_doc/sam2)
- [Official Meta SAM2.1 checkpoint and usage](https://huggingface.co/facebook/sam2.1-hiera-tiny)
- [Depth Anything V2 Small model card](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf)
- [Diffusers 0.35.1 SDXL ControlNet inpainting API](https://huggingface.co/docs/diffusers/v0.35.1/api/pipelines/controlnet_sdxl)
- [RealVisXL inpainting U-Net configuration](https://huggingface.co/OzzyGT/RealVisXL_V4.0_inpainting/blob/main/unet/config.json)
- [Official Diffusers guide using RealVisXL inpainting](https://huggingface.co/docs/diffusers/advanced_inference/outpaint)
- [Depth ControlNet conditioning-channel configuration](https://huggingface.co/diffusers/controlnet-depth-sdxl-1.0/blob/main/config.json)

## Five-channel fusion and pretrained compatibility

`fuse_cues` produces float32 `[1, 5, H, W]`, ordered as segmentation confidence,
normalized inverse depth, and three RGB illumination channels. This is an
intermediate scene representation. Standard pretrained depth ControlNet does
**not** accept five conditioning channels. `depth_control_image` explicitly
selects the depth channel and repeats it into RGB, preserving the checkpoint's
training convention. No untrained convolution or silently incompatible
five-channel input is used.

Segmentation and depth jointly protect foreground crossing the requested
placement. Lighting affects contact/directional shadows, and local LAB or
histogram adaptation operates inside the edited region. An end-to-end learned
five-channel ControlNet would require a separately trained checkpoint; this
repository does not claim to contain one.

## Memory, cancellation, and reproducibility

CUDA is selected when available unless CPU is requested. An unavailable CUDA
device falls back to CPU float32. CUDA uses float16 and optionally Accelerate
model CPU offload. VAE tiling and slicing reduce peak decode memory. SAM2 and
depth are unloaded before diffusion; diffusion is unloaded before the final
SAM2 silhouette pass. Model disk caches persist, model RAM does not persist
between stages. Every stage releases resources on errors or cancellation.

The placement and all maps share a working resolution bounded by
`GENERATION_MAX_SIDE`, with dimensions divisible by eight. Final outputs restore
the source size and copy the original pixels outside the edit and finite shadow
support. A seed is stored with each output. Matching seeds do not guarantee
bit-identical results across GPU architectures, library versions, or mutable
Hub model revisions. For a reproducible deployment, snapshot the selected Hub
revisions into local model directories and configure those paths.

Diffusers floors `steps * strength`. To support every accepted combination while
avoiding a zero-timestep crash, scheduler steps are increased to at least
`ceil(1 / strength)`. Metadata records requested, scheduled, and effective steps.
The progress callback runs between SAM2 prompt batches and diffusion steps;
individual kernels and initial model loading are not cooperatively interruptible.

## What the geometry and lighting mean

This system performs real learned segmentation, learned monocular depth, and
diffusion inpainting. Lighting direction comes from low-frequency LAB luminance
gradients, ambient intensity from luminance statistics, and the illumination
field from blurred RGB. These are appearance estimates: reflectance, local
materials, windows, and existing shadows can confound them. Uniform illumination
has zero direction confidence and produces only contact shadowing.

Foreground occlusion compares relative depth against the placement's lower
support strip. Contact shadows follow the generated silhouette's footprint;
directional shadows approximate a planar projection. If the box-prompted SAM2
mask is unreliable, the observed image difference supplies a silhouette and
this choice is recorded in metadata. This does not reconstruct calibrated 3D
geometry or guarantee physical object scale, object identity, or photorealism.
Review real generations on the intended image domain before deployment.

LAB transfer, optional histogram matching, the Poisson solver, and edge
feathering are restricted to the edit region. Histogram matching never changes
the full frame. The original image is restored explicitly outside the edit and
shadow footprint, including when the image was downscaled for inference.

## Verification scope

The default test suite uses actual NumPy, OpenCV, Pillow, scikit-image, and
PyTorch operations for map bounds, depth normalization, fusion, occlusion,
shadow limits, pixel preservation, and memory cleanup. Test-only model doubles
exercise orchestration and inference arguments without Hub downloads. Real
model weights are not bundled; a complete real generation is a separate
deployment smoke test and requires downloading the checkpoints. CPU inference
is supported but can be substantially slower than GPU inference.

SAM2 and Depth Anything V2 Small model cards identify Apache-2.0 licensing.
The selected diffusion checkpoints have their own OpenRAIL-family terms.
Consult the linked model cards for the terms that apply to your deployment.
