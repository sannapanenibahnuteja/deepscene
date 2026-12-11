# DeepScene: scene generation and compatibility

Use `dist/DeepScene-Gallery-3.2.1.exe` after starting Docker Desktop. Keep the project folder in place: the executable is the interface, while Docker runs the cached AI models.

## Generate a complete scene
1. Click **Start backend** and sign in to your local account.
2. Select **Full scene**. No uploaded photo is used in this mode.
3. Choose **Fine detail - 1024 px** for the best available quality. It uses a dedicated RealVisXL V5 text-to-image checkpoint and at least 50 DPM++ 2M Karras steps. Draft and Balanced deliberately trade quality for speed.
4. Enter a clear scene prompt. Leave Seed blank for variation, or enter a whole number to repeat a run.
5. Review the compatibility explanation and choose **Continue with my scene**.
6. Inspect the result, including the context panel, before saving.

Example: `An architectural photograph of a quiet living room, a large window on the left, a cream sofa on the right, oak floor, soft daylight, no people.`

Left and right refer to the VIEWER. For supported explicit phrases such as `a window on the left`, a local OWL-ViT detector checks object position after generation. A clear mismatch triggers at most one new candidate with seed + 1. The candidate satisfying more checks is retained. The actual seed and both attempts are recorded. Uncertain, unavailable or still-wrong directions are displayed as warnings, never certified as correct. This does not support arbitrary spatial reasoning, anatomical directions or `left of another object`. Images are never silently flipped.

## Add an object to a photo
1. Select **Add object**, then **Open scene**.
2. Draw the placement box on the original image. Its position is the reliable control for placement: drag it to the left or right yourself. Text directions do not override your box.
3. Enter the object prompt and click **Generate scene**.
4. The local BLIP captioner describes the photograph before any generation job is queued. Confirm or correct the description.
5. If the requested subject conflicts with the setting, read the reason. Choose a suggested background, continue intentionally, or cancel.

Choosing a suggested background switches to **Full scene** and replaces the environment. The suggested prompt is editable and may omit details from your original request. Review it before generating. The original photo is not used in full-scene mode.

Examples to test:
- `Add an elephant` + a classroom / furnished room: caution about habitat, scale and clearance; savanna and forest alternatives.
- `Add a toy elephant` + classroom: representation exception; still inspect size and support.
- `Add a bus` + furnished classroom: caution about scale, floor support and access.
- `Add a fish` + dry floor: aquatic-environment caution. Fish in an aquarium is allowed by the rules.
- `Add a boat` + highway: warning about missing water or a trailer/support.
- `Add a laptop` + underwater scene: warning about water and material suitability.

## One-time setup on another installation
Run PowerShell in the project directory:

```powershell
.\scripts\setup_context_studio.ps1
```

The script builds the GPU worker, downloads the scene, caption and direction models, then starts the backend on the internal offline Docker network. Models need several GB of disk space and internet during setup. Subsequent generation and captioning use local files. For a CPU-only machine use `-Cpu`; full-scene generation will be much slower.

## What is verified and what is estimated
Captioning and compatibility are advisory. Captions may miss or misidentify objects. Rules cover common wildlife, livestock, vehicles, aquatic settings and several household objects; unknown objects remain unverified. A caption is not a complete object inventory, scale measurement, physics simulation or general reasoning system.

The full-scene checkpoint is different from the insertion checkpoint. Higher quality settings help detail; they do not guarantee geometry, anatomy, exact counts, text or perfect photorealism. Direction detection is also approximate. Inspect every saved image.

Model sources:
- https://huggingface.co/SG161222/RealVisXL_V5.0
- https://huggingface.co/Salesforce/blip-image-captioning-base
- https://huggingface.co/google/owlvit-base-patch32
