# Apple rendering correction — 24 November 2026

The kitchen apple report exposed a mask-ranking defect. RealVisXL generated an
intact stem, but SAM2 proposed both an intact object and an object-plus-shadow
mask with a slit where the stem belonged. The larger proposal won because of its
confidence and area. Copying its pixels also copied generated countertop texture
inside the shadow, making the result look pasted.

Version 9 compares nested foreground proposals. A larger mask is penalized when
most of its extension below the smaller object's base is consistent with a darkened
version of the existing surface. This selects the intact apple, including the stem,
without treating a larger laptop screen or mug handle as a shadow. Background,
containment and connected-component checks still apply.

Compositing now adds a narrow contact-occlusion term at the object's base, while
cast-shadow shading remains bounded by scene depth and the selected rectangle.
The shadow darkens original surface pixels instead of copying generated material.
This is an image-space heuristic, not calibrated physical rendering.

The API's default guidance has changed from 7 to 5 after visual comparison on
the apple and red mug. On these examples it reduced the harsh, glossy appearance.
Explicit API guidance values are still respected. The current Studio 2 EXE omits
this optional parameter, so new requests automatically use the updated API default.
The generator receipt now includes guidance scale; mask selection version is 9.

## Use the fix

The installed backend has been updated. Use the existing
`dist/DeepScene-Studio-2.exe`; no replacement frontend is required.
Old completed images do not change automatically. Generate a new image.

For the checked apple:

1. Open `scenes/kitchen-island-20261124.png`.
2. Click **Reset placement** and select **Fine detail**.
3. Set seed to **2233340561**.
4. Use the prompt: `A single ripe red apple resting on the gray stone kitchen island, realistic skin texture, photorealistic`.
5. Generate, inspect, and save under a new filename.

PowerShell equivalent:

```powershell
python scripts\smoke_api.py --image scenes/kitchen-island-20261124.png --prompt "A single ripe red apple resting on the gray stone kitchen island, realistic skin texture, photorealistic" --quality detail --sampler dpmpp_2m --steps 28 --guidance-scale 5 --seed 2233340561 --output apple-new-test.png
```

## Verification

- Reproduced the exact faulty seed 2233340561, prompt and placement, saving raw
  generation and both SAM proposal sets for diagnosis.
- Reprocessed that same raw image to isolate and inspect the mask-selection fix.
- Ran real offline inference at guidance 5 on the kitchen apple and the existing
  red-mug scene; both outputs were visually inspected. The apple's stem survived,
  and the harsh pasted shadow was removed. The mug retained its rim and handle.
- 42 numerical/model-adapter/compositing tests passed in the Linux AI runtime.
- 41 API/core validation tests passed on Windows.
- New regression cases cover shadow-versus-object ranking, stem retention,
  surface-color preservation under shadows and disabling shadow opacity.

These checks do not certify every future prompt as photorealistic. Mask proposals,
lighting, exact geometry and object identity remain imperfect. The lower guidance
changes outputs even for previously used seeds. Pass `--guidance-scale 7` when
comparing with historical Studio 2 model outputs (compositing is now version 9).
Benchmarks during this session were slower than the earlier Studio 2 measurements;
no speed improvement is claimed for this correction.

Final installed-backend verification:
- Job ae265b9e-63a6-4b9a-87a0-5d9d73ed67b2 completed through API, queue, GPU worker and PNG download.
- Saved result: C:\Users\banut\deepscene\result-apple-fixed-v9.png
- Confirmed mask selection version 9 and guidance 5 in the returned metadata.
- Numerically verified exact preservation outside the placement rectangle.
- Visually inspected the downloaded PNG: intact stem, softer highlights and a grounded shadow without the old pasted surface patch.
- Pipeline time in this run: 110.110 seconds. This is not a performance guarantee.
