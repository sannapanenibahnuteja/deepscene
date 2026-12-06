# DeepScene user manual

DeepScene can add an object to a photograph, generate a whole scene from a prompt,
or path trace an imported 3D object over a photograph. Output quality and scene
matching vary. For the Windows visual editor, start with
[Gallery Studio](GALLERY_STUDIO.md). The command-line client and API remain available.

For a whole scene without a photo, choose **Create → Full scene** in the app, or
run `python scripts/smoke_api.py --mode full_scene --prompt "A sunlit living room with a cream sofa and oak table, architectural photograph" --output new-living-room.png`.

Complete the [setup guide](SETUP_GUIDE.md) first. Keep Docker Desktop and the
DeepScene services running.

## Generate an image from PowerShell

Open PowerShell in the project folder. On the original development machine:

```powershell
cd C:\Users\banut\deepscene
python scripts\smoke_api.py --image photo.jpg --prompt "A small blue ceramic coffee mug with a handle standing on the table, photorealistic" --output result-mug-02.png
```

Use the folder where you cloned the repository on another computer. Supply your
own photo: JPEG, PNG, and still WebP are supported. Quote paths containing spaces.

Change `--prompt` to describe another object, `--image` to use another scene, and
`--output` to choose a new filename. For example:

```powershell
python scripts\smoke_api.py --image "C:\Pictures\my table.jpg" --prompt "A small green toy robot standing on the table, photorealistic" --output result-robot-01.png
```

The robot command is an example to try, not a guarantee of a particular output.
Describe one object with its color, material, approximate size, and support
surface. Distinct red, orange, yellow, green, blue, purple, violet, or pink objects
currently work better with the foreground extractor than low-contrast objects.

## What happens and what is saved

The client creates a temporary test account, uploads the image, queues inference,
polls its status, and downloads the completed PNG. It prints a job ID and progress
through segmentation, depth, generation, blending, and completion.

- `result-mug-02.png`: the edited image at the normalized source dimensions.
- `result-mug-02.png.json`: job ID, prompt/settings, model metadata, and file hash.

Choose a new output filename each time; the client refuses to overwrite an
existing result. A completed job confirms processing succeeded, not that the
object is visually correct. The receipt's `visual_quality_verified` remains false
because the script does not perform human visual review.

The client uses seed 42, default placement, and default generation settings.
It does not currently expose placement, seed, or generation parameters as CLI
flags. Use the API workflow below for these controls. The default wait timeout is
10,800 seconds; `--timeout 900` changes the client wait to 15 minutes. A client
timeout does not cancel the server job.

For an existing account, the script supports `--email` and `--password`; command
arguments can appear in shell history. The interactive API page is preferable
when you want to enter your credentials without putting them in a command.
Automatically created test-account credentials are not saved by the client.

## Change placement and other settings through the API

1. Open http://localhost:8000/docs.
2. Expand `POST /auth/register`, select **Try it out**, and submit your email and
   a password of 12–128 characters. Skip registration if you already have an account.
3. Select **Authorize**. Use your email as the username and your account password.
   The API uses bearer-token authentication for all image and job operations.
4. Expand `POST /image/upload`, choose your image under `file`, and execute.
   Copy the returned `job_id`.
5. Expand `POST /image/generate` and submit the JSON below, replacing `job_id`
   with the actual uploaded job ID.

```json
{
  "job_id": "00000000-0000-0000-0000-000000000001",
  "prompt": "A small blue ceramic coffee mug with a handle standing on the table, photorealistic",
  "negative_prompt": "floating, distorted, text, watermark",
  "placement": {"x": 0.3, "y": 0.4, "width": 0.4, "height": 0.5},
  "seed": 42,
  "steps": 30,
  "guidance_scale": 7.0,
  "strength": 1.0,
  "controlnet_conditioning_scale": 0.0,
  "shadow_opacity": 0.3,
  "shadow_blur": 12.0,
  "color_method": "none"
}
```

6. Poll `GET /jobs/{job_id}/status` until `completed` or `failed`.
7. When completed, execute `GET /jobs/{job_id}/result` with authorization and use
   the response download link. `GET /jobs/{job_id}` provides settings and metadata.

The placement rectangle uses fractions of image size, measured from the top-left:

| Field | Meaning |
| --- | --- |
| `x`, `y` | Left and top position, from 0 up to but excluding 1. |
| `width`, `height` | Rectangle dimensions, greater than 0 and at most 1. |

For a 1000 × 800 image, the default rectangle starts at (300, 320) and measures
400 × 400 pixels. `x + width` and `y + height` must not exceed 1; the rectangle may
cover at most 85% of the image. It is the area allowed for insertion, not an exact
object outline. Leave room for the complete object and choose a clear surface.

## Settings and job states

| Setting | Default and allowed values |
| --- | --- |
| `steps` | 30; 1–100. More steps increase generation time. |
| `guidance_scale` | 7; 0–20. Adjusts prompt guidance. |
| `seed` | API chooses one when omitted; 0–4294967295 when supplied. |
| `strength` | 1.0; 0.1–1.0. Lower values can preserve the empty region instead of adding the object. |
| `controlnet_conditioning_scale` | 0.0; 0–2. Depth conditioning is disabled by default. |
| `shadow_opacity`, `shadow_blur` | 0.3 and 12; allowed 0–0.8 and 0–50. |
| `color_method` | `none`, `lab`, or `histogram`. Start with `none` to retain requested colors. |

States are `awaiting_input` after upload, `queued`, `running`, `completed`,
`failed`, and `cancelled`. Submit a fresh upload for a new variation of a completed
job. A failed job can be explicitly retried through `/image/generate`.

`DELETE /jobs/{job_id}` cancels/hides the job and removes its stored artifacts.
Running model stages may finish before cancellation is observed. Do not use
deletion merely to stop polling if you want to keep the result.

## Inspect the result

Check the object's shape, edges, openings, scale, contact with the surface, and
shadow. A real GPU run produced a red vase and a blue mug, but remaining edge and
interior artifacts were visible. A prompt for three stacked books did not produce
an accurate stack. Free-form prompt support does not guarantee every object,
object count, material, or placement will render correctly.

If the result is poor, try one simpler object, a distinct color, another seed
through the API, a clearer photo, or a better placement rectangle. Color-free
prompts use a generic extraction fallback and may lose parts of the object.

## Common responses

| Response | Meaning / next step |
| --- | --- |
| 401 | Log in again; bearer token is missing or expired. |
| 409 on result | Generation has not completed yet. Poll status first. |
| 422 | Correct the request fields or placement bounds using `/docs`. |
| 429 | Wait for the rate-limit retry interval. |
| 503 | Check API, database, Redis, and worker logs. |
| Failed job | Read its error and inspect worker logs. A missing isolated object is rejected instead of publishing a broad background patch. |

For service startup, GPU memory errors, rebuilds, and downloads, use the
[setup guide](SETUP_GUIDE.md).
