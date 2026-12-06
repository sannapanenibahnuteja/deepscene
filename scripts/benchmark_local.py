"""Real local-model benchmark. Run in the worker image with --network none."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image
from app.services.pipeline import ScenePipeline

CASES = {
    "lilies": {"prompt": "flower vase with lillies in the vase and the vase should be on the table", "seed": 2665112552,
               "placement": {"x": .1534216335540839, "y": .16942604856512142, "width": .19977924944812364, "height": .24944812362030902}},
    "mug": {"prompt": "A red ceramic coffee mug standing upright on the wooden table, a single mug with one handle, photorealistic", "seed": 42,
            "placement": {"x": .3, "y": .4, "width": .4, "height": .5}},
    "laptop": {"prompt": "An open silver laptop resting flat on the wooden table, black keyboard, screen upright, realistic product photograph", "seed": 43,
               "placement": {"x": .3, "y": .35, "width": .4, "height": .45}},
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quality", choices=["draft", "balanced", "detail"], default="balanced")
    parser.add_argument("--sampler", choices=["checkpoint", "dpmpp_2m"], default="checkpoint")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance-scale", type=float, default=5.0)
    parser.add_argument("--case", choices=["all", *CASES], default="all")
    parser.add_argument("--debug", action="store_true", help="Save raw model outputs for mask diagnostics")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cases = CASES if args.case == "all" else {args.case: CASES[args.case]}
    if any((args.output/f"{name}.png").exists() for name in cases):
        parser.error("Use a new output directory; existing benchmark images are preserved")
    pipeline = ScenePipeline()
    generate = pipeline.generation.generate
    def capture(*positional, **keyword):
        generated = generate(*positional, **keyword)
        if args.debug:
            generated.save(args.output/f"{name}-raw.png")
        return generated
    pipeline.generation.generate = capture
    source = Image.open(args.image).convert("RGB")
    report = []
    for name, case in cases.items():
        params = {**case, "quality": args.quality, "sampler": args.sampler, "steps": args.steps, "strength": 1.0, "guidance_scale": args.guidance_scale}
        try:
            result = pipeline.run(source, params, lambda stage, pct: print(name, stage, pct, flush=True))
            result.image.save(args.output/f"{name}.png")
            receipt = {"case": name, "params": params, "metadata": result.metadata, "visual_quality_verified": False}
            print(name, result.metadata["timings_seconds"], flush=True)
        except Exception as exc:
            receipt = {"case": name, "params": params, "error": str(exc), "visual_quality_verified": False}
            print(name, "FAILED", str(exc), flush=True)
        (args.output/f"{name}.json").write_text(json.dumps(receipt, indent=2))
        report.append(receipt)
    (args.output/"report.json").write_text(json.dumps(report, indent=2))
    if any("error" in item for item in report):
        sys.exit(1)

if __name__ == "__main__":
    main()
