"""Verify explicit screen-space directions with a local object detector.

Left/right mean the viewer's sides, not the subject's anatomical left/right.
Uncertain detections never count as verification. No image is silently mirrored.
"""
import re

SUBJECTS = ("window", "door", "sofa", "couch", "chair", "table", "bed", "lamp", "tree", "plant", "mug", "cup", "vase", "apple", "laptop", "car", "bicycle", "elephant", "lion", "dog", "cat", "person", "bench", "cabinet", "bookshelf")


def constraints(prompt):
    text = prompt.lower()
    result = []
    for subject in SUBJECTS:
        pattern = rf"\b{subject}s?\s+(?:(?:is|stands|sits|placed|standing|sitting|located)\s+){{0,2}}(?:on|at|to)\s+(?:the\s+)?(left|right)(?!\w|\s+of\b)"
        for match in re.finditer(pattern, text):
            before = text[max(0,match.start()-12):match.start()]
            if not re.search(r"\b(no|without)\s+(?:a\s+)?$", before):
                result.append({"subject": subject, "side": match.group(1)})
        for match in re.finditer(rf"\b(left|right)[ -]hand\s+{subject}s?\b|\b(left|right)\s+{subject}s?\b", text):
            result.append({"subject": subject, "side": match.group(1) or match.group(2)})
    return [dict(subject=s, side=d) for s,d in dict.fromkeys((r['subject'],r['side']) for r in result)]


def evaluate(requirements, detections):
    checks = []
    for req in requirements:
        candidates = [d for d in detections if d["subject"] == req["subject"] and d["score"] >= .12]
        if not candidates:
            checks.append({**req, "status": "uncertain", "reason": "Object was not detected confidently."})
            continue
        # Use strongest detection, never cherry-pick a weak box on the desired side.
        found = max(candidates, key=lambda d: d["score"])
        center = (found["box"][0] + found["box"][2]) / 2
        actual = "left" if center < .45 else "right" if center > .55 else "center"
        status = "passed" if actual == req["side"] else "mismatch" if actual != "center" else "uncertain"
        checks.append({**req, "status": status, "detected_side": actual, "confidence": found["score"], "box": found["box"],
            "reason": f"Requested viewer's {req['side']}; strongest detection is at the {actual}."})
    status = "passed" if checks and all(c["status"] == "passed" for c in checks) else "mismatch" if any(c["status"] == "mismatch" for c in checks) else "uncertain"
    return {"status": status, "checks": checks, "coordinate_system": "viewer_left_right"}


def verify(image, prompt, cache_dir):
    required = constraints(prompt)
    if not required:
        return {"status": "not_checked", "checks": [], "reason": "No supported explicit object-on-left/right phrase found. Relative and anatomical directions need manual review."}
    try:
        import torch
        from transformers import OwlViTProcessor, OwlViTForObjectDetection
        from huggingface_hub import snapshot_download
        path = snapshot_download("google/owlvit-base-patch32", cache_dir=str(cache_dir), local_files_only=True)
        torch.set_num_threads(4)
        processor = OwlViTProcessor.from_pretrained(path, local_files_only=True)
        model = OwlViTForObjectDetection.from_pretrained(path, local_files_only=True, use_safetensors=False).eval()
        subjects = list(dict.fromkeys(r["subject"] for r in required))
        labels = [[f"a photo of a {s}" for s in subjects]]
        inputs = processor(text=labels, images=image.convert("RGB"), return_tensors="pt")
        with torch.inference_mode():
            output = model(**inputs)
        found = processor.post_process_grounded_object_detection(output, threshold=.12,
            target_sizes=torch.tensor([[image.height, image.width]]), text_labels=labels)[0]
        detections = []
        for box, score, label in zip(found["boxes"], found["scores"], found["text_labels"]):
            coords = box.tolist()
            detections.append({"subject": subjects[labels[0].index(label)], "score": float(score),
                "box": [coords[0]/image.width, coords[1]/image.height, coords[2]/image.width, coords[3]/image.height]})
        return evaluate(required, detections)
    except (OSError, ValueError, RuntimeError) as exc:
        return {"status": "unavailable", "checks": [], "reason": "Local direction checking is unavailable; run model setup. Inspect placement yourself.", "error_type": type(exc).__name__}
