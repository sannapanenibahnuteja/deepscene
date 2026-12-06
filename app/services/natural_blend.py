"""Material-preserving compositing with local generated shadow transfer."""
import cv2
import numpy as np
from PIL import Image
from app.services.blending import inward_feather


def composite_object(original, working, generated, mask, region, protected, depth, opacity=.3):
    source = np.asarray(generated.convert("RGB"), dtype=np.float32)
    reference = np.asarray(working.convert("RGB"), dtype=np.float32)
    ys, xs = np.where(mask)
    ring = cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool) & ~mask & region
    weights = np.array([.2126, .7152, .0722], dtype=np.float32)
    src_l, ref_l = source @ weights, reference @ weights
    ratios = ref_l / np.maximum(src_l, 8)
    upper = ring & (np.arange(mask.shape[0])[:, None] < np.percentile(ys, 65))
    gain = float(np.clip(np.median(ratios[upper]), .85, 1.15)) if upper.sum() > 16 else 1.0
    source = np.clip(source * gain, 0, 255)
    darkness = np.clip(1 - src_l * gain / np.maximum(ref_l, 8), 0, .65)
    base = int(np.percentile(ys, 98))
    width = max(8, int(xs.max() - xs.min()))
    yy, xx = np.indices(mask.shape)
    footprint = np.exp(-((xx - np.median(xs[ys >= np.percentile(ys, 90)])) / (width * .65)) ** 2 - ((yy - base) / max(4, width * .23)) ** 2)
    support_depth = float(np.median(depth[max(0, base - 2):min(mask.shape[0], base + 3), xs.min():xs.max() + 1]))
    plane = np.exp(-np.abs(depth - support_depth) * 8)
    shadow = cv2.GaussianBlur(darkness * footprint * plane, (0, 0), 1.5)
    shadow = np.clip(shadow * (opacity / .3), 0, min(.65, opacity * 1.5))
    # The broad cast shadow alone can leave a pale gap under the object.
    # Add a narrow contact term at the lowest part of the detected silhouette,
    # independently of the uncertain monocular surface-depth estimate.
    foot_row = float(np.percentile(ys, 99.7))
    foot_x = float(np.median(xs[ys >= np.percentile(ys, 97)]))
    height = max(8, int(ys.max() - ys.min()))
    contact = np.exp(-((xx - foot_x) / max(3, width * .24)) ** 2
                     - ((yy - foot_row) / max(1.5, height * .018)) ** 2)
    shadow = np.maximum(shadow, contact * min(.65, opacity * 1.8))
    # Truncating a learned shadow at the edit box creates a visible rectangle.
    # Taper to zero before the boundary while keeping original pixels outside.
    shadow *= inward_feather(region, max(6.0, width * .18))
    shadow[mask | protected | ~region] = 0
    shadow[shadow < 1 / 255] = 0
    alpha = inward_feather(mask, 1.2)
    alpha[protected] = 0
    size = original.size
    src = np.asarray(Image.fromarray(np.round(source).astype(np.uint8)).resize(size, Image.Resampling.LANCZOS), dtype=np.float32)
    a = cv2.resize(alpha, size, interpolation=cv2.INTER_LINEAR)
    s = cv2.resize(shadow, size, interpolation=cv2.INTER_LINEAR)
    keep = cv2.resize(region.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
    foreground = cv2.resize(protected.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
    a[~keep | foreground] = 0
    s[~keep | foreground] = 0
    target = np.asarray(original.convert("RGB"), dtype=np.float32)
    output = np.round(src * a[..., None] + target * (1 - s[..., None]) * (1 - a[..., None])).astype(np.uint8)
    output[(a == 0) & (s == 0)] = target[(a == 0) & (s == 0)].astype(np.uint8)
    return Image.fromarray(output), {"method": "foreground alpha with depth-bounded cast shadow and local contact occlusion", "exposure_gain": gain, "support_inverse_depth": support_depth, "shadow_pixels": int((shadow > 0).sum())}
