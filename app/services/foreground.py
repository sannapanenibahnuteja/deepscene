"""Prompt evidence guides SAM; color is a seed, never the final silhouette."""
import re
import cv2
import numpy as np


def foreground_seed(original, generated, region, prompt):
    a = np.asarray(original.convert("RGB"), dtype=np.float32)
    b = np.asarray(generated.convert("RGB"), dtype=np.float32)
    delta = np.linalg.norm(b - a, axis=2)
    hsv = cv2.cvtColor(b.astype(np.uint8), cv2.COLOR_RGB2HSV)
    ranges = {"red": [(0, 12), (168, 179)], "blue": [(88, 132)], "green": [(36, 87)], "yellow": [(20, 38)], "orange": [(7, 22)], "purple": [(125, 165)], "pink": [(155, 179)]}
    color = next((word for word in re.findall(r"[a-z]+", prompt.lower()) if word in ranges), None)
    chroma = np.linalg.norm(b / np.maximum(b.sum(2, keepdims=True), 1) - a / np.maximum(a.sum(2, keepdims=True), 1), axis=2)
    evidence = region & (delta > 40) & (chroma > .12)
    if color:
        hue = np.zeros(region.shape, bool)
        for lo, hi in ranges[color]:
            hue |= (hsv[..., 0] >= lo) & (hsv[..., 0] <= hi)
        colored = region & hue & (hsv[..., 1] > 90) & (delta > 40)
        if colored.sum() >= 24:
            evidence = colored
    if evidence.sum() < 24:
        evidence = region & (delta > max(45, float(np.percentile(delta[region], 75))))
    evidence = cv2.morphologyEx(evidence.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(evidence, 8)
    if n < 2:
        return np.zeros_like(region), [], []
    seed = labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    distance = cv2.distanceTransform(seed.astype(np.uint8), cv2.DIST_L2, 5)
    points = []
    for _ in range(3):
        y, x = np.unravel_index(distance.argmax(), distance.shape)
        if distance[y, x] < 2:
            break
        points.append([float(x), float(y)])
        cv2.circle(distance, (int(x), int(y)), max(8, int(min(region.shape) * .06)), 0, -1)
    return seed, points, [1] * len(points)


def select_foreground(original, generated, region, segmentation, seed):
    boundary = region & ~cv2.erode(region.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    delta = np.linalg.norm(np.asarray(generated.convert("RGB"), dtype=np.float32) - np.asarray(original.convert("RGB"), dtype=np.float32), axis=2)
    candidates = []
    for segment in segmentation.segments:
        mask = segment.mask & region
        # Clipping a large table/background segment does not turn it into an object.
        if mask.sum() < .9 * max(1, segment.mask.sum()):
            continue
        area = int(mask.sum())
        if area < max(24, region.sum() * .015) or area > region.sum() * .88:
            continue
        if (mask & boundary).sum() > max(8, boundary.sum() * .15):
            continue
        # A white bouquet or transparent vase may share almost no colored seed.
        # Seed overlap must not veto a complete object in favor of reflections.
        _, components, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        connected_fraction = float(stats[1:, cv2.CC_STAT_AREA].max()) / area
        if connected_fraction < .75:
            continue
        significant = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= max(4, area * .003))
        mask = np.isin(components, significant[significant != 0])
        changed_fraction = float((delta[mask] > 30).mean())
        if changed_fraction < .2:
            continue
        recall = (mask & seed).sum() / max(1, seed.sum())
        score = float(segment.score) + .2 * recall + .3 * connected_fraction + .2 * changed_fraction
        # Prefer a complete contained object over a high-confidence subpart,
        # e.g. a keyboard alone when another candidate includes its screen.
        score += .25 * np.sqrt(area / max(1, region.sum()))
        candidates.append((score, mask))
    if candidates:
        reference = np.asarray(original.convert("RGB"), dtype=np.float32)
        rendered = np.asarray(generated.convert("RGB"), dtype=np.float32)
        chroma = np.linalg.norm(rendered / np.maximum(rendered.sum(2, keepdims=True), 1)
                                - reference / np.maximum(reference.sum(2, keepdims=True), 1), axis=2)
        # A cast shadow darkens the existing material without replacing it.
        # Penalize a larger proposal only when its extension around a contained
        # smaller object is predominantly that same darkened support surface.
        # This retains stems/handles and does not prefer a keyboard over a screen.
        dark_surface = (chroma < .065) & (rendered.mean(2) < reference.mean(2) * .88)
        rows = np.arange(region.shape[0])[:, None]
        ranked = []
        for score, mask in candidates:
            penalty = 0.0
            for _, core in candidates:
                if core.sum() >= mask.sum() * .85 or (core & mask).sum() < core.sum() * .9:
                    continue
                extra = mask & ~core
                core_rows = np.where(core)[0]
                ground_extension = extra & dark_surface & (rows >= np.percentile(core_rows, 85))
                fraction = ground_extension.sum() / max(1, extra.sum())
                if fraction > .6:
                    penalty = max(penalty, .65 * fraction)
            ranked.append((score - penalty, mask))
        return max(ranked, key=lambda pair: pair[0])[1], "SAM2 coherent foreground; support-shadow extension rejected"
    # Changed wood/lighting is not evidence of a new object. The old GrabCut
    # fallback could publish exactly that as a pasted rectangular patch.
    return np.zeros_like(region), "no contained SAM2 foreground; refusing background repaint"
