"""
Generate a small SYNTHETIC traffic-sign dataset for smoke-testing the pipeline.

This is NOT the DataMites dataset - it only lets you check that every script
and the notebook run end-to-end before the real data is in place.

    python tools/make_demo_dataset.py --out data/demo --per-class 80
    python -m src.train --data data/demo
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

RED, WHITE, BLUE, BLACK, YELLOW = (0, 0, 220), (255, 255, 255), (200, 80, 0), (20, 20, 20), (0, 210, 255)


def _octagon(c, r):
    return np.array([[c[0] + r * np.cos(np.pi / 8 + k * np.pi / 4), c[1] + r * np.sin(np.pi / 8 + k * np.pi / 4)]
                     for k in range(8)], np.int32)


def _tri(c, r, up=True):
    s = -1 if up else 1
    return np.array([[c[0], c[1] + s * r], [c[0] - r * 0.95, c[1] - s * r * 0.6],
                     [c[0] + r * 0.95, c[1] - s * r * 0.6]], np.int32)


def _arrow(img, c, direction):
    d = -1 if direction == "left" else 1
    cv2.arrowedLine(img, (c[0] - d * 14, c[1]), (c[0] + d * 14, c[1]), WHITE, 5, tipLength=0.5)


def draw(cls, size=64):
    c, r = (size // 2, size // 2), size // 2 - 6
    img = np.zeros((size, size, 3), np.uint8)
    if cls == "stop":
        cv2.fillPoly(img, [_octagon(c, r)], RED)
        cv2.putText(img, "STOP", (c[0] - 19, c[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 2)
    elif cls == "yield":
        cv2.fillPoly(img, [_tri(c, r, up=False)], RED)
        cv2.fillPoly(img, [_tri(c, r - 9, up=False)], WHITE)
    elif cls.startswith("speed_limit"):
        cv2.circle(img, c, r, RED, -1)
        cv2.circle(img, c, r - 6, WHITE, -1)
        cv2.putText(img, cls.split("_")[-1], (c[0] - 14, c[1] + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, BLACK, 2)
    elif cls == "no_entry":
        cv2.circle(img, c, r, RED, -1)
        cv2.rectangle(img, (c[0] - r + 6, c[1] - 4), (c[0] + r - 6, c[1] + 4), WHITE, -1)
    elif cls in ("turn_left", "turn_right"):
        cv2.circle(img, c, r, BLUE, -1)
        _arrow(img, c, cls.split("_")[1])
    elif cls == "pedestrian_crossing":
        cv2.fillPoly(img, [_tri(c, r)], RED)
        cv2.fillPoly(img, [_tri(c, r - 8)], WHITE)
        cv2.circle(img, (c[0], c[1] - 8), 3, BLACK, -1)
        cv2.line(img, (c[0], c[1] - 4), (c[0], c[1] + 8), BLACK, 2)
    elif cls == "priority_road":
        pts = np.array([[c[0], c[1] - r], [c[0] + r, c[1]], [c[0], c[1] + r], [c[0] - r, c[1]]], np.int32)
        cv2.fillPoly(img, [pts], WHITE)
        cv2.fillPoly(img, [((pts - c) * 0.7 + c).astype(np.int32)], YELLOW)
    return img


def render(cls, rng, size=64):
    sign = draw(cls, size)
    mask = (sign.sum(2) > 0).astype(np.uint8)
    bg = rng.integers(40, 200, 3)
    img = np.full((size, size, 3), bg, np.uint8)
    img = np.clip(img + rng.normal(0, 18, img.shape), 0, 255).astype(np.uint8)
    img[mask == 1] = sign[mask == 1]
    M = cv2.getRotationMatrix2D((size / 2, size / 2), rng.uniform(-15, 15), rng.uniform(0.75, 1.05))
    M[:, 2] += rng.uniform(-5, 5, 2)
    img = cv2.warpAffine(img, M, (size, size), borderMode=cv2.BORDER_REFLECT)
    img = np.clip(img.astype(float) * rng.uniform(0.4, 1.4), 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    out = int(rng.integers(28, 90))
    return cv2.resize(img, (out, out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/demo")
    ap.add_argument("--per-class", type=int, default=80)
    args = ap.parse_args()
    classes = ["stop", "yield", "speed_limit_30", "speed_limit_50", "no_entry",
               "turn_left", "turn_right", "pedestrian_crossing", "priority_road"]
    rng = np.random.default_rng(0)
    for i, cls in enumerate(classes):
        d = Path(args.out) / cls
        d.mkdir(parents=True, exist_ok=True)
        n = max(20, int(args.per_class * (1 - 0.08 * i)))   # deliberate imbalance
        for k in range(n):
            cv2.imwrite(str(d / f"{cls}_{k:04d}.png"), render(cls, rng))
    print(f"Demo dataset written to {args.out}")


if __name__ == "__main__":
    main()
