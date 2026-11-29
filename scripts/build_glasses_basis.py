"""Build the ArcFace "glasses" basis used by ``quality.glasses_correction``.

InSwapper only sees the source's ArcFace embedding, so a source wearing glasses yields
faint "ghost" frames on the result. This script estimates, per glasses type, the mean
shift of the ArcFace embedding when synthetic glasses are drawn on clean faces:

    thick dark rims, thin metal rims, half-rim, light/coloured rims (+ random lens glare)

The four mean shifts are orthonormalised into a basis B (4 x 512); ``mu`` is the mean
projection of the clean faces. At swap time only the excess ``max(B e - mu, 0)`` of a
source detected with glasses is removed (see analysis/glasses_identity.py).

Data: clean faces (no glasses found by the face parser) of the FFHQ smoke + development
splits only; the final split is never used. Output (derived from ArcFace w600k_r50 and
FFHQ, both non-commercial research only):

    .cache/models/derived/glasses_basis_w600k_r50.npz   (float32 basis [4,512], mu [4])

The SHA-256 printed at the end must match ``models/manifest.yaml`` (update the manifest
if you rebuild with different data or versions).

Usage (repo root, models installed, FFHQ splits built):
    python scripts/build_glasses_basis.py [--variants 3]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import sys
from pathlib import Path

import cv2
import numpy as np

from localfaceswap.analysis.source_prep import clean_source
from localfaceswap.api import FaceSwapper
from localfaceswap.config import load_config
from localfaceswap.io.images import load_image

DATASETS = Path("benchmarks/datasets")
SPLITS = ("smoke", "development")  # never "final"
TYPES = ("thick_dark", "thin_metal", "half_rim", "light_colour")
SEED = 13
DEFAULT_OUT = Path(".cache/models/derived/glasses_basis_w600k_r50.npz")


def draw_glasses(img: np.ndarray, five: np.ndarray, kind: str, rng: np.random.Generator) -> None:
    """Draw synthetic glasses of ``kind`` in place, aligned to the eye landmarks."""
    le, re = five[0].astype(np.float64), five[1].astype(np.float64)
    v = re - le
    iod = float(np.linalg.norm(v))
    u = v / iod
    n = np.array([-u[1], u[0]])
    ang = float(np.degrees(np.arctan2(v[1], v[0])))
    hw, hh = rng.uniform(0.36, 0.5) * iod, rng.uniform(0.22, 0.34) * iod
    dy = rng.uniform(0.0, 0.1) * iod
    palettes = {
        "thick_dark": ((0.035, 0.07), [(15, 15, 15), (40, 25, 15), (60, 15, 15)]),
        "thin_metal": (
            (0.008, 0.02),
            [(170, 170, 175), (190, 160, 90), (90, 90, 95), (30, 30, 30)],
        ),
        "half_rim": ((0.01, 0.03), [(30, 30, 30), (120, 100, 70), (160, 160, 165)]),
        "light_colour": (
            (0.025, 0.05),
            [(150, 90, 50), (190, 170, 150), (120, 60, 90), (90, 120, 160)],
        ),
    }
    (t_lo, t_hi), colours = palettes[kind]
    th = max(1, int(round(rng.uniform(t_lo, t_hi) * iod)))
    col = tuple(int(c) for c in colours[rng.integers(0, len(colours))])
    layer = img.copy()
    rectangular = rng.integers(0, 2) == 1
    for c in (le, re):
        cc = c + n * dy
        centre, axes = (int(cc[0]), int(cc[1])), (int(hw), int(hh))
        if rng.random() < 0.5:  # lens glare / tint
            lens = np.zeros(img.shape[:2], np.uint8)
            cv2.ellipse(lens, centre, axes, ang, 0, 360, 1, -1)
            gain = rng.uniform(1.03, 1.12)
            img[lens > 0] = np.clip(img[lens > 0].astype(np.float32) * gain + 4, 0, 255).astype(
                np.uint8
            )
            layer[lens > 0] = img[lens > 0]
        if kind == "half_rim":
            cv2.ellipse(layer, centre, axes, ang, 180, 360, col, th, cv2.LINE_AA)
            cv2.ellipse(layer, centre, axes, ang, 0, 180, (200, 200, 205), 1, cv2.LINE_AA)
        elif rectangular:
            box = cv2.boxPoints(((float(cc[0]), float(cc[1])), (2 * hw, 2 * hh), ang))
            cv2.polylines(layer, [np.round(box).astype(np.int32)], True, col, th, cv2.LINE_AA)
        else:
            cv2.ellipse(layer, centre, axes, ang, 0, 360, col, th, cv2.LINE_AA)
    a = le + u * hw - n * 0.05 * iod
    b = re - u * hw - n * 0.05 * iod
    cv2.line(layer, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), col, th, cv2.LINE_AA)
    for c, s in ((le, -1), (re, 1)):
        p0 = c + s * u * hw - n * 0.05 * iod
        p1 = c + s * u * 1.15 * iod - n * 0.02 * iod
        cv2.line(layer, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), col, th, cv2.LINE_AA)
    alpha = 0.6 if kind == "light_colour" else 0.9
    img[:] = np.clip(img * (1.0 - alpha) + layer * alpha, 0, 255).astype(np.uint8)


def _images() -> list[str]:
    paths: set[str] = set()
    for split in SPLITS:
        with (DATASETS / f"{split}.csv").open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                paths.update((row["source"], row["target"]))
    return sorted(paths)


def build(variants: int) -> tuple[np.ndarray, np.ndarray, int]:
    pipeline = FaceSwapper(load_config(profile="balanced")).pipeline
    if pipeline.landmarker is None or pipeline.parser is None:
        raise SystemExit("landmark and parsing models are required")
    rng = np.random.default_rng(SEED)
    shifts: dict[str, list[np.ndarray]] = {k: [] for k in TYPES}
    clean: list[np.ndarray] = []
    for rel in _images():
        image = load_image(
            (DATASETS / rel).resolve(), max_file_bytes=1 << 28, max_pixels=1 << 26
        ).rgb
        faces = pipeline.detect(image)
        if not faces:
            continue
        face = faces[0]
        points = pipeline.landmarker.estimate(image, face)
        prep = clean_source(image, face, points, pipeline.parser, fill=False)
        if prep.classes.get("glasses", 0.0) > 0.005:
            continue  # real glasses: not a clean reference
        base = pipeline.encoder.encode(image, face)
        clean.append(base)
        for kind in TYPES:
            for _ in range(variants):
                drawn = image.copy()
                draw_glasses(drawn, face.landmarks, kind, rng)
                shifts[kind].append(pipeline.encoder.encode(drawn, face) - base)
    means = np.stack([np.mean(shifts[k], axis=0) for k in TYPES])
    q, _ = np.linalg.qr(means.T)
    basis = q.T.copy()
    for i in range(len(TYPES)):
        if basis[i] @ means[i] < 0:
            basis[i] = -basis[i]
    mu = np.mean([basis @ e for e in clean], axis=0)
    return basis.astype(np.float32), mu.astype(np.float32), len(clean)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--variants", type=int, default=3, help="drawings per face and type")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    basis, mu, faces = build(args.variants)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    np.savez(buf, basis=basis, mu=mu)
    args.output.write_bytes(buf.getvalue())
    digest = hashlib.sha256(buf.getvalue()).hexdigest()
    print(f"clean faces: {faces}; basis {basis.shape}; wrote {args.output}")
    print(f"sha256: {digest}")


if __name__ == "__main__":
    sys.exit(main())
