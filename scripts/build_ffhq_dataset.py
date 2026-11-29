"""Build smoke / development / final benchmark datasets from FFHQ (aligned 1024x1024).

FFHQ in-the-wild files currently require a Google sign-in, so the publicly
downloadable aligned 1024x1024 images are used. Every file is verified against the
official metadata (size + MD5); a pair whose files fail to download is skipped and
the next candidate pair is used.

Licensing: the FFHQ dataset is CC BY-NC-SA 4.0 (NVIDIA); each image keeps its own
Flickr license (CC BY / CC BY-NC / Public Domain / CC0 / US Gov). Author/license per
image is written to ``ffhq_sources.csv``. Research, non-commercial, local use only.

Leakage control: all images of one Flickr owner (a proxy for "same person") are used
in a single split only, and source/target of a pair come from different owners.
FFHQ has no identity labels, so this is a best-effort guarantee.

Usage (from the repo root, models installed for the face-index annotation step):
    python scripts/build_ffhq_dataset.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

DRIVE_URL = "https://drive.usercontent.google.com/download?id={id}&export=download&confirm=t"
SPLITS = ("smoke", "development", "final")
CSV_FIELDS = [
    "pair_id",
    "source",
    "target",
    "category",
    "source_face_index",
    "target_face_index",
    "source_ffhq_id",
    "target_ffhq_id",
    "source_pose",
    "target_pose",
    "notes",
]


@dataclass
class Candidate:
    ffhq_id: str
    owner: str
    spec: dict
    metadata: dict
    pose: str


@dataclass
class SplitState:
    name: str
    needed: int
    pairs: list[tuple[Candidate, Candidate]] = field(default_factory=list)
    pending: Candidate | None = None


def pose_bin(landmarks: list[list[float]]) -> str:
    """Rough yaw proxy from 68-point landmarks (uncalibrated, labels only)."""
    lm = np.asarray(landmarks, dtype=np.float64)
    left, right, nose = lm[0, 0], lm[16, 0], lm[30, 0]
    width = right - left
    if width <= 1:
        return "extreme_pose"
    yaw = abs((nose - left) / width - 0.5) * 2.0  # 0 = frontal, ~1 = profile
    if yaw < 0.2:
        return "frontal"
    if yaw < 0.5:
        return "three_quarter"
    return "extreme_pose"


def owner_of(metadata: dict) -> str:
    parts = metadata.get("photo_url", "").split("/")
    return parts[4] if len(parts) > 4 and parts[4] else metadata.get("author", "unknown")


def download(spec: dict, root: Path, timeout: float) -> tuple[bool, str]:
    """Download one file to ``root/file_path`` and verify size + MD5 (resumable)."""
    dest = root / spec["file_path"]
    if (
        dest.is_file()
        and dest.stat().st_size == spec["file_size"]
        and hashlib.md5(dest.read_bytes()).hexdigest() == spec["file_md5"]
    ):
        return True, "cached"
    file_id = spec["file_url"].split("id=")[-1]
    try:
        with urllib.request.urlopen(DRIVE_URL.format(id=file_id), timeout=timeout) as res:
            data = res.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return False, f"network: {exc}"
    if len(data) != spec["file_size"] or hashlib.md5(data).hexdigest() != spec["file_md5"]:
        head = data[:2000].decode("utf-8", "ignore").lower()
        reason = "sign-in required" if "sign-in" in head or "signin" in head else "quota/html"
        if not head.startswith("<"):
            reason = "size/md5 mismatch"
        return False, reason
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return True, "downloaded"


def build_pairs(args: argparse.Namespace, entries: dict) -> dict[str, SplitState]:
    rng = random.Random(args.seed)
    ids = sorted(entries, key=int)
    rng.shuffle(ids)
    states = {
        "smoke": SplitState("smoke", args.smoke),
        "development": SplitState("development", args.development),
        "final": SplitState("final", args.final),
    }
    owner_split: dict[str, str] = {}
    consecutive_failures = 0
    split_cycle = 0
    log = open(args.out_dir / "ffhq_download_log.txt", "w", encoding="utf-8")  # noqa: SIM115
    try:
        for ffhq_id in ids:
            open_splits = [s for s in states.values() if len(s.pairs) < s.needed]
            if not open_splits:
                break
            entry = entries[ffhq_id]
            owner = owner_of(entry["metadata"])
            if owner in owner_split:
                state = states[owner_split[owner]]
                if len(state.pairs) >= state.needed:
                    continue
            else:
                state = open_splits[split_cycle % len(open_splits)]
                split_cycle += 1
            if state.pending is not None and state.pending.owner == owner:
                continue
            cand = Candidate(
                ffhq_id=ffhq_id,
                owner=owner,
                spec=entry["image"],
                metadata=entry["metadata"],
                pose=pose_bin(entry["image"]["face_landmarks"]),
            )
            ok, reason = download(cand.spec, args.image_root, args.timeout)
            log.write(f"{ffhq_id}\t{state.name}\t{reason}\n")
            if not ok:
                consecutive_failures += 1
                print(f"  skip {ffhq_id} ({reason})", flush=True)
                if consecutive_failures >= args.max_consecutive_failures:
                    raise SystemExit(
                        f"aborting: {consecutive_failures} consecutive download failures "
                        f"(last: {reason}); rerun later to resume"
                    )
                continue
            consecutive_failures = 0
            owner_split[owner] = state.name
            if state.pending is None:
                state.pending = cand
            else:
                state.pairs.append((state.pending, cand))
                state.pending = None
                done = sum(len(s.pairs) for s in states.values())
                total = sum(s.needed for s in states.values())
                print(
                    f"  {state.name}: {len(state.pairs)}/{state.needed} (total {done}/{total})",
                    flush=True,
                )
            time.sleep(args.delay)
    finally:
        log.close()
    missing = {s.name: s.needed - len(s.pairs) for s in states.values() if len(s.pairs) < s.needed}
    if missing:
        raise SystemExit(f"not enough downloadable candidates: {missing}")
    return states


def make_detector():
    """Detector from the installed package (default config, CPU)."""
    from localfaceswap.api import build_detector
    from localfaceswap.config import load_config
    from localfaceswap.core.registry import ModelRegistry
    from localfaceswap.runtime.providers import select_providers

    cfg = load_config()
    registry = ModelRegistry(cfg.manifest_path, cfg.cache_dir, cfg.license_usage)
    return build_detector(cfg, registry, select_providers(cfg.device, strict=cfg.strict_provider))


def central_face_index(detector, path: Path) -> tuple[int | None, int]:
    """Index (in localfaceswap order) of the face closest to the image center."""
    from localfaceswap.core.selection import sort_faces

    rgb = np.asarray(Image.open(path).convert("RGB"))
    faces = sort_faces(detector.detect(rgb))
    if not faces:
        return None, 0
    h, w = rgb.shape[:2]
    dists = [
        np.hypot((f.bbox[0] + f.bbox[2]) / 2 - w / 2, (f.bbox[1] + f.bbox[3]) / 2 - h / 2)
        for f in faces
    ]
    return int(np.argmin(dists)), len(faces)


def rel(path: Path, base: Path) -> str:
    import os

    return Path(os.path.relpath(path.resolve(), base.resolve())).as_posix()


def write_split_csv(state: SplitState, args: argparse.Namespace, detector) -> None:
    rows = []
    for i, (src, tgt) in enumerate(state.pairs, start=1):
        src_path = args.image_root / src.spec["file_path"]
        tgt_path = args.image_root / tgt.spec["file_path"]
        s_idx, s_n = central_face_index(detector, src_path)
        t_idx, t_n = central_face_index(detector, tgt_path)
        notes = []
        if s_idx is None:
            notes.append("source_no_detection")
        if t_idx is None:
            notes.append("target_no_detection")
        if s_n > 1 or t_n > 1:
            notes.append(f"faces_detected_s{s_n}_t{t_n}")
        rows.append(
            {
                "pair_id": f"{state.name[0]}{i:03d}",
                "source": rel(src_path, args.out_dir),
                "target": rel(tgt_path, args.out_dir),
                "category": tgt.pose,
                "source_face_index": "" if s_idx is None else s_idx,
                "target_face_index": "" if t_idx is None else t_idx,
                "source_ffhq_id": src.ffhq_id,
                "target_ffhq_id": tgt.ffhq_id,
                "source_pose": src.pose,
                "target_pose": tgt.pose,
                "notes": ";".join(notes),
            }
        )
    with (args.out_dir / f"{state.name}.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_sources(states: dict[str, SplitState], args: argparse.Namespace) -> None:
    fields = [
        "ffhq_id",
        "split",
        "role",
        "owner",
        "author",
        "license",
        "license_url",
        "photo_url",
        "file_md5",
    ]
    with (args.out_dir / "ffhq_sources.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for state in states.values():
            for src, tgt in state.pairs:
                for role, c in (("source", src), ("target", tgt)):
                    writer.writerow(
                        {
                            "ffhq_id": c.ffhq_id,
                            "split": state.name,
                            "role": role,
                            "owner": c.owner,
                            "author": c.metadata.get("author", ""),
                            "license": c.metadata.get("license", ""),
                            "license_url": c.metadata.get("license_url", ""),
                            "photo_url": c.metadata.get("photo_url", ""),
                            "file_md5": c.spec["file_md5"],
                        }
                    )


def write_edge_cases(state: SplitState, args: argparse.Namespace, detector) -> None:
    """Synthetic robustness cases derived from smoke images only (no split leakage)."""
    out = args.edge_root
    out.mkdir(parents=True, exist_ok=True)
    (s1, t1) = state.pairs[0]
    (_, t2) = state.pairs[1]
    src_path = args.image_root / s1.spec["file_path"]
    t1_img = Image.open(args.image_root / t1.spec["file_path"]).convert("RGB")
    t2_img = Image.open(args.image_root / t2.spec["file_path"]).convert("RGB")
    rng = np.random.default_rng(args.seed)

    def canvas(w: int, h: int) -> Image.Image:
        y, x = np.mgrid[0:h, 0:w]
        bg = np.stack([x * 200 // w + 30, y * 200 // h + 30, np.full_like(x, 110)], -1)
        return Image.fromarray(bg.astype(np.uint8))

    multi = canvas(2200, 1100)
    multi.paste(t1_img.resize((600, 600), Image.LANCZOS), (120, 300))
    multi.paste(t2_img.resize((900, 900), Image.LANCZOS), (1150, 100))
    multi.save(out / "multi_face.png")
    large = canvas(4000, 3000)
    large.paste(t1_img.resize((320, 320), Image.LANCZOS), (2600, 900))
    large.save(out / "large_canvas_small_face.png")
    exif = Image.Exif()
    exif[0x0112] = 6
    t1_img.transpose(Image.ROTATE_90).save(
        out / "exif_rotated.jpg", quality=95, exif=exif.tobytes()
    )
    rgba = t1_img.convert("RGBA")
    alpha = np.full((1024, 1024), 255, np.uint8)
    alpha[:200, :200] = 0
    rgba.putalpha(Image.fromarray(alpha))
    rgba.save(out / "rgba.png")
    Image.fromarray(rng.integers(0, 255, (768, 1024, 3), dtype=np.uint8)).save(out / "no_face.png")
    good = (out / "multi_face.png").read_bytes()
    (out / "corrupt.png").write_bytes(good[: len(good) // 50])

    multi_idx = ""
    from localfaceswap.core.selection import sort_faces

    faces = sort_faces(detector.detect(np.asarray(multi)))
    for i, f in enumerate(faces):  # the smaller pasted face on the left half
        if (f.bbox[0] + f.bbox[2]) / 2 < 1100:
            multi_idx = str(i)
            break
    s_idx, _ = central_face_index(detector, src_path)
    cases = [
        (
            "e01",
            "multi_face.png",
            "multiple_faces",
            multi_idx,
            "ok",
            f"{len(faces)} faces detected",
        ),
        (
            "e02",
            "large_canvas_small_face.png",
            "large_image_small_face",
            "",
            "ok_or_face_not_found",
            "12 MP",
        ),
        (
            "e03",
            "exif_rotated.jpg",
            "exif_orientation",
            "",
            "ok",
            "output must be upright 1024x1024",
        ),
        ("e04", "rgba.png", "alpha_channel", "", "ok", "alpha dropped with warning"),
        ("e05", "no_face.png", "no_face", "", "face_not_found", ""),
        ("e06", "corrupt.png", "corrupt", "", "invalid_image", "truncated PNG"),
    ]
    fields = [
        "pair_id",
        "source",
        "target",
        "category",
        "source_face_index",
        "target_face_index",
        "expected",
        "notes",
    ]
    with (args.out_dir / "smoke_edgecases.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for pid, name, cat, t_idx, expected, note in cases:
            writer.writerow(
                {
                    "pair_id": pid,
                    "source": rel(src_path, args.out_dir),
                    "target": rel(out / name, args.out_dir),
                    "category": cat,
                    "source_face_index": "" if s_idx is None else s_idx,
                    "target_face_index": t_idx,
                    "expected": expected,
                    "notes": note,
                }
            )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--metadata", type=Path, default=Path(".cache/datasets/ffhq/ffhq-dataset-v2.json")
    )
    parser.add_argument("--image-root", type=Path, default=Path(".cache/datasets/ffhq"))
    parser.add_argument("--edge-root", type=Path, default=Path(".cache/datasets/ffhq_edgecases"))
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks/datasets"))
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--smoke", type=int, default=10)
    parser.add_argument("--development", type=int, default=50)
    parser.add_argument("--final", type=int, default=100)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--delay", type=float, default=0.2, help="pause between downloads (s)")
    parser.add_argument("--max-consecutive-failures", type=int, default=25)
    args = parser.parse_args()

    if not args.metadata.is_file():
        print(f"metadata not found: {args.metadata} (download ffhq-dataset-v2.json first)")
        return 2
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print("loading metadata...", flush=True)
    entries = json.loads(args.metadata.read_text(encoding="utf-8"))
    states = build_pairs(args, entries)
    print("annotating face indices with the localfaceswap detector...", flush=True)
    detector = make_detector()
    for state in states.values():
        write_split_csv(state, args, detector)
    write_sources(states, args)
    write_edge_cases(states["smoke"], args, detector)
    print(
        f"done: {', '.join(f'{s.name}={len(s.pairs)}' for s in states.values())} -> {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
