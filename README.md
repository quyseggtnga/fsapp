# localfaceswap — Local Face Swap Engine

Local, offline-first, CPU-compatible face swap engine in Python: takes a
`source` image (identity) and a `target` image and replaces the target face's
identity while keeping the target's pose, expression, lighting, layout and
background. CLI-first with an embeddable Python API.

> **Status: research prototype (M1 foundation, M2 CPU image MVP, M3 masks + restoration,
> M6 video baseline with tracking).**
> The default models (InsightFace SCRFD/ArcFace + InSwapper 128) are licensed for
> **non-commercial research only** — see [docs/licenses/](docs/licenses/).
> Quality has not been evaluated on a consented benchmark dataset yet, and no
> latency/memory figures are claimed here. Planning documents live in
> [docs/foundation_plan/](docs/foundation_plan/).

Use only images you have the right and consent to process. Do not use this tool to
impersonate, harass or mislead. Outputs carry an "edited/synthetic" metadata label
(PNG text / JPEG EXIF), which can be stripped and is not tamper-proof.

## Pipeline

`validate -> load/EXIF orient -> detect/select -> anti-aliased align -> source occluder
analysis (optional fill) -> encode source identity
-> swap inference (128px crop; optional pixel boost) -> mask (106-point jaw contour, target
inner mouth kept when open, optional BiSeNet occlusion parsing) -> bounded LAB color matching
-> inverse warp + two-band blend (face ROI only)
-> face restoration (GPEN, upscaled faces
only, inner mouth re-protected) -> output validation -> atomic save`

Alignment pre-filters large faces with area averaging before warping to the 112/128 px
crops; without it, big source/target faces aliased into grainy, "broken" swaps.

Faces are detected at two scales (`detection.input_sizes: [320, 640]`, merged with NMS):
SCRFD misses very large close-up faces at 640 and small faces in large images at 320.
`configs/cpu.yaml` uses 320 only (faster, misses small faces).

The target is never resized: only the aligned face crop is processed and warped
back; pixels outside the face ROI are copied unchanged (verified on every call).

## Installation

Python 3.10+ (the plan baseline is 3.11; this was developed and tested on 3.12.7).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # Linux/macOS: source .venv/bin/activate
python -m pip install -e ".[cpu,cli,dev]"
```

Install exactly one ONNX Runtime per environment: extra `cpu` (`onnxruntime`) **or**
extra `cuda` (`onnxruntime-gpu`, in a separate environment). `faceswap doctor`
fails if both are present.

Then install the model files, either manually as described in
[models/README.md](models/README.md) or with the explicit download command (sources and
SHA-256 from `models/manifest.yaml`; you must accept the research-only licenses), and check
them:

```bash
faceswap models download --accept-license research   # models the configured profile needs
faceswap models verify
faceswap doctor
```

Nothing is ever downloaded on import, CLI startup or inference. The derived
`glasses_basis_w600k_r50` asset cannot be downloaded (see [Ghost glasses](#configuration));
without it, set `quality.glasses_correction: 0` or use `--profile fast`.

### Google Colab

[notebooks/colab_quickstart.ipynb](notebooks/colab_quickstart.ipynb) clones this repository,
installs it (`onnxruntime-gpu` on a GPU runtime, `onnxruntime` otherwise), downloads the
models after you accept the licenses, writes a session config (cache directory, device,
profile) and runs `faceswap swap` / `faceswap video` on uploaded files. Colab is a cloud VM:
images you upload leave your machine; the last cell deletes inputs and outputs. The CUDA
path is **not tested** on the development machine (no GPU).

## CLI

```bash
faceswap swap --source source.jpg --target target.jpg --output outputs/result.png \
  --backend inswapper --device cpu

# quality options
faceswap swap --source s.jpg --target t.jpg --output out.png --profile high   # or: --enhance false --mask soft --color-match true

# multi-face: list faces, then choose by index (index 0 = largest face)
faceswap inspect --image group.jpg --output outputs/faces.json
faceswap swap --source s.jpg --target group.jpg --output out.png --source-face-index 0 --target-face-index 2

faceswap models list
faceswap models verify
faceswap doctor
faceswap benchmark --dataset benchmarks/datasets/development.csv --backend inswapper \
  --device cpu --output benchmarks/results/cpu_baseline.json
faceswap version
```

Useful swap options: `--profile fast|balanced`, `--face-selection index|largest|center`,
`--threads N`, `--no-overwrite`, `--json`, `--debug-dir DIR` (opt-in; writes face crops —
delete the folder when done), `--config configs/cpu.yaml`.

### Exit codes

| Code | Meaning |
|---|---|
| 0 | Success |
| 2 | Invalid arguments / configuration |
| 3 | Invalid or unreadable image |
| 4 | Face not found |
| 5 | Invalid or ambiguous face selection |
| 6 | Model load failed (missing file, checksum mismatch, bad manifest) |
| 7 | Provider unavailable |
| 8 | Inference failed / output quality check failed |
| 9 | Output write failed |
| 10 | License verification failed |

No partial outputs are left behind: files are written to a temporary file and
atomically renamed. An existing output file is replaced by default — `faceswap swap`,
`faceswap video` and the Python API (`swap_image`, `swap_batch`, `swap_video`) — and the
old file stays intact if the job fails. Pass `--no-overwrite` / `overwrite=False` to
refuse instead (exit code 9, checked before any inference).

## Video

Requires the `video` extra (`pip install -e ".[cpu,cli,video]"`, PyAV with bundled
FFmpeg libraries; no system FFmpeg needed).

```bash
faceswap video --source source.jpg --input input.mp4 --output outputs/result.mp4 --device cpu
faceswap video --source s.jpg --input in.mp4 --output out.mp4 --tracking true --detection-interval 5
faceswap video --source s.jpg --input in.mp4 --output out.mkv --target-face-index 1 --crf 18
```

Pipeline: probe -> decode thread (bounded queue) -> scene-cut detection -> target tracking ->
lookahead (`video.smoothing_window`) -> centred landmark smoothing -> shared image engine
(`swap_face`) -> encode thread (bounded queue) ->
audio stream copy -> output validation (frame count, duration, audio streams) -> atomic rename.

- The source identity is encoded once; sessions are reused for every frame.
- The target person is chosen on the first frame with faces (`--target-face-index` /
  `--face-selection`) and re-associated by ArcFace similarity after detections, scene cuts and
  track loss. Frames where the target is absent or not confidently matched are **left
  unchanged**; another person is never swapped instead.
- Between detections (`video.detection_interval`) the 106-point landmark model tracks the face
  (~ms instead of ~hundreds of ms for multi-scale detection).
- Temporal state (landmark smoothing, color-parameter EMA, mouth-mask hysteresis) is
  reset at scene cuts and on track re-acquisition.
- `--workers N` / `video.workers` (default 1): scene cuts, tracking and smoothing stay in
  frame order, while up to N frames run `swap_face` (swap inference, parsing, masks, colour,
  blending) concurrently on the same sessions, so a GPU gets work while other frames do their
  CPU stages. The color EMA is still applied in frame order and frames are encoded in order:
  the output is identical to `--workers 1` (frame-exact, real models, CPU integration test).
  At most `2 x N` frames are in flight. Memory grows by the extra activations/frames, not by
  model copies (CPU, 640x480, 24 frames, single run: 0.364 -> 0.466 fps, peak RSS 1458 ->
  1833 MB with 3 workers). GPU speed-up is **not benchmarked** (no GPU on the dev machine);
  on Colab T4 try 2-4 and compare `effective_fps` in the result metadata.
- Timestamps are preserved (constant and variable frame rate); audio is copied without
  re-encoding; the container gets an edited-content `comment`. Display-rotation metadata is
  applied to frames (rotated inputs are **NOT TESTED**). Output: `.mp4`, `.mkv`, `.mov`.
- Per-frame failures keep the original frame and are counted in the result metadata
  (`frame_errors`), together with events, per-stage latency, effective FPS and peak RSS.
- **Swap gate** (`video.swap_gate`, default on): without it every tracked frame was swapped
  at full strength, so near-profile heads, faces hidden behind a hand/object (followed only
  by coasting landmarks) or faces found only by the low fallback detection threshold showed
  a floating source face that did not sit on the target. Each frame now gets a score in
  [0, 1], the minimum of: detector confidence (fallback-only scores ramp to 0 at
  `detection.fallback_threshold`), coasting (full for `gate_coast_frames` = 2 frames, then
  0), head yaw (106-landmark yaw proxy, full up to `gate_yaw_start` 0.85, 0 at `gate_yaw_end`
  1.15; on FFHQ smoke/development swaps held up to ~0.8 and showed artefacts from ~0.85) and,
  agreement of the 106 landmarks with the detector (0.15 -> 0.35 inter-ocular distances),
  measured on detection frames and kept for the track's tracked/coasted frames until the
  next detection. Scoring it on detection frames only let the swap fade back in on the 4
  frames in between: on a 240-frame clip showing only the back of the head (the detector
  found a "face" in the hair, agreement 0.38-1.09 on every detection) 211 frames got a
  source face painted on the hair; now 0. Frontal clips are unchanged (180/180 swapped,
  same gate statistics); on a 912-frame real log 6 of 184 detections were above 0.15
  (0.17-0.25, mouth hidden by food), which now lowers the strength for their whole
  intervals instead of making it oscillate. The swap strength follows the score, falling over
  `fade_out_frames` (3) and rising over `fade_in_frames` (3), so the swap fades instead of
  popping; strength 0 leaves the frame unswapped. `metadata.gate` counts faded/skipped frames
  and the limiting factor. Synthetic check (real models, FFHQ face, a grey board sliding over
  the whole face for 14 frames): without the gate the source face was painted on the board
  while coasting; with the gate the board stays clean and the swap fades back in as the face
  reappears. Trade-off: during a fade the target's own face shows partly for a few frames
  (set `fade_in_frames: 1` for an immediate return). Thresholds are initial values; pitch
  (looking up/down), eating/drinking objects and per-region occlusion are not gated yet.
- **Centred landmark smoothing** (`video.smoothing_window`, default 0.1 s): the swapped face
  is placed by the 5-point alignment, so landmark noise moved it around a still target face
  (the swap "jumping" inside the face), and every re-detection (each `detection_interval`
  frames) re-anchored the landmark crop and made it snap (scale steps 1.5-2.4x larger on
  re-detection frames). The causal One Euro filter (min cutoff 1.5 Hz, beta 50) hardly
  smoothed: the landmark noise itself looked like motion and opened the filter. Frames are
  now delayed by the window and each one is smoothed with the frames before *and after* it,
  so there is no lag. The 106 points are split into the rigid head motion (position, scale,
  roll of the 5-point similarity: where the swap is placed) and the expression (points in
  the aligned face frame). The rigid part gets a per-frame local bandwidth: Gaussian
  weighted linear or quadratic fit, full or half window, chosen by estimated bias^2 +
  variance (curvature from the quadratic fit, only where it exceeds its noise), robust
  (Tukey) weights against single-frame landmark glitches. The expression part is smoothed
  only lightly (`smoothing_shape_window` 0.034 s) so lips and eyes keep up with speech.
  Smoothing never crosses a scene cut, a lost or re-acquired track. Measured on frontal
  segments of two local test clips (not in the repo) (60 fps / 30 fps, 260 frames each), median
  |second difference| of the alignment (frame-to-frame jitter): centre 0.70 / 0.97 % IOD
  raw, 0.61 / 0.74 with One Euro, **0.18 / 0.54** centred; scale 0.35 / 0.51 % -> 0.01 /
  0.09 %; roll 0.23 / 0.28 deg -> 0.01 / 0.05 deg; mouth-open ratio deviation from the raw
  landmarks 0.0013-0.003 (a plain 0.1 s window on all points: 0.004-0.005). Synthetic
  motion (0.5 % IOD noise, 1-3 Hz head shake): error 0.25-0.46 % IOD vs raw 0.5 and One
  Euro 0.8-1.8 (lag); a fixed 0.1 s linear window would give 2.8 % at 2 Hz. End to end
  (real swaps; optical flow of the output minus the input's inside the swapped area = how
  much the swapped face moves differently from the target face): hand-over-face / 3/4-view
  segment (240 frames, 60 fps) 1.39 -> **1.13 px** mean (P95 2.57 -> 2.08), excess flicker
  7.7 -> 6.9; frontal segments: 0.340 -> 0.336 px (60 fps) and 0.283 -> 0.301 px (30 fps),
  i.e. no measurable change where the landmarks are already steady. Cost ~3.6 ms/frame;
  extra RAM = the delayed frames (`window x fps`, at most 16 frames). Remaining flicker on
  steady faces sits in the eyes/mouth/hairline (per-pixel map), not in the face position.
  `smoothing_window: 0` restores the causal One Euro filter (`smoothing_min_cutoff`,
  `smoothing_beta`) without delay.
- **Colour statistics on skin only** (images with `color_mode: global` and video): the
  bounded LAB mean/std transfer took its statistics over the whole landmark face, so the
  source's eyes, brows, lips and teeth (different from the target's) biased the skin
  colour. With the face parser available (balanced/high) only parser skin/nose eroded by
  2 % of the crop, minus hands/filled mouth content, is used (falls back to the whole face
  below 5 % of the crop). 38 frames from two local test clips (global mode, no
  restoration): skin mean-colour dE to the target 0.96 -> 0.74 (|da,db| 0.46 -> 0.25).
- **Face-mask temporal consistency** (`video.mask_smoothing`, opt-in, default 0): the
  previous frame's face mask, warped into the current crop, is mixed in where the target
  crop did not change (weight `mask_smoothing x exp(-(change/4)^2)`), so occluders and
  expressions are never smeared. On a 30 fps test clip (high profile) the edge-band
  flicker moved 0.857 -> 0.842 (noise level: the masks there were already stable), so it
  stays off; try 0.6 on clips with a flickering hairline/beard edge. ~1.7 ms/frame.
- `frame_log` also reports `scene_id` (shots so far) and `track_segment` (smoothing never
  crosses segments).
- Inner-mouth protection (images and video) grows the protected polygon by its feather width,
  so the teeth next to the lips stay the target's (16 FFHQ open-mouth faces: teeth dE to the
  target 3.87 -> 1.31, inner mouth 5.19 -> 1.82).
- **Temporal occluders** (`video.temporal_occlusion`, opt-in; on in the Colab notebook):
  objects passing over the face (hair, a cup, a microphone) are often labelled skin by
  BiSeNet, so the swap painted face over them. A running clean-face model in face
  coordinates (canonical 128 px crop, per-pixel mean and spread in LAB, lighting offset from
  the least-changed skin) flags skin that suddenly deviates (`occlusion_threshold` 4 spreads,
  hysteresis, small specks dropped); eyes/brows/mouth are flagged only with a 1.5x stronger
  deviation and when connected to an object found on the skin (never blinks or speech on
  their own). Flagged pixels follow the hand path: filled before the swap, target pixels
  pasted back after. The model never learns under flagged pixels, restarts at scene cuts /
  re-acquisition and when more than half of the skin deviates for >15 frames. Synthetic
  clips (real models, moving FFHQ face, objects crossing the lower face, 20 fps): object
  pixels painted over inside the swap area 10.8% -> 1.7% (textured object), 16.0% -> 4.9%
  (hair lock), 2.2% -> 2.9% (flat skin-coloured object: colour cannot separate it); the
  clip without objects was pixel-identical (nothing flagged). ~8 ms/frame (1080p, CPU).
  Limits: an object present when the model starts is learned as face; expressions that
  change the cheeks strongly (broad smile) are **not evaluated** and may keep some target
  skin; `frame_log` reports `occluded_skin` per frame.
  Flags expire: a pixel flagged for more than `occlusion_max_frames` (45) consecutive frames
  is learned again quickly. A real frame log (912 frames) showed a region flagged for 367
  frames that grew slowly while the head turned: the model never learned under its flags,
  so target skin stayed there; with the expiry such a region is released after ~1.5 s.
- **False scene cuts**: the histogram cut detector also fires on stage lights / exposure
  flashes (the same real log: 4 cuts, each followed by a re-acquisition of the same face).
  A cut reset smoothing, colour and occlusion state and forced an ArcFace re-check (a failed
  check left frames unswapped). Now a cut candidate is ignored when the tracked face is
  still the only face at its predicted place and ArcFace confirms the identity (events
  `scene_cut_ignored` / `cut_ignored`); a cut to another person is still a cut. Synthetic
  flash clip (real models): 4 candidates, all ignored, 40/40 frames swapped.
- `--frame-log frames.jsonl` / `video.frame_log`: opt-in per-frame diagnostics (tracking
  event, detector score, coasting age, landmark agreement, yaw, mouth ratio, gate score and
  reason, strength, swapped/error). Numbers only: no pixels, landmarks or embeddings. Use it
  to see why frames were not swapped (e.g. `no_face`, `identity_rejected`, `scene_cut`).

Python: `swapper.swap_video(source="s.jpg", input_video="in.mp4", output_video="out.mp4")`
returns a `VideoResult` (`frames`, `swapped_frames`, `metadata`). Settings live in the YAML
`video:` section (see `configs/default.yaml`).

## Python API

```python
from localfaceswap import FaceSwapper, SwapConfig

config = SwapConfig(backend="inswapper", device="cpu", enhancement=False)
with FaceSwapper(config) as swapper:              # models verified + sessions created once
    result = swapper.swap_image("source.jpg", "target.jpg", output="outputs/result.png")
    print(result.output_path, result.processing_time_ms)

    # NumPy arrays: RGB, uint8, HxWx3 (never modified in place)
    result = swapper.swap_array(source_rgb=source_array, target_rgb=target_array)

    # batch: the source identity is encoded once, results are yielded one by one
    for item in swapper.swap_batch("source.jpg", ["t1.jpg", "t2.jpg"], output_dir="outputs"):
        print(item.output_path)

# YAML config with overrides
with FaceSwapper.from_config("configs/cpu.yaml", threads=2) as swapper:
    ...
```

All failures raise subclasses of `localfaceswap.FaceSwapError` (see
`localfaceswap/exceptions.py`), each with a stable `code` and `exit_code`.
See [examples/](examples/).

## Configuration

Precedence: **CLI args > environment variables > YAML file > profile preset > defaults**.
YAML files: [configs/](configs/) (`default`, `cpu`, `cuda`, `quality`). Environment
variables are listed in [.env.example](.env.example) (`LOCALFACESWAP_*`). Unknown keys are
rejected. Threshold values are initial, uncalibrated starting points.

| Profile | Mask | Inner mouth | Occlusion | Restoration | Dev-set P50 / identity proxy |
|---|---|---|---|---|---|
| `fast` | soft ellipse | swapped | — | — | — |
| `balanced` (default) | 106-point jaw contour + forehead | target kept when open | — | GPEN-256 | 3.33 s / 0.850 |
| `high` | 106-point jaw contour + forehead | target kept when open | BiSeNet | GPEN-512 | 6.08 s / 0.798 |

Measured on the 50-pair FFHQ development set, i5-8250U CPU, 2026-11-28. Without restoration
(alpha blend): 2.99 s / 0.860. The proxy uses the same ArcFace as the swap input.

**Swap passes** (`quality.swap_passes`, default 1 on CPU and GPU; 2 is opt-in): with 2 the
already swapped crop goes through InSwapper once more with the same identity, which makes
the source identity stronger. Development set (50 pairs, balanced, CPU): identity proxy
0.784 -> 0.793 (the proxy uses the swap's own ArcFace, so it favours this), swap time
4.1 -> 5.8 s; a few faces get slightly stronger contrast (GPU timing **not benchmarked**).
Applies to images, batches and video. `metadata.target.mask.swap_passes` reports it.

**Faces cut by the frame** (close-ups, tilted selfies): crop pixels outside the image used to
be black, so InSwapper/GPEN drew dark eyes or hair at the cut edge and the swap did not blend
there. The aligned crops now repeat the border pixels (`BORDER_REPLICATE`; compositing still
uses only in-image pixels). FFHQ faces cut through an eye or the brows (24 cases, swap of
the full image as reference): dE 4.39 -> 3.86 on the face, 6.99 -> 5.52 along the cut edge
(reflect padding 5.86 duplicated glasses frames; a smooth fill 5.75). A consented
close-up (self-swap, the original is the reference): cut-edge band 6.28 -> 5.29. Very large
faces (upscaled >10x from the 128 px swap) are also soft: `quality.swap_resolution: auto`
(256 px pixel boost) helps a little more at ~1.6x the time.

**Personal use / startup time**: `models.license_check: false` turns off the license gate,
the per-model license warnings and the `--accept-license` requirement of `models download`
(for personal, non-commercial use on your own machine; the default stays `true`). It saves
no measurable time (the gate takes ~0.02 ms); what took time at every start was SHA-256
hashing of ~1 GB of weights (3.15 s of a 6.15 s `high` engine start, CPU). A successful
check is now remembered next to each file (`<file>.verified`: size, mtime, digest) and
later starts skip the hashing unless the file changed; `faceswap models verify` always
re-hashes. Checksums are never skipped for a changed file.

**Large close-up faces / skin texture**: InSwapper renders 128 px and GPEN at most 512 px,
so a close-up face (upscaled ~11x on a 1200x900 selfie) came out as a smooth, plastic
surface next to sharp target skin, hands and hair: skin sharpness (Laplacian variance) 4.9
vs 116 in the original; pixel boost 512 barely helped (5.5, 6x slower). Two fixes:
- A blending bug: the composer inverted the upscale factor, so two-band blending always used
  a 1 px band and `detail_transfer` never ran. Fixed (50 development pairs: identity proxy
  0.7705 -> 0.7718, seam sharpness vs target 0.80 -> 0.82, seam dE 2.78 -> 2.76).
- `quality.skin_texture` (high: 0.7, otherwise 0): after restoration, the finest band of the
  swapped skin (Gaussian band of 0.35 crop px, at most 3 image px) is replaced by the
  target's on the target's *skin* only (parser skin/nose; eyes, brows, lips excluded: a
  whole-face detail transfer showed the target's eyes), for faces upscaled > 2x. Development
  set: skin sharpness relative to the target (median) 0.10 -> 0.50 (0.7) -> 0.91 (1.0),
  identity proxy -0.005 (0.7) / -0.008 (1.0). Thin glasses frames of the target come back
  faintly (the parser labels them skin).

**Eye fit** (`quality.eye_refine`, 0-1, default 0): the eye opening and position of the swap
partly follow the source (FFHQ development: ~16 % of the source-target eye-aspect difference
leaks; a squinting/smiling source gives narrower eyes). After the swap the 106-point eye
contours of the result are re-estimated and moved this fraction towards the target's
(local TPS warp, brows and a ring around each eye fixed, moves limited to 0.25 eye width).
Development set (50 pairs, balanced): eye-aspect error 0.0272 -> 0.0224 (0.5) / 0.0192 (1.0),
eye-position error 0.032 -> 0.023 / 0.017 inter-ocular distances, identity proxy -0.008 /
-0.029 (eye shape is also identity). 0.5 is a good value for squinting sources. Tried and
dropped: adding the target's fine eye detail (the restored eyes already carry more fine
detail; it made them softer) and dehazing hazy source lenses before encoding (identity
-0.007, eye contrast +0.3, fired on 11/25 clear real glasses). Hazy source lenses: keep
`glasses_correction` on (a synthetic milky lens lowered output eye contrast by 9 % without
it, 3 % with it); on Colab that needs the glasses basis uploaded in cell 4.

**Mouth fit / teeth** (`quality.mouth_refine`, 0-1, default 0; `configs/default.yaml`: 0.5):
InSwapper redraws the teeth at 128 px (blurred, gapped teeth) and renders the mouth opening
partly from the source (fuller lips, a narrower or shifted gap: 285-329 vs 494-554 inner-mouth
pixels on two talking frames), so the target's teeth pasted back by `mouth_content` met
swapped lips of another shape at their edges. After the swap the result's 106-point inner
lips and mouth corners are re-estimated and moved this fraction towards the target's (local
TPS, a ring around the mouth fixed, moves limited to 0.12 mouth widths); the target's
inner mouth is then kept even when it is only a thin row of teeth (the 8 % sliver limit of
`mouth_content` is lifted, since the lips now line up). 36 smile/talk/eating frames from two
local test clips (no restoration, as in video), against the current output: teeth dE to the
target 1.49 -> 1.38 (core) / 2.50 -> 2.17 (edge band), lips IoU 0.793 -> 0.830, identity
proxy -0.002 (1.0: teeth the same, identity -0.007; slivers kept without the fit: edge band
2.24). Tried and dropped: growing the kept teeth area (more target lip, identity -0.006 to
-0.014, teeth unchanged) and a colour-based teeth detector (caught the skin around the lips,
missed small teeth). Limit: teeth the parser does not label (tiny, blurred, behind food) are
still drawn by InSwapper. Not run on the FFHQ development set yet, so the profiles keep 0.

**3D face-shape transfer** (`quality.face_shape_mode: 3d`; on in `high`, `2d` in balanced;
needs the `hands` extra and `mediapipe_face_landmarker`, Apache-2.0, ~3.8 MB): InSwapper only
gets the source's identity embedding and keeps the *target's* face shape; the 2D morph moves
just the jaw contour in a canonical 2D frame and fades out with yaw. The 3D mode runs the
MediaPipe Face Mesh V2 (478 points with depth, from the pipeline's own detection ROI) on
source and target, aligns the source mesh to the target with a 3D similarity on the
non-expression vertices (i.e. rotates it into the target head pose), and warps the visible
target face (TPS) by the shape difference before the swap: jaw, cheeks, nose and forehead
follow the source; eyes, brows, lips and irises stay fixed (expression); vertices hidden
behind closer ones do not move; outward moves over hair/background are gated as in 2D;
same `face_shape_morph` strength and `face_shape_max_shift` limit; fades out at yaw proxy
0.9-1.2. It does not invent hidden parts. Development set (46 pairs with a valid mesh,
balanced): mesh shape distance to the source 0.0795 (off) / 0.0785 (2d) / 0.0727 (3d),
jaw-contour distance 8.62 / 8.37 / 8.04, identity proxy 0.778 / 0.776 / 0.780; turned faces
(25): 0.087 / 0.087 / 0.080; +0.25 s per face over 2d (CPU). The mesh metric uses the same
mesh model (biased); the jaw metric is the 2D morph's own.

**Mouth content** (`quality.mouth_content`, balanced/high: on; face parser): the landmarks
only see the lips, so a tongue sticking out (lips nearly closed) or a slightly open mouth was
painted over with closed lips / invented teeth. Kept from the target:
- inner-mouth pixels (parser class 11: teeth, tongue) inside the landmark lips grown by 6 %
  of the mouth width: pasted back after the swap (not filled before it: filling made
  InSwapper redraw the lips; identity proxy -0.017 -> -0.008 on 50 development pairs);
- lip/inner-mouth pixels outside them, connected to the lips and reaching >= 0.16 mouth
  widths beyond (a tongue out reached 0.22; the rim of thick lips 0.11 and stays swapped):
  filled before the swap and pasted back; the whole mouth (lips included) is then kept
  from the target (swapped lips of another shape around a pasted tongue looked doubled);
- inner-mouth slivers below 8 % of the lips area are left to the swap (pasted into lips of
  another shape they were misplaced; FFHQ slivers 0.008-0.063, smallest useful open mouth 0.11).
Development set (50 pairs, balanced): 30 pairs keep some inner mouth, identity proxy -0.008
on average (worst -0.068 on two pairs where the swap without it closed an open mouth or
invented teeth: the proxy favours InSwapper's own mouth); no protrusion triggered. A
consented tongue-out close-up (self-swap): tongue-area dE to the original 7.74 -> 3.80.

**Hands over the face** (`quality.hand_protection`: on in `high`, off in balanced/fast; needs
`pip install ".[hands]"` (LiteRT) and the `mediapipe_hand_landmarker` model, Apache-2.0):
skin-coloured fingers on the face (a hand under the chin, a finger on the cheek, a hand
holding a phone) pass the colour skin guard and BiSeNet (no hand class), so the swap painted
face over them. The MediaPipe hand landmarker (palm detector on face-centred squares of 1.5/2/3
face sizes + 21 landmarks) gives a tight hand silhouette (palm + tapered finger capsules,
0.9/0.8/0.72 of the knuckle pitch per phalanx, small margin). Where it overlaps the face, the
hand is filled in (membrane fill) in the aligned crop *before* the swap, so InSwapper does not
render a blurred, too-wide copy of the fingers; the target's real hand pixels are pasted back
after swap/restoration, and the jaw morph is skipped for that face. (A first version used a
~1.3x finger width that kept a band of target face skin around the hand.)
Measured (FFHQ smoke/development, `high`): on 5 real hands over faces the hand-region dE to
the target went from 1.5-30 to <= 0.5, identity proxy change -0.008 .. +0.003; on the 50
development pairs 1 pair has a hand (activated), the other 49 outputs are pixel-identical;
~0.13-0.25 s per face on CPU. Limits: hands cut by the image border, gloved hands and hands
holding objects are often missed (model card scope); objects other than hands are not covered.
`metadata.target.mask.hands` reports detections. Video: per frame, not temporally smoothed
(**not evaluated on video**).

**Lip colour** (`quality.lip_color_match`, balanced/high: 1.0, fast: 0; the swapped crop
is parsed once more, ~+0.2 s CPU): the swapped lips move towards the target's lip colour
(lipstick kept, lips no longer tinted by the skin transfer). Bounded shift, feathered lip
mask; skipped when either lip region is missing or the two disagree in size. Development
set (50 pairs): lip colour dE76 to the target 8.3 -> 4.1, identity proxy -0.003; 2x
upscaled targets (20 pairs): 7.5 -> 3.5. Video: applied per frame, not temporally smoothed
(**not evaluated on video**). `metadata.target.mask.lip_color` reports it. A skin-tone
evening step was evaluated and dropped: the swap's skin chroma was no blotchier than the
target's (equal without restoration; GPEN adds a little).

Individual switches (`quality.*`): `mask_mode` (`landmark|soft|ellipse`), `mouth_mask`,
`mouth_open_threshold`, `occlusion_mask`, `blend_mode` (`two_band|alpha`), `swap_resolution`
(`128|256|512|auto`, pixel boost = 4x/16x swap cost), `detail_transfer`, `enhancement`,
`enhancement_model` (`gpen_bfr_256|gpen_bfr_512|gfpgan_1.4`), `enhancement_blend`,
`enhancement_min_upscale`. Restoration runs on the composited face (swapped skin and lips
get the same sharpness as the target's inner mouth) and the inner mouth is protected again
afterwards, because restorers hallucinate teeth on tongues. Video keeps restoration off unless
`video.enhancement: true`. `SwapConfig()` built directly keeps the plan's contract default
`enhancement=False`; YAML/CLI configs get the profile preset.

**Face-shape morph** (`quality.face_shape_morph`, balanced/high: 0.75, fast: 0): InSwapper
keeps the target's face outline, so a narrow source face on a wide target head (or the
reverse) looks like "the source's features inside the target's head". Before swapping, the
target's jaw/cheek/chin contour is moved toward the source's shape, compared in a canonical
frame from the inner landmarks (so image size/framing do not matter). Eyes, brows, nose and
mouth are anchored; the thin-plate-spline field is limited to a region around the face and
fades to zero at its border; strength fades with head yaw; only horizontal reshaping is used
when either mouth is open; per-point shift is capped by `face_shape_max_shift`. Trade-off:
narrowing a jaw stretches the background right next to it (visible on regular patterns such
as fences) — lower the strength for such images. Cost ~0.25 s/image. The ArcFace identity
proxy is unchanged (it ignores the jaw outline), so this was judged visually. Off for video.

**Edge guard** (`quality.edge_guard`: `parsing` in balanced/high, `color`, `off`): the landmark
mask is grown beyond the jaw for identity, and the morph moves the outline, so the swap could
paint skin over hair or dark background next to the face ("bleeding"). Outside the face core
and in the forehead/temple band the mask is multiplied by the probability that the *target*
pixel is skin — from a robust LAB skin model of that face's own cheeks (`color`), combined with
BiSeNet skin/neck classes (`parsing`, needed for skin-coloured/blond hair). The morph may only
move the outline outward where the target is skin. Eyes, brows, nose, mouth and jaw stay fully
swapped. Restoration uses the same colour guard.

**Colour matching** (`quality.color_mode`: `local` default, `global`): the swapped face keeps
its own mid/high frequencies (features, texture) and takes the target's *low-frequency* lighting
and skin tone, estimated by normalized convolution over skin samples only (eyes, brows, lips,
beard and hair excluded), so the face edge meets the neck/cheeks/forehead without a colour step
and one-sided lighting is followed. Restoration is tone-locked (it may add detail but not change
the low-frequency colour). Development set (50 pairs): boundary Delta E 4.30 -> 3.18, P90 8.05 ->
6.30. Video keeps the temporally smoothed `global` mode.

**Source occluders** (`quality.source_cleanup`: `analyze` in balanced/high, `fill`, `off`):
InSwapper only receives the source's ArcFace embedding, so glasses, hair strands or objects on
the source face are encoded with the identity (e.g. faint "ghost" frames on the result). The
source face is parsed (BiSeNet, 224 px ArcFace crop) for glasses, hair below the brows, hats and
hands/objects.
- `analyze` (default) changes no source pixel: it reports what covers the source
  (`metadata.source.cleanup`), warns `source_eyes_occluded` (sunglasses, hair/objects over the
  eyes), `source_face_hair_occluded` and `source_face_heavily_occluded` so a better photo can be
  chosen, and lowers the face-shape morph when the source jaw outline is covered. ~+0.25-0.4 s.
- `fill` also replaces glasses frames, hair strands (parser hair grown along thin dark non-skin
  lines) and objects in the face interior before encoding. Frames are masked tightly, not as a
  fixed band: only thin pixels that differ from the lens background (local median) or from skin,
  plus rims/bridges traced off the parser label (thin metal rims and nose bridges are often not
  labelled); lens interiors (clear or tinted) are kept. The hole is filled with a membrane
  (Laplace) fill from its own border, so brows, creases and shading continue through it, plus
  skin grain from neighbouring pixels; occluder pixels next to the hole are not used as border.
  Eyes are never filled; dark/mirrored lenses and hair over more than 8% of the face are left
  alone and reported. Only filled pixels change in the encoder's 112 px crop.
  `metadata.source.cleanup.filled_fraction` reports the filled share of the face.
- Measured (synthetic frames from `scripts/build_glasses_basis.py` on clean faces, with
  `glasses_correction` 1.5; cosine to the clean-face embedding):

  | Split | Glasses kept (`analyze`) | Previous fill | Current fill | Frame residual dE prev -> now |
  |---|---|---|---|---|
  | smoke+development (380 cases) | 0.929 | 0.887 | 0.924 | 15.4 -> 11.3 |
  | final, evaluation only | 0.927 | 0.884 | 0.922 | 15.0 -> 10.8 |

  Synthetic hair strands: 0.958 kept / 0.952 previous fill / 0.954 current (development).
  Real glasses sources (7 sources x 3 clean targets development, 17 x 3 final): ghost glasses in
  the output ~0% for all modes; identity proxy vs the raw source (biased: the raw source wears
  glasses) 0.760 `analyze` / 0.744 previous / 0.745 current (final 0.746 / 0.724 / 0.729).
  Source-prep time ~+0.06 s over `analyze` (0.32 -> 0.38 s, CPU); end-to-end P50 +0.1 s.
- Why `fill` is still opt-in: with `glasses_correction` on, the embedding already drops the
  glasses, so filling the pixels gains no measured identity (on average -0.005 cos, worst cases
  down to -0.11/-0.15 on thick frames). Use it when the cleaned source itself matters or when a
  thin metal frame / nose bridge still shows faintly. Known limits: short dark bridge ends on
  thick frames can remain; frames the parser does not see on strongly turned faces are not filled;
  around strongly coloured tinted lenses the lens colour can bleed slightly into the filled frame.

**Ghost glasses** (`quality.glasses_correction`: 1.5 in balanced/high, 0 = off; needs
`source_cleanup` analyze/fill and the derived asset `glasses_basis_w600k_r50`): when the source
analysis finds glasses (>= 2% of the source face), the "wearing glasses" part of the source
*embedding* is removed instead of touching pixels. `scripts/build_glasses_basis.py` estimates
four directions (thick dark, thin metal, half-rim, light/coloured frames) from synthetic glasses
drawn on the clean smoke/development faces; only the excess over the clean-face mean is removed
(`e' = normalize(e - k * max(B e - mu, 0) @ B)`), so a face without that signal is unchanged.
No extra inference (vector maths only); also applies to video (identity is computed once).
Measured on 7 glasses sources x 3 clean targets (smoke+development, balanced profile):
ghost glasses in the output face (parser) 3.1% -> 0.01%; identity proxy vs the raw source
0.770 -> 0.757 (the raw source includes the glasses); the source embedding moves cos 0.977-0.997.
Final split (17 glasses sources x 3 targets, evaluation only): 3.29% -> 0.40%, identity proxy
0.755 -> 0.742. Visually, thick and medium frames disappear; very thin metal frames fade but can
stay faintly visible. Not handled: a source with dark/mirrored sunglasses can still produce
sunglasses-like eyes on the target (the basis has no dark-lens direction; the source analysis
warns `source_eyes_occluded` - use another source photo). k = 3 over-corrects (it can draw glasses on the result), hence the
1.5 default and the 0-3 range. `metadata.source.cleanup.glasses_correction` reports it.

Known limits: heavy beards may leave partial beard texture; very thin metal source glasses can
still appear as faint frames (see ghost glasses above); restoration slightly shifts identity
(measured above).

## Benchmark

Dataset CSV columns: `pair_id,source,target,category,source_face_index,target_face_index`
(paths relative to the CSV). Only use images with documented rights/consent.

### FFHQ benchmark datasets (local research use)

`scripts/build_ffhq_dataset.py` builds `benchmarks/datasets/{smoke,development,final}.csv`
(default 10/50/100 pairs) from FFHQ **aligned 1024×1024** images; the in-the-wild files
currently require a Google sign-in. Steps:

1. Download `ffhq-dataset-v2.json` (Drive id `16N0RV4fHI6joBuKbQAoG34V_cQk7vxSA`, MD5
   `425ae20f06a4da1d4dc0f46d40ba5fd6`) to `.cache/datasets/ffhq/`.
2. `python scripts/build_ffhq_dataset.py` — downloads only the selected images (size + MD5
   verified, failed pairs skipped), keeps each Flickr owner in a single split, labels pose
   heuristically from landmarks, sets face indices with the detector, and writes
   `ffhq_sources.csv` (author/license per image) and `smoke_edgecases.csv`.

FFHQ is CC BY-NC-SA 4.0 with per-image Flickr licenses: non-commercial, keep results local.
Aligned crops always show one large centered face, so they do not cover small faces, large
scenes or group photos (partly covered by `smoke_edgecases.csv`). Do not tune on `final.csv`.

The JSON report records environment, model hashes, config hash, cold start
(initialization + first inference), P50/P90/P95/max latency overall and per stage,
throughput, peak RSS, success rate and failures by error code. A per-sample CSV is
written next to it. Values not measured are `null` with a note (e.g. VRAM, human
realism). The identity-similarity value uses the same ArcFace model as the swap
input and is therefore a biased proxy.

## Tests

```bash
python -m pytest                      # unit + regression tests, models tests auto-skip if absent
python -m ruff check src tests
python -m mypy
```

Tests that need real faces read consented images from the folder in
`LOCALFACESWAP_TEST_IMAGES` (files `source.*`, `target.*`); they are skipped otherwise.
No real-face fixtures are committed.

## Project layout

```
src/localfaceswap/
  api.py, cli.py, config.py, exceptions.py, types.py
  core/      pipeline.py, registry.py, selection.py, benchmark.py
  analysis/  detection.py (SCRFD), landmarks.py, alignment.py, embedding.py (ArcFace),
             parsing.py (BiSeNet), source_prep.py, glasses_identity.py
  backends/  base.py, inswapper.py
  processing/ masks.py, colors.py, blending.py, quality.py, skin.py, face_shape.py,
             restoration.py
  runtime/   onnx.py, providers.py, cache.py, download.py
  io/        images.py, metadata.py
  video/     decoder.py, encoder.py, tracking.py, temporal.py, processing.py
configs/ models/ docs/licenses/ examples/ scripts/ tests/ notebooks/ (Colab)
benchmarks/datasets (FFHQ CSVs)  benchmarks/results (A/B + CPU baseline JSON, no images)
```

Not implemented yet (by plan order): MobileFaceSwap/GHOST backends (P1, need
license/contract verification), CUDA/FP16 benchmarks (M4, **CUDA path NOT TESTED** — no GPU
on the dev machine), multi-person video swapping, real-time video.
