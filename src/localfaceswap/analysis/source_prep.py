"""Source-face occluder analysis and (opt-in) cleanup before identity encoding.

With ``fill=False`` (``source_cleanup: analyze``) only the analysis below runs: occluder
fractions, warnings and the jaw-contour reliability; no pixel changes.

The source image only reaches the swapper through its ArcFace embedding, so anything
covering the source face (glasses frames, hair strands, a hat brim, a hand or object) is
encoded too and re-appears on the target ("ghost glasses", hair streaks). This module
finds such occluders on a 224 px ArcFace-aligned crop with the face parser and, with
``fill=True``, replaces them before encoding.

What decides the identity cost of a fill (measured, see README): filling pixels that are
not occluded (wrinkles, eyelid creases, brow edges taken for a frame) and painting flat skin
colour over shape cues both move the embedding more than the occluder did. So:

* Glasses: only the frame pixels are filled, not a fixed band. Inside / next to the parser's
  glasses label, a pixel is frame when it does not look like this face's skin or stands out
  from a median-filtered background (wide non-skin blobs in the lens zones, i.e. tinted lens
  areas, are dropped). Thin metal rims and bridges the parser misses or mis-places are traced
  along the label outline (strongest thin line along the outline normal, smoothed along the
  outline) and between the lenses; detections then follow connected thin lines / clearly
  non-skin pixels a short distance beyond the label.
* Content: a membrane (Laplace) interpolation from the hole boundary plus skin grain taken
  from the surrounding pixels, so brows, creases and nose shading continue through the hole.

The eye regions are never filled (an inpainted eye is worse than a framed one). Unrecoverable
cases (dark lenses or hair over the eyes, most of the face covered) are not invented: they
are reported as warnings so another source photo can be used. Hair above the brows (the
natural hairline) is left alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from localfaceswap.analysis.alignment import align_face, apply_affine, arcface_template
from localfaceswap.analysis.landmarks import EYEBROWS_106, JAW_CONTOUR_106
from localfaceswap.analysis.parsing import FaceParser
from localfaceswap.processing.skin import SkinModel, face_polygon
from localfaceswap.types import DetectedFace

CROP = 224
GLASSES = 6
HAIR = 17
OCCLUDER_CLASSES = (0, 9, 16, 17, 18)  # background (hands/objects), earring, cloth, hair, hat
FEATURE_CLASSES = (2, 3, 4, 5, 11, 12, 13)  # brows, eyes, mouth: never filled or sampled
DARK_LENS_RATIO = 0.6  # lens lightness below 60% of the skin's -> sunglasses
MAX_FILL_FRACTION = 0.35  # above this the source is too occluded to trust a fill
MIN_FILL_FRACTION = 0.005  # smaller occlusions are not worth touching the source
INTERIOR_MARGIN_IOD = 0.15  # hair/objects closer than this to the outline are left alone
MAX_HAIR_FILL = 0.08  # hair over more of the face than this is not filled (warned)
GROW_PX = 2  # hair/objects are grown by this many px before filling
EYE_GROW_IOD = 0.06  # protected margin around the eye landmarks
EYE_HIDDEN_FRACTION = 0.3  # warn when this share of the eye regions is covered
STRAND_WIDTH_IOD = 0.1  # black-hat size: dark lines thinner than this are strand candidates
STRAND_CONTRAST = 8.0  # L* units (0-100) a strand is darker than its surroundings
STRAND_SKIN_MAX = 0.4  # strand pixels must not look like this face's skin
STRAND_REACH_IOD = 0.6  # how far strands are followed from the parser's hair region
# glasses frames (all sizes in inter-ocular distances of the 224 px crop)
FRAME_WIDTH_IOD = 0.07  # widest expected rim; sets the median background and the lens core
FRAME_SKIN_MAX = 0.3  # near the glasses label: pixels less skin-like than this are frame
FRAME_NEAR_DE = 12.0  # near the label: Lab distance to the median background -> frame
FRAME_LINE_DE = 16.0  # beyond the label: only thin lines this contrasted are followed
FRAME_EXT_SKIN = 0.1  # beyond the label: or clearly non-skin pixels (thick bridges)
FRAME_REACH_IOD = 0.4  # how far frame detections are followed beyond the label
FRAME_BLOB_IOD = 0.16  # non-skin blobs wider than this in a lens zone are lens tint
LENS_ZONE_IOD = 0.35  # blob centroids this close to an eye centre are in a lens zone
FRAME_GROW_PX = 1  # anti-aliased frame edges
RIM_SEARCH_IOD = 0.1  # rim tracking: search distance along the label-outline normal
RIM_LINE_IOD = 0.08  # rim tracking: thin-line (top-hat/black-hat) kernel
RIM_THRESH = 4.0  # rim tracking: minimum thin-line contrast in L*
RIM_SMOOTH = 7  # rim tracking: half window (outline points) of the offset median
RIM_THICK = 2  # px drawn per tracked rim / bridge segment
BRIDGE_KERNEL_IOD = 0.16  # bridge: vertical line kernel (thin and thick bars)
BRIDGE_MIN_SUPPORT = 0.6  # bridge: share of columns that must show the bar
TEXTURE_GAIN = 0.7  # skin grain added over the membrane fill
TEXTURE_SHIFT_IOD = 0.08  # grain is sampled this far around the hole
FEATHER_SIGMA = 1.2
UNRELIABLE_REACH_PX = 6  # occluder pixels this close to the hole are not boundary values
_K3 = np.ones((3, 3), np.uint8)
_EYE_L = list(range(33, 43))
_EYE_R = list(range(87, 97))


def _eye_regions(pts: np.ndarray, iod: float) -> np.ndarray:
    mask = np.zeros((CROP, CROP), np.uint8)
    for group in (_EYE_L, _EYE_R):
        cv2.fillConvexPoly(mask, cv2.convexHull(np.round(pts[group]).astype(np.int32)), 1)
    grow = max(1, int(round(EYE_GROW_IOD * iod)))
    return np.asarray(cv2.dilate(mask, _K3, iterations=grow)) > 0


def _reconstruct(seed: np.ndarray, allowed: np.ndarray, steps: int) -> np.ndarray:
    """Morphological reconstruction of ``seed`` inside ``allowed``, at most ``steps`` px."""
    region = seed & allowed
    for _ in range(steps):
        nxt = (np.asarray(cv2.dilate(region.astype(np.uint8), _K3)) > 0) & allowed
        if np.array_equal(nxt, region):
            break
        region = nxt
    return region


def _lab(rgb: np.ndarray) -> np.ndarray:
    return np.asarray(cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB))


def _thin_line_response(light: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Light or dark structures thinner than ``kernel`` (max of top-hat and black-hat), L*."""
    return np.maximum(
        cv2.morphologyEx(light, cv2.MORPH_TOPHAT, kernel),
        cv2.morphologyEx(light, cv2.MORPH_BLACKHAT, kernel),
    )


def _track_rims(glasses: np.ndarray, ridge: np.ndarray, iod: float) -> np.ndarray:
    """Thin rims near the glasses label outline (the label is often a few px off the rim).

    Per outline point: the strongest thin line along the outline normal; the offsets are
    median-smoothed along the outline so one continuous rim is followed (not wrinkles);
    segments whose contrast is below RIM_THRESH are dropped.
    """
    out = np.zeros(glasses.shape, np.uint8)
    reach = max(2, int(round(RIM_SEARCH_IOD * iod)))
    offsets = np.arange(-reach, reach + 1, dtype=np.float32)
    contours, _ = cv2.findContours(
        glasses.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    for contour in contours:
        c = contour[:, 0, :].astype(np.float32)
        n = len(c)
        if n < 4 * RIM_SMOOTH:
            continue
        tangent = np.roll(c, -3, axis=0) - np.roll(c, 3, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True) + 1e-6
        normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
        xs = c[:, None, 0] + normal[:, None, 0] * offsets[None, :]
        ys = c[:, None, 1] + normal[:, None, 1] * offsets[None, :]
        profile = cv2.remap(ridge, xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR)
        best = np.argmax(profile, axis=1)
        w = RIM_SMOOTH
        padded = np.concatenate([best[-w:], best, best[:w]])
        windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * w + 1)
        smooth = np.median(windows, axis=1).astype(int)
        px = c[:, 0] + normal[:, 0] * offsets[smooth]
        py = c[:, 1] + normal[:, 1] * offsets[smooth]
        strength = cv2.remap(
            ridge, px[None].astype(np.float32), py[None].astype(np.float32), cv2.INTER_LINEAR
        )[0]
        keep = strength > RIM_THRESH
        pts = np.round(np.stack([px, py], axis=1)).astype(int)
        for i in np.nonzero(keep & np.roll(keep, -1))[0]:
            j = (i + 1) % n
            p0 = (int(pts[i, 0]), int(pts[i, 1]))
            p1 = (int(pts[j, 0]), int(pts[j, 1]))
            cv2.line(out, p0, p1, 1, RIM_THICK)
    return out > 0


def _track_bridge(light: np.ndarray, pts: np.ndarray, iod: float) -> np.ndarray:
    """Bridge bar between the lenses: per column the strongest horizontal line, median-
    smoothed across columns; only kept when most columns show it."""
    out = np.zeros(light.shape, np.uint8)
    x_left, x_right = float(pts[38][0]), float(pts[88][0])
    y_eyes = float(pts[38][1] + pts[88][1]) / 2.0
    cols = np.arange(int(x_left + 0.25 * iod), int(x_right - 0.25 * iod))
    y0 = int(max(0.0, y_eyes - 0.3 * iod))
    y1 = int(min(float(light.shape[0]), y_eyes + 0.1 * iod))
    if len(cols) < 5 or y1 - y0 < 3 or cols[0] < 0 or cols[-1] >= light.shape[1]:
        return out > 0
    size = max(3, int(round(BRIDGE_KERNEL_IOD * iod)) | 1)
    band = _thin_line_response(light, np.ones((size, 1), np.uint8))[y0:y1, cols]
    rows = cv2.medianBlur(np.argmax(band, axis=0).astype(np.float32)[None], 5)[0].astype(int)
    strength = band[rows, np.arange(len(cols))]
    keep = strength > RIM_THRESH
    if float(keep.mean()) < BRIDGE_MIN_SUPPORT:
        return out > 0
    for i in np.nonzero(keep[:-1] & keep[1:])[0]:
        p0 = (int(cols[i]), int(y0 + rows[i]))
        p1 = (int(cols[i + 1]), int(y0 + rows[i + 1]))
        cv2.line(out, p0, p1, 1, RIM_THICK)
    return out > 0


def _glasses_frames(
    light: np.ndarray,
    glasses: np.ndarray,
    background_de: np.ndarray,
    skin_like: np.ndarray,
    eyes: np.ndarray,
    features: np.ndarray,
    inside: np.ndarray,
    pts: np.ndarray,
    iod: float,
) -> np.ndarray:
    """Frame pixels (rims, bridge, pads, temples) of the glasses, see the module docstring."""
    allowed = ~eyes & ~features
    near = np.asarray(cv2.dilate(glasses.astype(np.uint8), _K3, iterations=GROW_PX)) > 0
    cand = near & allowed & ((skin_like < FRAME_SKIN_MAX) | (background_de > FRAME_NEAR_DE))
    # frames are thin: wide non-skin blobs centred in a lens zone are tint/shadow, not frame
    # (a thick bridge between the lenses is outside the zones and kept)
    d = max(3, int(round(FRAME_BLOB_IOD * iod)) | 1)
    blobs = cv2.morphologyEx(
        cand.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))
    )
    count, comp, _, centroids = cv2.connectedComponentsWithStats(blobs, connectivity=8)
    eye_centres = np.stack([pts[38], pts[88]])
    tint = np.zeros_like(cand)
    for c in range(1, count):
        if np.linalg.norm(eye_centres - centroids[c], axis=1).min() < LENS_ZONE_IOD * iod:
            tint |= comp == c
    # a frame line running along the tint is part of the blob too; it stands out from the
    # median background, the smooth tint does not
    tint &= background_de <= FRAME_NEAR_DE
    cand &= ~tint
    # the extension below must not grow back into the tint either (opening keeps the blob's
    # outline but cuts off thin attachments such as the frame itself)
    tint = np.asarray(cv2.dilate(tint.astype(np.uint8), _K3, iterations=d // 2)) > 0
    ridge = _thin_line_response(
        light,
        cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (max(3, int(round(RIM_LINE_IOD * iod)) | 1),) * 2
        ),
    )
    ridge[~allowed] = 0.0
    rims = (_track_rims(glasses, ridge, iod) | _track_bridge(light, pts, iod)) & allowed
    beyond = (background_de > FRAME_LINE_DE) | ((skin_like < FRAME_EXT_SKIN) & inside)
    reach = max(1, int(round(FRAME_REACH_IOD * iod)))
    return _reconstruct(cand | rims, cand | rims | (beyond & allowed & ~tint), reach)


def _membrane_fill(img: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """Laplace (membrane) interpolation of ``hole`` from its boundary.

    Push-pull initialisation (coarse-to-fine normalized averages), then Jacobi iterations
    on the hole's bounding box; thin holes converge in few iterations.
    """
    out = img.astype(np.float32).copy()
    known = (~hole).astype(np.float32)
    levels: list[tuple[np.ndarray, np.ndarray]] = []
    im: np.ndarray = out * known[..., None]
    w: np.ndarray = known
    while min(w.shape) > 8:
        levels.append((im, w))
        im, w = np.asarray(cv2.pyrDown(im)), np.asarray(cv2.pyrDown(w))
    est = im / np.maximum(w, 1e-6)[..., None]
    for im_l, w_l in reversed(levels):
        up = cv2.resize(est, (w_l.shape[1], w_l.shape[0]), interpolation=cv2.INTER_LINEAR)
        weight = np.clip(w_l * 4.0, 0.0, 1.0)[..., None]
        est = (im_l / np.maximum(w_l, 1e-6)[..., None]) * weight + up * (1.0 - weight)
    out[hole] = est[hole]
    ys, xs = np.nonzero(hole)
    y0, y1 = max(int(ys.min()) - 1, 0), min(int(ys.max()) + 2, hole.shape[0])
    x0, x1 = max(int(xs.min()) - 1, 0), min(int(xs.max()) + 2, hole.shape[1])
    box, box_hole = out[y0:y1, x0:x1], hole[y0:y1, x0:x1]
    width = float(np.max(cv2.distanceTransform(box_hole.astype(np.uint8), cv2.DIST_L2, 3)))
    kernel = np.array([[0, 0.25, 0], [0.25, 0, 0.25], [0, 0.25, 0]], np.float32)
    for _ in range(int(min(400, 20 + 6 * width * width))):
        smoothed = cv2.filter2D(box, -1, kernel, borderType=cv2.BORDER_REPLICATE)
        box[box_hole] = smoothed[box_hole]
    return out


def _skin_grain(img: np.ndarray, hole: np.ndarray, shift: int) -> np.ndarray:
    """High-frequency skin texture for the hole, averaged from known pixels ``shift`` px away."""
    f = img.astype(np.float32)
    detail = f - cv2.GaussianBlur(f, (0, 0), 1.5)
    known = (~hole).astype(np.float32)
    acc = np.zeros_like(f)
    weight = np.zeros(hole.shape, np.float32)
    size = (hole.shape[1], hole.shape[0])
    for dx, dy in ((shift, 0), (-shift, 0), (0, shift), (0, -shift)):
        m = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
        acc += cv2.warpAffine(detail * known[..., None], m, size, borderMode=cv2.BORDER_REFLECT)
        weight += cv2.warpAffine(known, m, size, borderMode=cv2.BORDER_REFLECT)
    return np.asarray(acc / np.maximum(weight, 1e-6)[..., None])


@dataclass
class SourcePrep:
    crop: np.ndarray  # cleaned 224 px ArcFace-aligned crop (RGB uint8)
    occluded_fraction: float
    filled_fraction: float  # share of the face that was filled (0 without fill)
    contour_reliability: float  # share of jaw-contour points not covered by occluders
    warnings: list[str] = field(default_factory=list)
    classes: dict[str, float] = field(default_factory=dict)
    # 112 px ArcFace crop for the identity encoder: the standard alignment with only the
    # filled pixels replaced, so untouched pixels encode exactly as without cleanup
    encoder_crop: np.ndarray | None = None

    @property
    def modified(self) -> bool:
        """True when pixels were filled (otherwise the standard 112 px encoding is used)."""
        return self.filled_fraction > 0

    def embedding_crop(self) -> np.ndarray:
        if self.encoder_crop is not None:
            return self.encoder_crop
        return np.asarray(cv2.resize(self.crop, (112, 112), interpolation=cv2.INTER_AREA))


def _labels(parser: FaceParser, crop: np.ndarray) -> np.ndarray:
    lab = parser.labels(crop).astype(np.uint8)
    return np.asarray(cv2.resize(lab, (CROP, CROP), interpolation=cv2.INTER_NEAREST))


def clean_source(
    image_rgb: np.ndarray,
    face: DetectedFace,
    points106: np.ndarray,
    parser: FaceParser,
    *,
    fill: bool = True,
) -> SourcePrep:
    """Find source occluders; with ``fill`` also replace them (see the module docstring)."""
    aligned = align_face(image_rgb, face.landmarks, arcface_template(112) * 2.0, CROP)
    crop = aligned.crop
    pts = apply_affine(aligned.forward, points106)
    labels = _labels(parser, crop)
    hull = np.zeros((CROP, CROP), np.uint8)
    cv2.fillConvexPoly(hull, face_polygon(pts), 1)
    inside = hull > 0
    brow_top = float(pts[EYEBROWS_106][:, 1].min())
    iod = float(np.linalg.norm(pts[38] - pts[88]))
    below_brows = np.zeros((CROP, CROP), bool)
    below_brows[int(max(0.0, brow_top - 0.1 * iod)) :, :] = True
    eyes = _eye_regions(pts, iod)
    features = np.isin(labels, FEATURE_CLASSES)
    skin = np.isin(labels, (1, 10)) & inside
    lab = _lab(crop)
    light = lab[..., 0]
    warnings: list[str] = []

    glasses = labels == GLASSES
    rim = max(2, int(round(FRAME_WIDTH_IOD * iod)))
    core = np.asarray(cv2.erode(glasses.astype(np.uint8), _K3, iterations=rim)) > 0
    background_de = np.zeros((CROP, CROP), np.float32)
    if glasses.any():
        # a median filter wider than a rim removes thin lines but keeps edges
        background = _lab(cv2.medianBlur(crop, 2 * rim + 1))
        background_de = np.sqrt(((lab - background) ** 2).sum(axis=-1))
    # sunglasses: the lens interior (without frame lines and eyes) is much darker than skin
    lens = core & ~eyes & (background_de <= FRAME_LINE_DE)
    dark_lenses = bool(
        lens.sum() > 20
        and skin.sum() > 50
        and float(np.median(light[lens])) < DARK_LENS_RATIO * float(np.median(light[skin]))
    )
    all_occluders = np.isin(labels, OCCLUDER_CLASSES) & below_brows & inside
    # hair/objects are only removed from the face interior: at the outline they are cut away
    # by the target mask anyway, and filling there only adds noise to the identity
    margin = max(1, int(round(INTERIOR_MARGIN_IOD * iod)))
    interior = np.asarray(cv2.erode(hull, _K3, iterations=margin)) > 0
    occluders = all_occluders & interior
    model = SkinModel.fit(crop, (skin & ~all_occluders & ~glasses & ~eyes).astype(np.uint8))
    skin_like = model.likelihood(crop) if model is not None else skin.astype(np.float32)
    frames = np.zeros_like(glasses)
    if glasses.any() and not dark_lenses:
        # sunglasses stay as they are: removing only their frames leaves blotches and the
        # eyes behind them cannot be recovered; the user is warned instead
        frames = _glasses_frames(
            light, glasses, background_de, skin_like, eyes, features, inside, pts, iod
        )
    hair = (labels == HAIR) & below_brows & interior
    strands = np.zeros_like(hair)
    if hair.any():
        # thin strands the parser misses: thin dark non-skin lines connected to labelled hair
        size = max(3, int(round(STRAND_WIDTH_IOD * iod)) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        blackhat = cv2.morphologyEx(light, cv2.MORPH_BLACKHAT, kernel)
        candidates = (
            (blackhat > STRAND_CONTRAST)
            & (skin_like < STRAND_SKIN_MAX)
            & below_brows
            & interior
            & ~features
            & ~eyes
        )
        steps = max(1, int(round(STRAND_REACH_IOD * iod)))
        strands = _reconstruct(hair, candidates | hair, steps) & ~hair
    hair_frac = float((hair | strands).sum()) / max(int(inside.sum()), 1)
    if hair_frac > MAX_HAIR_FILL:
        # hair across much of the face: a fill would invent skin over a large area and move
        # the identity more than the hair does; keep the source as it is and warn instead
        warnings.append("source_face_hair_occluded")
        occluders &= labels != HAIR
        strands = np.zeros_like(strands)
    grown = np.asarray(cv2.dilate((occluders | strands).astype(np.uint8), _K3, iterations=GROW_PX))
    grown_frames = np.asarray(cv2.dilate(frames.astype(np.uint8), _K3, iterations=FRAME_GROW_PX))
    # eyes are never filled (they cannot be recovered by inpainting)
    occ = ((grown > 0) | (grown_frames > 0)) & inside & ~eyes
    # clear lenses are labelled as glasses over the eyes too, so only dark lenses and
    # hair/hats/objects count as hiding the eyes
    hidden_eyes = np.isin(labels, OCCLUDER_CLASSES) & eyes
    if dark_lenses or float(hidden_eyes.sum()) > EYE_HIDDEN_FRACTION * max(int(eyes.sum()), 1):
        warnings.append("source_eyes_occluded")

    face_px = max(int(inside.sum()), 1)
    occ_frac = float(occ.sum()) / face_px
    classes = {
        "glasses": round(float((glasses & inside).sum()) / face_px, 4),
        "hair_below_brows": round(hair_frac, 4),
        "hat": round(float(((labels == 18) & inside).sum()) / face_px, 4),
        "objects": round(
            float((np.isin(labels, (0, 16)) & below_brows & inside).sum()) / face_px, 4
        ),
    }
    contour = np.clip(np.round(pts[JAW_CONTOUR_106]).astype(int), 0, CROP - 1)
    outline_occ = np.asarray(cv2.dilate(all_occluders.astype(np.uint8), _K3, iterations=GROW_PX))
    reliability = 1.0 - float(outline_occ[contour[:, 1], contour[:, 0]].mean())
    if occ_frac < MIN_FILL_FRACTION:
        return SourcePrep(crop, 0.0, 0.0, reliability, warnings, classes)
    if occ_frac > MAX_FILL_FRACTION:
        warnings.append("source_face_heavily_occluded")
        return SourcePrep(crop, occ_frac, 0.0, reliability, warnings, classes)
    if not fill:
        return SourcePrep(crop, occ_frac, 0.0, reliability, warnings, classes)

    # membrane interpolation from the hole boundary (brows, creases and shading continue
    # through the hole) plus skin grain from around the hole
    # known occluder pixels that are not filled (outline margin, frame parts in the eye guard)
    # are no boundary values: they are solved with the hole but not written back
    near = np.asarray(cv2.dilate(occ.astype(np.uint8), _K3, iterations=UNRELIABLE_REACH_PX)) > 0
    unreliable = (all_occluders | strands | (grown_frames > 0)) & ~eyes & near
    solve = occ | unreliable
    filled = _membrane_fill(crop, solve)
    shift = max(3, int(round(TEXTURE_SHIFT_IOD * iod)))
    filled[occ] += TEXTURE_GAIN * _skin_grain(crop, solve, shift)[occ]
    # feather the filled region into the original crop
    alpha = cv2.GaussianBlur(occ.astype(np.float32), (0, 0), FEATHER_SIGMA)
    alpha[eyes] = 0.0  # the feather must not leak into the protected eyes either
    alpha = alpha[..., None]
    out = np.clip(filled * alpha + crop.astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)
    base = align_face(image_rgb, face.landmarks, arcface_template(112), 112).crop
    a112 = cv2.resize(alpha[..., 0], (112, 112), interpolation=cv2.INTER_AREA)[..., None]
    o112 = cv2.resize(out, (112, 112), interpolation=cv2.INTER_AREA).astype(np.float32)
    enc = np.clip(o112 * a112 + base.astype(np.float32) * (1.0 - a112), 0, 255).astype(np.uint8)
    return SourcePrep(out, occ_frac, occ_frac, reliability, warnings, classes, enc)
