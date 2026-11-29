"""SCRFD decoding and InSwapper adapter contract, tested without real weights."""

import numpy as np
import pytest

from localfaceswap.analysis.detection import (
    STRIDES,
    ScrfdDetector,
    anchor_centers,
    decode_outputs,
    letterbox,
    nms,
)
from localfaceswap.backends.inswapper import InSwapperBackend
from localfaceswap.exceptions import InferenceError, ModelLoadError
from localfaceswap.runtime.onnx import TensorSpec


def test_letterbox_preserves_aspect():
    img = np.zeros((200, 400, 3), np.uint8)
    canvas, scale = letterbox(img, 320)
    assert canvas.shape == (320, 320, 3) and scale == pytest.approx(0.8)


def test_anchor_centers_layout():
    centers = anchor_centers(64, 32)
    assert centers.shape == (8, 2)
    assert np.allclose(centers[:4], [[0, 0], [0, 0], [32, 0], [32, 0]])


def test_decode_single_face():
    size = 64
    outputs = []
    for stride in STRIDES:
        n = (size // stride) ** 2 * 2
        outputs.append(np.zeros((n, 1), np.float32))
    for stride in STRIDES:
        n = (size // stride) ** 2 * 2
        outputs.append(np.zeros((n, 4), np.float32))
    for stride in STRIDES:
        n = (size // stride) ** 2 * 2
        outputs.append(np.zeros((n, 10), np.float32))
    # one positive anchor at stride 32, location (1,1) -> center (32, 32), anchor index 6
    outputs[2][6, 0] = 0.95
    outputs[5][6] = [0.5, 0.5, 0.5, 0.5]  # distances * stride = 16 px each side
    outputs[8][6] = np.tile([0.1, -0.1], 5)
    boxes, scores, kps = decode_outputs(outputs, size, 0.5)
    assert scores.tolist() == pytest.approx([0.95])
    assert boxes[0].tolist() == pytest.approx([16, 16, 48, 48])
    assert kps[0, 0].tolist() == pytest.approx([35.2, 28.8])


def test_nms_suppresses_overlap():
    dets = np.array([[0, 0, 10, 10, 0.9], [1, 1, 11, 11, 0.8], [50, 50, 60, 60, 0.7]], np.float32)
    assert nms(dets, 0.4) == [0, 2]


class FakeSession:
    def __init__(self, inputs, outputs, model_id="fake"):
        self.inputs = [TensorSpec(n, s, "tensor(float)") for n, s in inputs]
        self.outputs = [TensorSpec(n, s, "tensor(float)") for n, s in outputs]
        self.model_id = model_id

    @property
    def input_names(self):
        return [i.name for i in self.inputs]


def test_detector_contract_check():
    with pytest.raises(ModelLoadError):
        ScrfdDetector(
            FakeSession([("x", (1, 3, None, None))], [("o", (1,))]),
            input_sizes=(320,),
            threshold=0.5,
            nms_threshold=0.4,
        )


def make_backend():
    backend = InSwapperBackend(None, "inswapper_128", ["CPUExecutionProvider"])  # type: ignore[arg-type]
    backend._emap = np.eye(512, dtype=np.float32) * 2.0
    return backend


def test_inswapper_identity_and_input_contract():
    backend = make_backend()
    emb = np.zeros(512, np.float32)
    emb[3] = 1.0
    latent = backend.prepare_identity(emb)
    assert latent.shape == (1, 512) and np.linalg.norm(latent) == pytest.approx(1.0)
    feeds = backend.prepare_input(latent, np.full((128, 128, 3), 255, np.uint8))
    assert feeds["target"].shape == (1, 3, 128, 128) and feeds["target"].max() == pytest.approx(1.0)
    assert feeds["source"].dtype == np.float32
    with pytest.raises(InferenceError):
        backend.prepare_input(latent, np.zeros((112, 112, 3), np.uint8))
    with pytest.raises(InferenceError):
        backend.prepare_identity(np.zeros(128, np.float32))


def test_inswapper_decode_output_clips():
    out = np.full((1, 3, 128, 128), 2.0, np.float32)
    out[0, 0, 0, 0] = -1.0
    rgb = InSwapperBackend.decode_output(out)
    assert rgb.shape == (128, 128, 3) and rgb.dtype == np.uint8
    assert rgb[0, 0, 0] == 0 and rgb[1, 1, 1] == 255
    with pytest.raises(InferenceError):
        InSwapperBackend.decode_output(np.zeros((1, 3, 64, 64), np.float32))


class ScaleAwareSession(FakeSession):
    """Returns one face per configured letterbox size (same face in original coords)."""

    def __init__(self, faces_by_size):
        super().__init__(
            [("input.1", (1, 3, None, None))], [(f"o{i}", (None, 1)) for i in range(9)]
        )
        self.faces_by_size = faces_by_size
        self.calls = []

    def run(self, feeds):
        size = feeds["input.1"].shape[-1]
        self.calls.append(size)
        outs = []
        for width in (1, 4, 10):
            for stride in STRIDES:
                outs.append(np.zeros(((size // stride) ** 2 * 2, width), np.float32))
        spec = self.faces_by_size.get(size)
        if spec is not None:
            anchor, dist, score = spec  # stride-32 anchor index, box distance (in strides)
            outs[2][anchor, 0] = score
            outs[5][anchor] = [dist] * 4
            offsets = np.array([[-8, -5], [8, -5], [0, 0], [-6, 8], [6, 8]], np.float32)
            outs[8][anchor] = (offsets * (size / 64) / 32).reshape(-1)
        return outs


def test_multiscale_merges_and_keeps_single_scale_hits():
    img = np.zeros((64, 64, 3), np.uint8)
    # size 64: center (32,32), d=0.5 -> box 16..48; size 128: center (64,64), d=1 -> /2 = 16..48
    both = ScaleAwareSession({64: (6, 0.5, 0.9), 128: (20, 1.0, 0.8)})
    det = ScrfdDetector(both, input_sizes=(64, 128), threshold=0.5, nms_threshold=0.4)
    faces = det.detect(img)
    assert both.calls == [64, 128]
    assert len(faces) == 1 and faces[0].confidence == pytest.approx(0.9)
    assert faces[0].bbox == (16, 16, 48, 48)
    only_large = ScaleAwareSession({128: (20, 1.0, 0.8)})
    det = ScrfdDetector(only_large, input_sizes=(64, 128), threshold=0.5, nms_threshold=0.4)
    assert [f.bbox for f in det.detect(img)] == [(16, 16, 48, 48)]


def test_fallback_threshold_only_used_when_no_confident_face():
    img = np.zeros((64, 64, 3), np.uint8)
    weak = ScaleAwareSession({128: (20, 1.0, 0.4)})  # occluded face: low score
    strict = ScrfdDetector(weak, input_sizes=(64, 128), threshold=0.5, nms_threshold=0.4)
    assert strict.detect(img) == []
    fallback = ScrfdDetector(
        weak, input_sizes=(64, 128), threshold=0.5, nms_threshold=0.4, fallback_threshold=0.3
    )
    faces = fallback.detect(img)
    assert len(faces) == 1 and faces[0].confidence == pytest.approx(0.4)
    # a confident face elsewhere wins: the weak candidate is not returned with it
    mixed = ScaleAwareSession({64: (6, 0.5, 0.9), 128: (30, 1.0, 0.4)})
    det = ScrfdDetector(
        mixed, input_sizes=(64, 128), threshold=0.5, nms_threshold=0.4, fallback_threshold=0.3
    )
    assert [round(f.confidence, 2) for f in det.detect(img)] == [0.9]
    with pytest.raises(ModelLoadError):
        ScrfdDetector(
            weak, input_sizes=(64,), threshold=0.5, nms_threshold=0.4, fallback_threshold=0.5
        )
