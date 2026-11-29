"""CPU video integration test with real models (skipped without models/images/PyAV)."""

from __future__ import annotations

import numpy as np
import pytest

from localfaceswap import FaceSwapper
from localfaceswap.config import SwapConfig, VideoConfig
from localfaceswap.exceptions import OutputWriteError
from tests.conftest import MANIFEST, _real_cache_dir, real_models_present

pytest.importorskip("av")
pytestmark = [pytest.mark.models, pytest.mark.faces]


@pytest.fixture(scope="module")
def engine():
    if not real_models_present():
        pytest.skip("model assets not installed")
    cfg = SwapConfig(manifest_path=str(MANIFEST), cache_dir=str(_real_cache_dir()))
    with FaceSwapper(cfg) as eng:
        yield eng


def test_video_swap_preserves_frames_timing_and_audio(engine, face_images, tmp_path):
    from localfaceswap.video.decoder import iter_frames, probe_video
    from tests.video_utils import Placement, Scene, render_frames, write_video

    target = face_images["target"]
    scenes = [
        Scene(12, [Placement(target, (300, 340), (200, 260), 60)]),
        Scene(12, [], background=(160, 40, 40)),  # scene cut to a frame without faces
    ]
    frames = render_frames(scenes, 640, 480)
    src = tmp_path / "in.mp4"
    times = write_video(src, frames, fps=12, audio_seconds=len(frames) / 12)
    out = tmp_path / "out.mp4"
    result = engine.swap_video(
        face_images["source"], src, out, video_config=VideoConfig(detection_interval=4)
    )
    meta = result.metadata
    assert result.frames == 24 and result.swapped_frames == 12
    assert meta["events"].get("scene_cut") == 1
    assert meta["output_checks"]["frames_written"] == 24
    info = probe_video(out, max_frame_pixels=10**7)
    assert info.audio_streams == 1 and (info.width, info.height) == (640, 480)
    decoded = list(iter_frames(out))
    assert np.allclose(sorted(f.time_s for f in decoded), sorted(times), atol=1e-3)
    # frames without a face are unchanged apart from re-encoding loss
    diff = np.abs(decoded[20].rgb.astype(int) - frames[20].astype(int)).mean()
    assert diff < 3.0
    # swapped frames differ inside the face area
    assert np.abs(decoded[3].rgb.astype(int) - frames[3].astype(int)).mean() > diff
    assert not list(tmp_path.glob(".lfs-tmp-*")), "temporary files must be cleaned up"
    with pytest.raises(OutputWriteError):
        engine.swap_video(face_images["source"], src, out, overwrite=False)  # exists


def test_concurrent_swap_workers_give_the_same_video(engine, face_images, tmp_path):
    """workers > 1 overlaps swap_face calls; the output must equal the sequential run
    (colour EMA in frame order, reset at the scene cut, frames encoded in order)."""
    from localfaceswap.video.decoder import iter_frames
    from tests.video_utils import Placement, Scene, render_frames, write_video

    target = face_images["target"]
    scenes = [
        Scene(10, [Placement(target, (300, 340), (200, 260), 60)]),
        Scene(3, [], background=(160, 40, 40)),  # cut to frames without a face
        Scene(9, [Placement(target, (280, 260), (100, 60), 80)], background=(30, 120, 60)),
    ]
    frames = render_frames(scenes, 640, 480)
    src = tmp_path / "in.mp4"
    write_video(src, frames, fps=12, audio_seconds=len(frames) / 12)
    outputs = {}
    for workers in (1, 3):
        out = tmp_path / f"out_{workers}.mp4"
        result = engine.swap_video(
            face_images["source"], src, out,
            video_config=VideoConfig(detection_interval=4, workers=workers),
        )  # fmt: skip
        assert result.frames == 22 and result.swapped_frames == 19
        assert result.metadata["video_config"]["workers"] == workers
        outputs[workers] = [f.rgb for f in iter_frames(out)]
    assert len(outputs[1]) == len(outputs[3]) == 22
    for a, b in zip(outputs[1], outputs[3], strict=True):
        assert np.array_equal(a, b)
