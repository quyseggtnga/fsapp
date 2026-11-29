import pytest

from localfaceswap.core.benchmark import _samples_csv, latency_stats, read_dataset
from localfaceswap.exceptions import ConfigError


def test_read_dataset(tmp_path):
    csv_path = tmp_path / "d.csv"
    csv_path.write_text(
        "pair_id,source,target,category,source_face_index,target_face_index\n"
        "001,img/s.jpg,img/t.jpg,frontal,0,\n",
        encoding="utf-8",
    )
    (pair,) = read_dataset(csv_path)
    assert pair.pair_id == "001" and pair.category == "frontal"
    assert pair.source == (tmp_path / "img" / "s.jpg").resolve()
    assert pair.source_face_index == 0 and pair.target_face_index is None


def test_read_dataset_validation(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("pair_id,source\n1,a\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="missing columns"):
        read_dataset(bad)
    empty = tmp_path / "empty.csv"
    empty.write_text("pair_id,source,target\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="no rows"):
        read_dataset(empty)
    with pytest.raises(ConfigError):
        read_dataset(tmp_path / "missing.csv")


def test_latency_stats():
    stats = latency_stats([10.0, 20.0, 30.0, 40.0])
    assert stats["mean"] == 25.0 and stats["p50"] == 25.0 and stats["max"] == 40.0
    assert latency_stats([])["p95"] is None


def test_samples_csv():
    text = _samples_csv(
        [
            {
                "pair_id": "1",
                "category": "c",
                "run": "r0",
                "success": True,
                "total_ms": 5.0,
                "stages_ms": {"a": 1.0},
            },
            {
                "pair_id": "2",
                "category": "c",
                "run": "r0",
                "success": False,
                "error_code": "face_not_found",
            },
        ]
    )
    lines = text.strip().splitlines()
    assert lines[0].endswith("a_ms") and "face_not_found" in lines[2]
