"""Run the benchmark harness (same as `faceswap benchmark`).

Usage: python scripts/benchmark.py DATASET_CSV OUTPUT_JSON [CONFIG_YAML]
"""

from __future__ import annotations

import sys
from pathlib import Path

from localfaceswap.config import load_config
from localfaceswap.core.benchmark import run_benchmark, write_report


def main() -> int:
    if len(sys.argv) not in (3, 4):
        print(__doc__)
        return 2
    config = load_config(sys.argv[3] if len(sys.argv) == 4 else None)
    report = run_benchmark(Path(sys.argv[1]), config)
    json_path, csv_path = write_report(report, Path(sys.argv[2]))
    print(json_path, csv_path, report["latency_ms"], report["success_rate"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
