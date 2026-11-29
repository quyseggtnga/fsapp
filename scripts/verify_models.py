"""Verify model checksums and license gate (same logic as `faceswap models verify`)."""

from __future__ import annotations

import sys

from localfaceswap.config import load_config
from localfaceswap.core.registry import ModelRegistry


def main() -> int:
    cfg = load_config()
    registry = ModelRegistry(cfg.manifest_path, cfg.cache_dir, cfg.license_usage)
    code = 0
    for entry in registry.entries():
        report = registry.verify(entry.model_id)
        ok = report.present and report.checksum_ok and report.license_ok
        status = "OK  " if ok else "FAIL"
        print(f"{status} {report.model_id:<20} {report.license_status:<24} {report.message}")
        code = code or (0 if ok else (10 if not report.license_ok else 6))
    return code


if __name__ == "__main__":
    sys.exit(main())
