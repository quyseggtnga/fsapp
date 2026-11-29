"""Explicit, checksum-verified model download into the cache directory.

Nothing here runs on import, CLI startup or inference: it is only called by
``faceswap models download`` (an explicit user action that also requires accepting the
model licenses). Every file is verified against the manifest SHA-256 before it is moved
into place; archives (``source`` URL with a ``#member`` fragment) are verified against
``source_archive_sha256`` before a member is extracted. Fails closed.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import urllib.request
import zipfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Protocol
from urllib.parse import urldefrag, urlparse

from localfaceswap.exceptions import ModelIntegrityError, ModelLoadError
from localfaceswap.runtime.cache import resolve_model_file, sha256_file

_CHUNK = 4 * 1024 * 1024
MAX_DOWNLOAD_BYTES = 2 * 1024**3  # largest manifest asset is ~0.6 GB
DOWNLOAD_TIMEOUT_S = 60.0
DOWNLOADS_SUBDIR = ".downloads"
USER_AGENT = "localfaceswap-model-fetch"


class DownloadableEntry(Protocol):
    @property
    def model_id(self) -> str: ...
    @property
    def source(self) -> str: ...
    @property
    def source_archive_sha256(self) -> str | None: ...
    @property
    def sha256(self) -> str: ...
    @property
    def file_path(self) -> str: ...


Opener = Callable[[str, float], BinaryIO]


@dataclass(frozen=True)
class DownloadResult:
    model_id: str
    status: str  # "present" | "downloaded" | "not_downloadable"
    path: Path
    detail: str = ""


def is_downloadable(source: str) -> bool:
    return urlparse(urldefrag(source).url).scheme == "https"


def _default_opener(url: str, timeout: float) -> BinaryIO:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    response: BinaryIO = urllib.request.urlopen(request, timeout=timeout)  # noqa: S310
    return response


def _fetch(url: str, dest: Path, expected_sha256: str, *, opener: Opener, max_bytes: int) -> None:
    """Stream ``url`` to ``dest`` (atomic) and verify its SHA-256; nothing is left on failure."""
    if urlparse(url).scheme != "https":
        raise ModelLoadError(f"refusing non-https model source: {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=dest.name + ".", suffix=".part", dir=dest.parent)
    tmp = Path(tmp_name)
    digest = hashlib.sha256()
    size = 0
    try:
        try:
            with opener(url, DOWNLOAD_TIMEOUT_S) as response, os.fdopen(fd, "wb") as out:
                while chunk := response.read(_CHUNK):
                    size += len(chunk)
                    if size > max_bytes:
                        raise ModelLoadError(f"download exceeds {max_bytes} bytes: {url}")
                    digest.update(chunk)
                    out.write(chunk)
        except ModelLoadError:
            raise
        except Exception as exc:  # urllib raises URLError/HTTPError/OSError/timeouts
            raise ModelLoadError(f"download failed for {url}: {exc}") from exc
        actual = digest.hexdigest()
        if actual.lower() != expected_sha256.lower():
            raise ModelIntegrityError(
                f"downloaded file checksum mismatch for {url}: expected "
                f"{expected_sha256[:12]}..., got {actual[:12]}..."
            )
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def _extract_member(archive: Path, member: str, dest: Path, expected_sha256: str) -> None:
    """Copy one archive member to ``dest`` (atomic) after verifying its SHA-256."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=dest.name + ".", suffix=".part", dir=dest.parent)
    tmp = Path(tmp_name)
    try:
        with zipfile.ZipFile(archive) as zf, os.fdopen(fd, "wb") as out:
            try:
                info = zf.getinfo(member)
            except KeyError:
                raise ModelLoadError(f"archive '{archive.name}' has no member '{member}'") from None
            if info.file_size > MAX_DOWNLOAD_BYTES:
                raise ModelLoadError(f"archive member '{member}' is too large")
            with zf.open(info) as src:
                shutil.copyfileobj(src, out, _CHUNK)
        actual = sha256_file(tmp)
        if actual.lower() != expected_sha256.lower():
            raise ModelIntegrityError(
                f"archive member '{member}' checksum mismatch: expected "
                f"{expected_sha256[:12]}..., got {actual[:12]}..."
            )
        os.replace(tmp, dest)
    except zipfile.BadZipFile as exc:
        raise ModelLoadError(f"invalid archive '{archive.name}': {exc}") from exc
    finally:
        tmp.unlink(missing_ok=True)


def download_models(
    entries: Iterable[DownloadableEntry],
    cache_dir: Path,
    *,
    opener: Opener | None = None,
    max_bytes: int = MAX_DOWNLOAD_BYTES,
    keep_archives: bool = False,
    on_start: Callable[[str], None] | None = None,
) -> list[DownloadResult]:
    """Download the given manifest entries into ``cache_dir`` (already-valid files are kept).

    Shared archives are downloaded once; they are deleted afterwards unless
    ``keep_archives``. Raises on the first failure (fail closed); files already completed
    stay in the cache because each one was verified before being moved into place.
    """
    open_url = opener or _default_opener
    downloads = cache_dir / DOWNLOADS_SUBDIR
    archives: dict[str, Path] = {}
    results: list[DownloadResult] = []
    try:
        for entry in entries:
            target = resolve_model_file(cache_dir, entry.file_path)
            if target.is_file() and sha256_file(target).lower() == entry.sha256.lower():
                results.append(DownloadResult(entry.model_id, "present", target))
                continue
            if not is_downloadable(entry.source):
                results.append(
                    DownloadResult(entry.model_id, "not_downloadable", target, entry.source)
                )
                continue
            if on_start is not None:
                on_start(entry.model_id)
            url, member = urldefrag(entry.source)
            if not member:
                _fetch(url, target, entry.sha256, opener=open_url, max_bytes=max_bytes)
            else:
                if not entry.source_archive_sha256:
                    raise ModelLoadError(
                        f"model '{entry.model_id}' comes from an archive without "
                        "source_archive_sha256 in the manifest (refusing unverified archive)"
                    )
                archive = archives.get(url)
                if archive is None:
                    name = Path(urlparse(url).path).name or "archive.zip"
                    archive = resolve_model_file(cache_dir, f"{DOWNLOADS_SUBDIR}/{name}")
                    if not (
                        archive.is_file()
                        and sha256_file(archive).lower() == entry.source_archive_sha256.lower()
                    ):
                        _fetch(
                            url,
                            archive,
                            entry.source_archive_sha256,
                            opener=open_url,
                            max_bytes=max_bytes,
                        )
                    archives[url] = archive
                _extract_member(archive, member, target, entry.sha256)
            results.append(DownloadResult(entry.model_id, "downloaded", target))
    finally:
        if not keep_archives:
            for archive in archives.values():
                archive.unlink(missing_ok=True)
            if downloads.is_dir() and not any(downloads.iterdir()):
                downloads.rmdir()
    return results
