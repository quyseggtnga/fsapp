"""Edited-content provenance labels embedded in output files.

Plain metadata can be stripped or edited; it is a disclosure label, not tamper-proof
evidence.
"""

from __future__ import annotations

from typing import Any

from PIL import Image, PngImagePlugin

from localfaceswap._version import __version__

EDITED_LABEL = "Synthetic/edited image: face swapped with localfaceswap"
SOFTWARE_LABEL = f"localfaceswap {__version__}"

_EXIF_IMAGE_DESCRIPTION = 0x010E
_EXIF_SOFTWARE = 0x0131


def provenance_save_kwargs(fmt: str) -> dict[str, Any]:
    """Pillow ``save`` kwargs that embed the provenance label for ``fmt``."""
    if fmt == "PNG":
        info = PngImagePlugin.PngInfo()
        info.add_text("Software", SOFTWARE_LABEL)
        info.add_text("Description", EDITED_LABEL)
        info.add_text("localfaceswap:edited", "true")
        return {"pnginfo": info}
    if fmt == "JPEG":
        exif = Image.Exif()
        exif[_EXIF_IMAGE_DESCRIPTION] = EDITED_LABEL
        exif[_EXIF_SOFTWARE] = SOFTWARE_LABEL
        return {"exif": exif.tobytes()}
    return {}


def read_provenance(image: Image.Image) -> dict[str, str]:
    """Read provenance labels back from an opened image (used by tests/inspection)."""
    labels: dict[str, str] = {}
    text = getattr(image, "text", None)
    if isinstance(text, dict):
        labels.update({str(k): str(v) for k, v in text.items()})
    exif = image.getexif()
    if _EXIF_IMAGE_DESCRIPTION in exif:
        labels["Description"] = str(exif[_EXIF_IMAGE_DESCRIPTION])
    if _EXIF_SOFTWARE in exif:
        labels["Software"] = str(exif[_EXIF_SOFTWARE])
    return labels
