# Model assets

Weights are **not** stored in Git and are **never downloaded automatically** (not on
import, CLI startup or inference). Install them manually into the cache directory
(default `.cache/models`, override with `LOCALFACESWAP_CACHE_DIR` or `models.cache_dir`).

`manifest.yaml` is the single source of truth for model IDs, SHA-256 checksums,
input contracts and license metadata. Loading fails closed on a missing file, a
checksum mismatch or a license gate violation.

## Required files (InSwapper research baseline)

| model_id | file in cache | license status | source |
|---|---|---|---|
| `scrfd_10g_bnkps` | `buffalo_l/det_10g.onnx` | VERIFIED_NON_COMMERCIAL | InsightFace release v0.7 `buffalo_l.zip` |
| `arcface_w600k_r50` | `buffalo_l/w600k_r50.onnx` | VERIFIED_NON_COMMERCIAL | InsightFace release v0.7 `buffalo_l.zip` |
| `landmark_2d106` | `buffalo_l/2d106det.onnx` | VERIFIED_NON_COMMERCIAL | InsightFace release v0.7 `buffalo_l.zip` (needed for `mask_mode: landmark` / `mouth_mask`) |
| `bisenet_resnet_18` | `facefusion/bisenet_resnet_18.onnx` | VERIFIED_NON_COMMERCIAL | FaceFusion assets `models-3.1.0` (needed for `occlusion_mask`) |
| `glasses_basis_w600k_r50` | `derived/glasses_basis_w600k_r50.npz` | VERIFIED_NON_COMMERCIAL | generated locally by `python scripts/build_glasses_basis.py` (needed for `glasses_correction`; derived from ArcFace + FFHQ, not downloaded) |
| `inswapper_128` | `inswapper_128.onnx` | RESTRICTED | third-party mirror (official download withdrawn) |

All are **non-commercial research only**. Read `docs/licenses/` before use. Optional
models are loaded only when the configuration enables the feature that needs them.
Commercial use (`license_usage: commercial`) is rejected by the license gate.

## Explicit download (recommended, e.g. on Colab)

```bash
faceswap models download --accept-license research            # models the profile needs
faceswap models download --accept-license research --all      # every downloadable model
faceswap models download --accept-license research --model inswapper_128
```

Each file is streamed to a temporary file and moved into the cache only after its SHA-256
matches the manifest; `buffalo_l.zip` is verified against `source_archive_sha256` before
the three members are extracted, then deleted (`--keep-archives` keeps it). Files already
present with a valid checksum are skipped. The cache directory comes from the config
(`models.cache_dir`, default `.cache/models`, or `LOCALFACESWAP_CACHE_DIR`). The derived
`glasses_basis_w600k_r50` is reported as `not_downloadable`: build it with
`scripts/build_glasses_basis.py` or copy your own build into `derived/`.

## Manual installation

```bash
mkdir -p .cache/downloads .cache/models/buffalo_l
curl -L -o .cache/downloads/buffalo_l.zip \
  https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip
curl -L -o .cache/models/inswapper_128.onnx \
  https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx
# extract only the used models into .cache/models/buffalo_l/
python -c "import zipfile;z=zipfile.ZipFile('.cache/downloads/buffalo_l.zip');[open('.cache/models/buffalo_l/'+n,'wb').write(z.read(n)) for n in ('det_10g.onnx','w600k_r50.onnx','2d106det.onnx')]"
mkdir -p .cache/models/facefusion
curl -L -o .cache/models/facefusion/bisenet_resnet_18.onnx \
  https://github.com/facefusion/facefusion-assets/releases/download/models-3.1.0/bisenet_resnet_18.onnx
faceswap models verify
```

Expected SHA-256 values are listed in `manifest.yaml`; `faceswap models verify`
checks them.
