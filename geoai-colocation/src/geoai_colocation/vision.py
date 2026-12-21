"""Model wrappers: imagery source, SAM 2 segmenter, SkyCLIP auditor.

Heavy imports (torch, sam2, open_clip, rasterio) are lazy so the rest of the package
imports on a CPU-only machine. Each component has a tiny interface, so tests or
`--no-vision` runs can swap in stubs.
"""
from __future__ import annotations
from typing import Protocol
import numpy as np

from .chip import ChipGeometry
from .config import Config


class Imagery(Protocol):
    def chip(self, geom: ChipGeometry) -> np.ndarray: ...   # (H, W, 3) uint8


class Segmenter(Protocol):
    def segment(self, image: np.ndarray, points: np.ndarray, labels: np.ndarray) -> list[np.ndarray]: ...


class Auditor(Protocol):
    def audit(self, image: np.ndarray, mask: np.ndarray) -> tuple[float, float]: ...
    def pair_score(self, image: np.ndarray, box_px: tuple[int, int, int, int]) -> float: ...


# ----------------------------------------------------------------------------- imagery
class CogImagery:
    """Reads chips from a COG/VRT in any CRS, reprojected on the fly to the metric CRS."""

    def __init__(self, path: str, epsg: int):
        import rasterio
        from rasterio.vrt import WarpedVRT
        self._src = rasterio.open(path)
        self._vrt = WarpedVRT(self._src, crs=f"EPSG:{epsg}")

    def chip(self, g: ChipGeometry) -> np.ndarray:
        from rasterio.enums import Resampling
        from rasterio.windows import from_bounds
        win = from_bounds(g.minx, g.miny, g.maxx, g.maxy, transform=self._vrt.transform)
        arr = self._vrt.read(indexes=[1, 2, 3], window=win, out_shape=(3, g.height, g.width),
                             resampling=Resampling.bilinear, boundless=True, fill_value=0)
        return np.moveaxis(arr, 0, -1).astype(np.uint8)


# ----------------------------------------------------------------------------- SAM 2
class Sam2Segmenter:
    """Returns three nested masks ordered fine -> coarse (sub-part, object, context).

    SAM 2 returns multimask outputs sorted by predicted IoU, not by granularity, so we
    re-sort by area to recover [Mask 1, Mask 2, Mask 3] as the blueprint defines them.
    """

    def __init__(self, model_id: str, device: str | None = None):
        import torch
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.predictor = SAM2ImagePredictor.from_pretrained(model_id, device=self.device)

    def segment(self, image, points, labels, box=None):
        import numpy as _np
        torch = self._torch
        amp = torch.autocast(self.device, dtype=torch.bfloat16) if self.device == "cuda" else torch.inference_mode()
        with torch.inference_mode(), amp:
            self.predictor.set_image(image)
            masks, _scores, _ = self.predictor.predict(
                point_coords=points if len(points) else None,
                point_labels=labels if len(labels) else None,
                box=_np.asarray(box, dtype=_np.float32) if box is not None else None,
                multimask_output=True)
        masks = [m.astype(bool) for m in masks]
        return sorted(masks, key=lambda m: int(m.sum()))


# ----------------------------------------------------------------------------- SkyCLIP
def resolve_skyclip_checkpoint(spec: str | None) -> str | None:
    """Accept either a .pt or the SkyScript release .zip, returning a path open_clip can load.

    The SkyScript checkpoints ship as zips of a training run (ViT-B-32 1.5 GB, ViT-L-14 4.5 GB)
    containing `checkpoints/epoch_N.pt`, so point `--skyclip-ckpt` at the zip and let this find
    the weights inside. The archive is unpacked once, beside itself.
    """
    if not spec:
        return None
    from pathlib import Path
    p = Path(spec)
    if p.is_dir():
        cands = sorted(p.rglob("*.pt"))
        if not cands:
            raise FileNotFoundError(f"{p}: no .pt checkpoint inside")
        return str(_best_epoch(cands))
    if p.suffix.lower() != ".zip":
        return str(p)
    import zipfile
    dest = p.with_suffix("")
    if not dest.exists():
        with zipfile.ZipFile(p) as z:
            z.extractall(dest)
    cands = sorted(dest.rglob("*.pt"))
    if not cands:
        raise FileNotFoundError(f"{p}: unpacked but contains no .pt checkpoint")
    return str(_best_epoch(cands))


def _allow_numpy_scalars_in_checkpoints(torch):
    """Let torch's safe loader read the SkyScript checkpoints.

    They store training metadata (epoch, step) as numpy scalars, which torch >= 2.6 refuses
    under the default weights_only=True. Allowlisting just those reconstructors keeps the
    safe loader ON - it does not re-enable arbitrary pickle execution, which is what
    `weights_only=False` would do.

    These checkpoints were pickled under numpy 1, which recorded the reconstructor as
    `numpy.core.multiarray.scalar`. numpy 2 renamed that module to `numpy._core`, so
    registering the bare callable allowlists the *new* path while the load still fails on
    the old one. add_safe_globals takes (callable, full_name) for precisely this case, so
    both spellings are registered.
    """
    allow = []
    try:
        import numpy as np
        scalar = np._core.multiarray.scalar
        allow += [(scalar, "numpy.core.multiarray.scalar"),
                  (scalar, "numpy._core.multiarray.scalar"),
                  (np.dtype, "numpy.dtype")]
        allow += [t for t in (getattr(np.dtypes, n, None) for n in
                              ("Float64DType", "Float32DType", "Int64DType"))
                  if t is not None]
    except Exception:
        return
    try:
        torch.serialization.add_safe_globals(allow)
    except AttributeError:
        pass          # torch < 2.6 has no allowlist, and no restriction to lift


def _best_epoch(paths):
    """Prefer an explicit 'latest', else the highest epoch_N.pt, else the largest file."""
    import re
    latest = [q for q in paths if "latest" in q.name.lower()]
    if latest:
        return latest[0]
    numbered = [(int(m.group(1)), q) for q in paths
                if (m := re.search(r"epoch[_-]?(\d+)", q.name, re.I))]
    if numbered:
        return max(numbered)[1]
    return max(paths, key=lambda q: q.stat().st_size)



class SkyClipAuditor:
    def __init__(self, cfg: Config, device: str | None = None, log=print):
        import open_clip, torch
        pretrained = cfg.skyclip_checkpoint
        self.weights = "skyclip"
        if not pretrained:
            if not cfg.allow_clip_fallback:
                raise ValueError(
                    "cfg.skyclip_checkpoint must point to the SkyCLIP ViT-L/14 weights "
                    "(or set allow_clip_fallback=True to use generic CLIP)")
            pretrained = cfg.clip_fallback_pretrained
            self.weights = f"clip:{pretrained}"
            log(f"SkyCLIP weights not given - falling back to generic CLIP ({pretrained}); "
                "skyclip_* features are weaker than the blueprint intends")
        self._torch, self.cfg = torch, cfg
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # only genuine SkyCLIP weights are trusted to veto a mask (see Config.audit_margin)
        self.trusted = self.weights == "skyclip"
        _allow_numpy_scalars_in_checkpoints(torch)
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            cfg.skyclip_arch, pretrained=pretrained, device=self.device)
        self.model.eval()
        tok = open_clip.get_tokenizer(cfg.skyclip_arch)
        self._pos = self._text(tok, cfg.positive_prompts)
        self._neg = self._text(tok, cfg.negative_prompts)
        self._pair = self._text(tok, (cfg.pair_prompt,))

    def _text(self, tok, prompts):
        torch = self._torch
        with torch.inference_mode():
            t = self.model.encode_text(tok(list(prompts)).to(self.device))
            return t / t.norm(dim=-1, keepdim=True)

    def _image_emb(self, rgb: np.ndarray):
        from PIL import Image
        torch = self._torch
        x = self.preprocess(Image.fromarray(rgb)).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            e = self.model.encode_image(x)
            return e / e.norm(dim=-1, keepdim=True)

    def audit(self, image: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
        """(best positive cosine, best negative cosine) for the masked campus crop."""
        ys, xs = np.where(mask)
        if len(ys) == 0:
            return 0.0, 1.0
        pad = 8
        y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, image.shape[0])
        x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, image.shape[1])
        crop = image[y0:y1, x0:x1].astype(np.float32)
        m = mask[y0:y1, x0:x1][..., None]
        crop = np.where(m, crop, crop * self.cfg.mask_dim_factor).astype(np.uint8)
        e = self._image_emb(crop)
        return float((e @ self._pos.T).max()), float((e @ self._neg.T).max())

    def pair_score(self, image: np.ndarray, box_px: tuple[int, int, int, int]) -> float:
        x0, y0, x1, y1 = box_px
        crop = image[max(y0, 0):y1, max(x0, 0):x1]
        if crop.size == 0:
            return 0.0
        return float((self._image_emb(crop) @ self._pair.T).max())
