"""Make the external PanoVGGT repository importable and force FlashAttention.

PanoVGGT's training code imports ``training.*`` and ``data.*`` from its own
repository; ``setup_panovggt`` puts ``<root>`` and ``<root>/training`` first on
``sys.path``.  Its DINOv2 encoder uses xFormers when it imports and otherwise an
explicit ``softmax(q k^T) v`` ("math") attention.  On some systems the installed
xFormers imports but has no kernels for some Torch builds, so the encoder
attention is routed through ``torch.nn.functional.scaled_dot_product_attention``
(FlashAttention for bf16), like the decoder's ``FlashAttentionRope`` already is.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def patch_panovggt_attention() -> None:
    import torch
    import torch.nn.functional as F

    import panovggt.layers.attention as pano_attention

    pano_attention.XFORMERS_AVAILABLE = False

    def forward(self, x, attn_bias=None, **kwargs):
        if attn_bias is not None:
            raise AssertionError("attn_bias is not supported by the SDPA PanoVGGT attention")
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        dropout = self.attn_drop.p if self.training else 0.0
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout)
        x = x.transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(x))

    pano_attention.Attention.forward = forward
    pano_attention.MemEffAttention.forward = forward
    torch.backends.cuda.enable_flash_sdp(True)


def _stub_track_util() -> None:
    """The released PanoVGGT repo lacks ``training/data/track_util.py``.

    ``composed_dataset`` star-imports it, but it is only used when
    ``load_track`` is true (track supervision), which this fine-tuning disables.
    """

    import types

    def build_tracks_by_depth_pano(*args, **kwargs):
        raise NotImplementedError("track supervision is not available in the released PanoVGGT repo")

    for name in ("data.track_util", "training.data.track_util"):
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.build_tracks_by_depth_pano = build_tracks_by_depth_pano
            module.__all__ = ["build_tracks_by_depth_pano"]
            sys.modules[name] = module


def setup_panovggt(root: str | os.PathLike | None = None) -> Path:
    path = Path(root or os.environ.get("PANOVGGT_ROOT", "")).resolve()
    if not (path / "panovggt").is_dir() or not (path / "training" / "trainer.py").is_file():
        raise FileNotFoundError(f"PANOVGGT_ROOT does not point to a PanoVGGT checkout: {path!s}")
    os.environ.setdefault("XFORMERS_DISABLED", "1")
    repo = Path(__file__).resolve().parents[1]
    for entry in (str(repo), str(path / "training"), str(path)):
        if entry in sys.path:
            sys.path.remove(entry)
        sys.path.insert(0, entry)
    os.environ["PANOVGGT_ROOT"] = str(path)
    _stub_track_util()
    patch_panovggt_attention()
    return path
