"""Put the external Wid3R repository on ``sys.path`` before anything else.

Some top-level Wid3R packages (``utils``, ``cam_utils``) have no
``__init__.py``.  Python resolves a regular package of the same name anywhere on
``sys.path`` before a namespace package, so an unrelated ``utils`` package (for
example PaGeR's editable install) would shadow them.  ``setup_wid3r`` registers
those directories explicitly.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import sys
import types
from pathlib import Path


def _patch_dinov2_attention() -> None:
    """Route DINOv2 attention through torch SDPA (flash under bf16).

    Wid3R's DINOv2 layers use xFormers when it imports, otherwise an explicit
    ``softmax(q k^T) v`` (the memory-hungry "math" path).  On some systems the
    installed xFormers imports but has no usable kernels for some Torch builds,
    so both paths are wrong; SDPA picks FlashAttention for bf16 inputs.
    """

    import torch
    import torch.nn.functional as F

    try:
        import wid3r.models.dinov2.layers.attention as dino_attention
    except ImportError:  # stub checkouts in unit tests
        return

    dino_attention.XFORMERS_AVAILABLE = False

    def forward(self, x, attn_bias=None):
        if attn_bias is not None:
            raise AssertionError("attn_bias is not supported by the SDPA DINOv2 attention")
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        dropout = self.attn_drop.p if self.training else 0.0
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout)
        x = x.transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(x))

    dino_attention.Attention.forward = forward
    try:
        import wid3r.models.dinov2.layers.block as dino_block

        dino_block.XFORMERS_AVAILABLE = False
    except ImportError:
        pass
    torch.backends.cuda.enable_flash_sdp(True)


def setup_wid3r(wid3r_root: str | os.PathLike | None = None) -> Path:
    root = Path(wid3r_root or os.environ.get("WID3R_ROOT", "")).resolve()
    if not (root / "wid3r").is_dir():
        raise FileNotFoundError(f"WID3R_ROOT does not point to a Wid3R checkout: {root!s}")
    repo_root = Path(__file__).resolve().parents[2]
    for path in (str(repo_root), str(root)):
        if path in sys.path:
            sys.path.remove(path)
        sys.path.insert(0, path)
    for child in sorted(root.iterdir()):
        if not child.is_dir() or child.name.startswith((".", "_")):
            continue
        if (child / "__init__.py").is_file():
            existing = sys.modules.get(child.name)
            if existing is not None and not str(getattr(existing, "__file__", "") or "").startswith(str(root)):
                del sys.modules[child.name]
            continue
        if not any(child.glob("*.py")):
            continue
        module = types.ModuleType(child.name)
        module.__path__ = [str(child)]
        module.__spec__ = importlib.machinery.ModuleSpec(child.name, None, is_package=True)
        module.__spec__.submodule_search_locations = [str(child)]
        sys.modules[child.name] = module
    os.environ["WID3R_ROOT"] = str(root)
    os.environ.setdefault("XFORMERS_DISABLED", "1")
    _patch_dinov2_attention()
    return root
