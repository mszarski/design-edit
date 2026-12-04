#!/usr/bin/env python3
"""Lossless GGUF exporter for post-trained Caveling-2-Mini / Inkling-2 BF16-attention checkpoints.

Because Caveling-2-Mini post-training updates ONLY the ``24 x 7 = 168`` native BF16 attention projection tensors
while ``caveman-so/caveling-2-mini-GGUF`` pins those exact ``168`` ``blk.{L}.attn_*.weight`` tensors in unquantized
``BF16`` (``ggml_type = 30``) inside both ``Caveling-2-Mini-NVFP4.gguf`` (Apple Silicon / Ampere+) and
``Caveling-2-Mini-Q4_K_M.gguf`` (universal Metal / Vulkan / CUDA / CPU), we splice the updated BF16 byte slices
directly in-place with zero double-quantization and zero ``imatrix`` drift.

    python3 scripts/export_caveling_gguf.py \
      --safetensors-repo mszarski/design-edit-caveling-v18 \
      --output-repo mszarski/design-edit-caveling-v18-GGUF
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import struct
from pathlib import Path
from typing import Any

GGML_TYPE_BF16 = 30

GGUF_TO_SAFETENSOR_SUFFIX = {
    "attn_q.weight": "attn.wq_du.weight",
    "attn_k.weight": "attn.wk_dv.weight",
    "attn_v.weight": "attn.wv_dv.weight",
    "attn_rel.weight": "attn.wr_du.weight",
    "attn_output.weight": "attn.wo_ud.weight",
    "attn_gate.weight": "attn.gate_attn.weight",
    "attn_sink_proj.weight": "attn.attn_sink_proj.weight",
}

GGUF_CARD_TEMPLATE = """---
base_model: {safetensors_repo}
base_model_relation: quantized
license: apache-2.0
pipeline_tag: image-text-to-text
tags:
  - design-edit
  - gguf
  - llama.cpp
  - caveling-2
  - inkling-2
  - nvfp4
  - q4_k_m
  - multimodal
---

# {output_repo}

Standalone **Apple Silicon Mac (`Metal`) / `llama.cpp` / LM Studio / Ollama GGUF** package of [`{safetensors_repo}`](https://huggingface.co/{safetensors_repo}), grafted with **zero double-quantization** from [`{gguf_base}`](https://huggingface.co/{gguf_base}) via `scripts/export_caveling_gguf.py`.

## Files

| File | Size | Target Hardware & Backend |
| :--- | :---: | :--- |
| `{prefix}-NVFP4.gguf` | `18.23 GB` | **Recommended (`Apple Silicon Mac 32 GB+`, `NVIDIA Ampere/Ada/Blackwell`):** 40 native `NVFP4` routed-expert tensors + all `168` `v18` `BF16` attention tensors bit-for-bit lossless |
| `{prefix}-Q4_K_M.gguf` | `18.40 GB` | **Universal Fallback (`Vulkan`, `ROCm`, `CPU`, older `LM Studio` / `Ollama`):** `imatrix`-calibrated `Q4_K_M` experts + all `168` `v18` `BF16` attention tensors bit-for-bit lossless |
| `mmproj-Caveling-2-Mini-BF16.gguf` | `0.64 GB` | Multimodal vision projector in `BF16` (for `--review-image` visual diff Turn-2 review) |
| `dspark-Caveling-2-Mini-Q8_0.gguf` | `0.40 GB` | Optional 3-layer DSpark / MTP speculative drafter (`--spec-type draft-dspark --spec-draft-n-max 2`) |

## Running Locally (`llama.cpp` `b12600+` on macOS, Linux, or Windows)

```bash
# 1. Serve on Apple Silicon Mac or NVIDIA GPU (with vision projector enabled):
llama-server -hf {output_repo}:NVFP4 \\
  --mmproj mmproj-Caveling-2-Mini-BF16.gguf \\
  --jinja --reasoning-format auto \\
  -c 24576 -ub 64 -ngl 99

# 2. Universal Q4_K_M (Vulkan / ROCm / CPU / Ollama):
llama-server -hf {output_repo}:Q4_K_M \\
  --jinja --reasoning-format auto \\
  -c 24576 -ub 64 -ngl 99
```
"""


def parse_gguf_header(gguf_path: Path) -> tuple[int, list[dict[str, Any]]]:
    """Parse a GGUF v3 file header and return ``(data_offset, tensor_entries)``."""
    with open(gguf_path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{gguf_path}: invalid GGUF magic {magic!r}")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if ver != 3:
            raise ValueError(f"{gguf_path}: unsupported GGUF version {ver} (expected 3)")

        def rd_str() -> str:
            (slen,) = struct.unpack("<Q", f.read(8))
            return f.read(slen).decode("utf-8", errors="replace")

        scalar_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def skip_val(vtype: int) -> None:
            if vtype in scalar_sizes:
                f.seek(scalar_sizes[vtype], os.SEEK_CUR)
            elif vtype == 8:
                (slen,) = struct.unpack("<Q", f.read(8))
                f.seek(slen, os.SEEK_CUR)
            elif vtype == 9:
                atype, alen = struct.unpack("<IQ", f.read(12))
                if atype in scalar_sizes:
                    f.seek(scalar_sizes[atype] * alen, os.SEEK_CUR)
                else:
                    for _ in range(alen):
                        skip_val(atype)
            else:
                raise ValueError(f"Unknown GGUF metadata value type {vtype}")

        alignment = 32
        for _ in range(n_kv):
            key = rd_str()
            (vtype,) = struct.unpack("<I", f.read(4))
            if key == "general.alignment" and vtype == 4:
                (alignment,) = struct.unpack("<I", f.read(4))
            else:
                skip_val(vtype)

        entries: list[dict[str, Any]] = []
        for _ in range(n_tensors):
            name = rd_str()
            (n_dims,) = struct.unpack("<I", f.read(4))
            dims = list(struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims)))
            gtype, rel_off = struct.unpack("<IQ", f.read(12))
            entries.append({"name": name, "dims": dims, "ggml_type": gtype, "rel_offset": rel_off})

        header_end = f.tell()
        data_offset = ((header_end + alignment - 1) // alignment) * alignment
        return data_offset, entries


def read_safetensors_header(st_path: Path) -> tuple[int, dict[str, Any]]:
    """Read a ``.safetensors`` JSON header and return ``(data_base_offset, header_dict)``."""
    with open(st_path, "rb") as f:
        (hdr_len,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        return 8 + hdr_len, hdr


def patch_gguf_bf16_attention(
    src_gguf: Path,
    safetensors_path: Path,
    dst_gguf: Path,
    *,
    expected_layers: int = 24,
) -> dict[str, int]:
    """Copy ``src_gguf`` to ``dst_gguf`` and overwrite all ``expected_layers * 7`` BF16 attention tensors in-place."""
    data_offset, entries = parse_gguf_header(src_gguf)
    by_name = {e["name"]: e for e in entries}
    st_base, st_hdr = read_safetensors_header(safetensors_path)

    patches: list[tuple[int, int, int, int]] = []  # (gguf_abs_off, st_abs_off, nbytes, layer)
    for layer_idx in range(expected_layers):
        for g_suf, s_suf in GGUF_TO_SAFETENSOR_SUFFIX.items():
            g_name = f"blk.{layer_idx}.{g_suf}"
            s_name = f"model.llm.layers.{layer_idx}.{s_suf}"
            if g_name not in by_name:
                raise KeyError(f"Missing GGUF tensor {g_name!r} in {src_gguf}")
            if s_name not in st_hdr:
                raise KeyError(f"Missing SafeTensor {s_name!r} in {safetensors_path}")
            ge = by_name[g_name]
            se = st_hdr[s_name]
            if ge["ggml_type"] != GGML_TYPE_BF16:
                raise ValueError(f"{g_name} has ggml_type={ge['ggml_type']}, expected BF16 ({GGML_TYPE_BF16})")
            if se["dtype"] != "BF16":
                raise ValueError(f"{s_name} has dtype={se['dtype']!r}, expected 'BF16'")
            g_bytes = 2 * math.prod(ge["dims"])
            s_off0, s_off1 = se["data_offsets"]
            s_bytes = s_off1 - s_off0
            if g_bytes != s_bytes:
                raise ValueError(f"Byte-size mismatch on {g_name} ({g_bytes}) vs {s_name} ({s_bytes})")
            if list(reversed(ge["dims"])) != list(se["shape"]):
                raise ValueError(f"Shape mismatch on {g_name} {ge['dims']} vs {s_name} {se['shape']}")
            patches.append((data_offset + ge["rel_offset"], st_base + s_off0, g_bytes, layer_idx))

    dst_gguf.parent.mkdir(parents=True, exist_ok=True)
    if src_gguf.resolve() != dst_gguf.resolve():
        shutil.copyfile(src_gguf, dst_gguf)

    total_patched_bytes = 0
    with open(safetensors_path, "rb") as fs, open(dst_gguf, "r+b") as fg:
        for g_abs, s_abs, nbytes, _ in patches:
            fs.seek(s_abs)
            raw = fs.read(nbytes)
            if len(raw) != nbytes:
                raise IOError(f"Short read from {safetensors_path} at {s_abs}")
            fg.seek(g_abs)
            fg.write(raw)
            total_patched_bytes += nbytes

    return {"patched_tensors": len(patches), "patched_mb": round(total_patched_bytes / (1024**2), 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--safetensors-repo", required=True, help="Merged SafeTensors repo or local directory")
    ap.add_argument("--gguf-base", default="caveman-so/caveling-2-mini-GGUF")
    ap.add_argument("--quants", default="NVFP4,Q4_K_M", help="Comma-separated GGUF variants (NVFP4,Q4_K_M)")
    ap.add_argument("--prefix", default="design-edit-caveling-v18")
    ap.add_argument("--out-dir", default="/tmp/caveling_gguf_out")
    ap.add_argument("--output-repo", default=None)
    ap.add_argument("--card-repo", default=None, help="Hub repo id for card base_model when --safetensors-repo is a local dir")
    ap.add_argument("--public", action="store_true")
    ap.add_argument("--no-upload", action="store_true")
    args = ap.parse_args()

    from huggingface_hub import HfApi, create_repo, hf_hub_download

    tok = os.environ.get("HF_TOKEN")
    st_local = (
        Path(args.safetensors_repo) / "model-00001-of-00001.safetensors"
        if Path(args.safetensors_repo).is_dir()
        else Path(hf_hub_download(args.safetensors_repo, "model-00001-of-00001.safetensors", token=tok))
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for q in [x.strip() for x in args.quants.split(",") if x.strip()]:
        src_g = Path(hf_hub_download(args.gguf_base, f"Caveling-2-Mini-{q}.gguf", token=tok))
        dst_g = out_dir / f"{args.prefix}-{q}.gguf"
        stats = patch_gguf_bf16_attention(src_g, st_local, dst_g)
        print(f"Patched {dst_g.name}: {stats}", flush=True)

    for aux in ("mmproj-Caveling-2-Mini-BF16.gguf", "dspark-Caveling-2-Mini-Q8_0.gguf", "LICENSE"):
        src_a = Path(hf_hub_download(args.gguf_base, aux, token=tok))
        dst_a = out_dir / aux
        if not dst_a.exists():
            shutil.copyfile(src_a, dst_a)

    repo_label = args.output_repo or args.prefix
    (out_dir / "README.md").write_text(
        GGUF_CARD_TEMPLATE.format(
            safetensors_repo=args.card_repo or args.safetensors_repo,
            output_repo=repo_label,
            gguf_base=args.gguf_base,
            prefix=args.prefix,
        )
    )
    if args.output_repo and not args.no_upload:
        create_repo(args.output_repo, repo_type="model", private=not args.public, exist_ok=True, token=tok)
        HfApi(token=tok).upload_folder(
            folder_path=str(out_dir),
            repo_id=args.output_repo,
            repo_type="model",
            commit_message=f"Export lossless BF16-attention GGUF builds from {args.safetensors_repo}",
        )
        print(f"Uploaded GGUF package -> https://huggingface.co/{args.output_repo}", flush=True)


if __name__ == "__main__":
    main()
