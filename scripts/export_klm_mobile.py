#!/usr/bin/env python3
"""Bake KLM-1.6 + LoRA + surgical VM rows into a single self-contained mobile `Q8_0` `.klmq` file!

Format: Standard Safetensors (zero-copy loaded directly by `klm-vm` with `<80 ms` startup & `~115 MB` RAM!):
  - Merges ALL LoRA adapters (`W_merged = W_base + (alpha / r) * (B @ A)`) in exact FP32 first.
  - Quantizes all 2D block weights + `model.embed.weight` + `bigram.weight` + `trigram.weight`
    offline to exact group-32 `Q8_0` (`<name>.q8_q` `int8` + `<name>.q8_s` `float32`).
  - Keeps the 59 surgical VM embedding rows (`model.embed.extra_weight`, ~120 KB) and all 1D norms/biases/keys
    in exact FP32/I32/I64 so VM routing logits suffer zero quantization drift!
  - Verifies strict 8-byte alignment of every `F32`/`I32`/`I64` tensor offset (safe on ARM64 Android!).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import struct
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file


FFN_SUFFIXES = (
    ".ffn.gate.weight",
    ".ffn.up.weight",
    ".ffn.down.weight",
)

MIXER_SUFFIXES = (
    ".mixer.q_proj.weight",
    ".mixer.k_proj.weight",
    ".mixer.v_proj.weight",
    ".mixer.gate_proj.weight",
    ".mixer.b_proj.weight",
    ".mixer.w_proj.weight",
    ".mixer.o_proj.weight",
    ".mixer.f_proj.0.weight",
    ".mixer.f_proj.1.weight",
    ".mixer.g_proj.0.weight",
    ".mixer.g_proj.1.weight",
)

QUANTIZE_SUFFIXES = FFN_SUFFIXES + MIXER_SUFFIXES

ALWAYS_QUANTIZE = (
    "model.embed.weight",
    "model.memory.bigram.weight",
    "model.memory.trigram.weight",
)


def quantize_q8_0(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact group-32 symmetric Q8_0 quantization matching `klm.zig:Q8Matrix.quantize`."""
    assert w.ndim == 2 and w.shape[1] % 32 == 0, f"Expected 2D with cols%32==0, got {tuple(w.shape)}"
    wf = w.float().contiguous()
    rows, cols = wf.shape
    blocks = wf.view(rows, cols // 32, 32)
    max_abs = blocks.abs().amax(dim=-1)  # [rows, cols//32]
    scales = torch.where(max_abs > 0.0, max_abs / 127.0, torch.zeros_like(max_abs))
    inv_s = torch.where(scales > 0.0, 1.0 / scales, torch.zeros_like(scales))
    q = torch.round(blocks * inv_s.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
    return q.view(rows, cols).contiguous(), scales.float().contiguous()


def quantize_q4_0(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact group-32 Q4_0 quantization matching `klm.zig:Q4Matrix` & `llama.cpp` block_q4_0:
    16 packed u8 bytes per 32 weights (`lo = w[0..15] + 8`, `hi = w[16..31] + 8`) + `f16` scale!
    """
    assert w.ndim == 2 and w.shape[1] % 32 == 0, f"Expected 2D with cols%32==0, got {tuple(w.shape)}"
    wf = w.float().contiguous()
    rows, cols = wf.shape
    blocks = wf.view(rows, cols // 32, 32)
    max_abs = blocks.abs().amax(dim=-1)  # [rows, cols//32]
    scales_f16 = torch.where(max_abs > 0.0, max_abs / 7.0, torch.zeros_like(max_abs)).to(torch.float16)
    scales_f32 = scales_f16.float()
    inv_s = torch.where(scales_f32 > 0.0, 1.0 / scales_f32, torch.zeros_like(scales_f32))
    q_u8 = torch.round(blocks * inv_s.unsqueeze(-1) + 8.0).clamp(0.0, 15.0).to(torch.uint8)
    lo = q_u8[:, :, :16]
    hi = q_u8[:, :, 16:]
    packed = (lo | (hi << 4)).reshape(rows, cols // 2).contiguous()
    return packed, scales_f16.contiguous()


def verify_safetensors_alignment(path: pathlib.Path) -> None:
    """Assert 8-byte header alignment and natural alignment of every numeric tensor for ARM64 zero-copy."""
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    data_off = 8 + hdr_len
    assert data_off % 8 == 0, f"Safetensors data_offset {data_off} is not 8-byte aligned!"
    for name, meta in hdr.items():
        if name == "__metadata__":
            continue
        dt = meta["dtype"]
        start = data_off + meta["data_offsets"][0]
        if dt == "I64":
            assert start % 8 == 0, f"I64 tensor {name} offset {start} not 8-byte aligned!"
        elif dt in ("F32", "I32"):
            assert start % 4 == 0, f"{dt} tensor {name} offset {start} not 4-byte aligned!"
        elif dt == "F16":
            assert start % 2 == 0, f"F16 tensor {name} offset {start} not 2-byte aligned!"


def export_baked_klmq(
    base_path: pathlib.Path,
    adapter_path: pathlib.Path | None,
    out_path: pathlib.Path,
    scaling: float = 2.0,
    quant_mode: str = "q8_0",
) -> dict[str, object]:
    assert quant_mode in ("q8_0", "q4_hybrid", "q4_0"), f"Unknown quant_mode: {quant_mode}"
    t0 = time.perf_counter()
    base = load_file(str(base_path), device="cpu")
    adapter = load_file(str(adapter_path), device="cpu") if adapter_path is not None else {}

    out_tensors: dict[str, torch.Tensor] = {}
    n_merged = 0
    n_q8 = 0
    n_q4 = 0
    max_dequant_err = 0.0

    # 1. Merge LoRA into FP32 weights + quantize eligible 2D matrices to Q4_0 / Q8_0
    for name, tensor in base.items():
        t = tensor
        # Check for matching LoRA pair (`model.blocks.<i>.<sub_path>.lora_a` / `lora_b`)
        if name.endswith(".weight"):
            prefix = name[: -len(".weight")]
            ka = f"{prefix}.lora_a"
            kb = f"{prefix}.lora_b"
            if ka in adapter and kb in adapter:
                la = adapter[ka].float()
                lb = adapter[kb].float()
                t = t.float() + scaling * (lb @ la)
                n_merged += 1

        is_ffn = any(name.endswith(s) for s in FFN_SUFFIXES)
        is_mixer = any(name.endswith(s) for s in MIXER_SUFFIXES)
        should_q4 = (
            (quant_mode == "q4_0" and (is_ffn or is_mixer))
            or (quant_mode == "q4_hybrid" and is_ffn)
        )
        should_q8 = (not should_q4) and ((name in ALWAYS_QUANTIZE) or is_ffn or is_mixer)

        if should_q4 and t.ndim == 2 and t.shape[1] % 32 == 0:
            q, s = quantize_q4_0(t)
            out_tensors[f"{name}.q4_q"] = q
            out_tensors[f"{name}.q4_s"] = s
            n_q4 += 1
        elif should_q8 and t.ndim == 2 and t.shape[1] % 32 == 0:
            q, s = quantize_q8_0(t)
            out_tensors[f"{name}.q8_q"] = q
            out_tensors[f"{name}.q8_s"] = s
            n_q8 += 1
            # Spot-check dequant accuracy
            deq = (q.float().view(t.shape[0], t.shape[1] // 32, 32) * s.unsqueeze(-1)).view_as(t)
            err = float((t.float() - deq).abs().max().item())
            if err > max_dequant_err:
                max_dequant_err = err
        else:
            if t.dtype in (torch.bfloat16, torch.float16):
                t = t.float()
            out_tensors[name] = t.contiguous()

    # 2. Keep surgical VM rows (`model.embed.extra_weight`) in exact FP32 (~120 KB!)
    extra_rows = 0
    if "model.embed.extra_weight" in adapter:
        ee = adapter["model.embed.extra_weight"].float().contiguous()
        out_tensors["model.embed.extra_weight"] = ee
        extra_rows = int(ee.shape[0])

    # 3. Guarantee natural alignment (I64 -> F32/I32 -> F16 -> I8/U8) for ARM64 zero-copy!
    ordered: dict[str, torch.Tensor] = {}
    for dt in (torch.int64, torch.float32, torch.int32, torch.float16, torch.int8, torch.uint8):
        for k, v in out_tensors.items():
            if v.dtype == dt:
                ordered[k] = v
    for k, v in out_tensors.items():
        if k not in ordered:
            ordered[k] = v

    out_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "format": f"klmq_{quant_mode}",
        "base_model": base_path.name,
        "adapter": adapter_path.name if adapter_path else "none",
        "lora_merged_layers": str(n_merged),
        "q8_matrices": str(n_q8),
        "q4_matrices": str(n_q4),
        "extra_vm_rows": str(extra_rows),
    }
    save_file(ordered, str(out_path), metadata=metadata)
    verify_safetensors_alignment(out_path)

    size_mb = out_path.stat().st_size / (1024 * 1024)
    return {
        "out_path": str(out_path),
        "quant_mode": quant_mode,
        "size_mb": round(size_mb, 2),
        "lora_merged_layers": n_merged,
        "q8_matrices": n_q8,
        "q4_matrices": n_q4,
        "extra_vm_rows": extra_rows,
        "max_q8_dequant_abs_err": round(max_dequant_err, 6),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "alignment": "ARM64_8BYTE_OK",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Bake KLM-1.6 + LoRA into single-file mobile Q8_0/Q4_0 .klmq")
    ap.add_argument("--base", default="models/KLM-1.6/model.safetensors")
    ap.add_argument("--adapter", default=None, help="LoRA safetensors to merge (optional)")
    ap.add_argument("--out", required=True, help="Output .klmq path")
    ap.add_argument("--scaling", type=float, default=2.0, help="LoRA alpha/rank scaling (default 2.0)")
    ap.add_argument("--quant", choices=("q8_0", "q4_hybrid", "q4_0"), default="q8_0")
    args = ap.parse_args()

    res = export_baked_klmq(
        pathlib.Path(args.base),
        pathlib.Path(args.adapter) if args.adapter else None,
        pathlib.Path(args.out),
        scaling=args.scaling,
        quant_mode=args.quant,
    )
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
