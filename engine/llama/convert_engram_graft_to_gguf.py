#!/usr/bin/env python3
"""Pack an Engram graft adapter (bline-engram-graft-v1) for LLAMA_ENGRAM_GRAFT, see docs/engram-graft.md.

One GGUF with the adapter, the hash constants of engram-L1.json (make-engram-json.py), the donor tokenizer (a vocab-only
GGUF of the donor: convert_hf_to_gguf.py --vocab-only) and the place of the rows in the table file. The table itself
stays as it is, only its header is read."""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np

if "NO_LOCAL_GGUF" not in os.environ:
    sys.path.insert(1, str(Path(__file__).parent / "gguf-py"))
import gguf

N_COL, N_DIM, N_SCL, N_GRAM = 24, 256, 8, 4
PREFIX = "layer1.engram_graft."
Q = gguf.GGMLQuantizationType
V = gguf.GGUFValueType


def read_header(path: Path) -> tuple[int, dict]:
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n > 1 << 28 or 8 + n > path.stat().st_size:
            raise ValueError(f"{path} is not a safetensors file")
        return 8 + n, json.loads(f.read(n))


def read_f32(path: Path, base: int, info: dict) -> np.ndarray:
    a, b = info["data_offsets"]
    with path.open("rb") as f:
        f.seek(base + a)
        raw = f.read(b - a)
    if info["dtype"] == "F32":
        x = np.frombuffer(raw, "<f4")
    elif info["dtype"] == "BF16":
        x = (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")
    else:
        raise ValueError(f"unsupported dtype {info['dtype']}")
    if not np.isfinite(x).all():
        raise ValueError("the adapter has values that are not finite")
    return x.reshape(info["shape"])


def find_table(header: dict) -> tuple[dict, dict]:
    # one shard can hold other tensors too
    tables = []
    for name, info in header.items():
        scale = header.get(name + "_scale_inv")
        if scale and len(info["shape"]) == 2 and info["shape"][1] == N_DIM and scale["shape"] == [info["shape"][0], N_SCL]:
            tables.append((name, info, scale))
    if len(tables) != 1:
        raise ValueError(f"expected one Engram table in the file, found {[t[0] for t in tables]}")
    _, info, scale = tables[0]
    n = info["shape"][0]
    for t, w in ((info, N_DIM), (scale, N_SCL)):
        if t["data_offsets"][1] - t["data_offsets"][0] != n*w:
            raise ValueError("the table is not stored with one byte per value")
    return info, scale


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter",     type=Path, required=True, help="adapter .safetensors")
    ap.add_argument("--manifest",    type=Path, required=True, help="engram-L1.json: token_map, pad_id, primes, multipliers of layer 1")
    ap.add_argument("--donor-vocab", type=Path, required=True, help="vocab-only GGUF of the donor model")
    ap.add_argument("--table",       type=Path, required=True, help=".safetensors with the table of layer 1")
    ap.add_argument("--outfile",     type=Path, required=True)
    ap.add_argument("--outtype",     choices=["bf16", "f16", "f32"], default="bf16", help="type of the two projections (default: as trained)")
    args = ap.parse_args()

    base, header = read_header(args.adapter)
    meta = header.get("__metadata__", {})
    if meta.get("format", "bline-engram-graft-v1") != "bline-engram-graft-v1":
        raise ValueError(f"unsupported adapter format {meta['format']}")
    if int(meta.get("insertion_layer", 1)) != 1:
        raise ValueError("only adapters for layer 1 are supported")
    tensors = {k[len(PREFIX):]: read_f32(args.adapter, base, v) for k, v in header.items() if k.startswith(PREFIX)}
    n_embd = tensors["norm_h.weight"].size
    if tensors["w_key.weight"].shape != (n_embd, N_COL*N_DIM) or tensors["w_val.weight"].shape != (n_embd, N_COL*N_DIM):
        raise ValueError("unexpected shape of the projections")

    man = json.loads(args.manifest.read_text(encoding="utf-8"))
    primes, mults = man["primes"], man["multipliers"]
    if len(primes) != N_COL or len(mults) != N_GRAM:
        raise ValueError("the manifest must hold layer 1 only")

    t_base, t_header = read_header(args.table)
    weight, scale = find_table(t_header)
    n_rows = weight["shape"][0]
    if sum(primes) > n_rows:
        raise ValueError(f"the table has {n_rows} rows, the hash needs {sum(primes)}")

    reader = gguf.GGUFReader(args.donor_vocab)
    arch = reader.get_field(gguf.Keys.General.ARCHITECTURE)
    assert arch is not None
    w = gguf.GGUFWriter(args.outfile, arch.contents())
    for f in reader.fields.values():
        if f.name.startswith("tokenizer.") and f.name != gguf.Keys.Tokenizer.CHAT_TEMPLATE:
            w.add_key_value(f.name, f.contents(), f.types[0], sub_type=f.types[-1] if f.types[0] == V.ARRAY else None)

    w.add_uint32("engram_graft.version", 1)
    w.add_uint32("engram_graft.layer", 1)
    w.add_uint32("engram_graft.stream", max(0, int(meta.get("mhc_target_stream", 0))))
    w.add_float32("engram_graft.eps", float(meta.get("eps", 1e-5)))
    w.add_float32("engram_graft.tau", float(meta["calibrated_tau"]))
    w.add_float32("engram_graft.gamma", tensors["gamma"].item())
    w.add_float32("engram_graft.gate_bias", tensors["gate_bias"].item())
    w.add_key_value("engram_graft.token_map", [int(x) for x in man["token_map"]], V.ARRAY, sub_type=V.INT32)
    w.add_uint32("engram_graft.pad_id", int(man["pad_id"]))
    w.add_key_value("engram_graft.multipliers", [int(x) & (1 << 64) - 1 for x in mults], V.ARRAY, sub_type=V.UINT64)
    w.add_key_value("engram_graft.primes", [int(x) for x in primes], V.ARRAY, sub_type=V.UINT64)
    w.add_string("engram_graft.table.path", str(args.table.resolve()))
    w.add_uint64("engram_graft.table.bytes", args.table.stat().st_size)
    w.add_uint64("engram_graft.table.rows", n_rows)
    w.add_uint64("engram_graft.table.offset_weight", t_base + weight["data_offsets"][0])
    w.add_uint64("engram_graft.table.offset_scale", t_base + scale["data_offsets"][0])

    for name in ("norm_e", "norm_h", "norm_k"):
        w.add_tensor(f"engram_graft.{name}.weight", tensors[f"{name}.weight"])
    qtype = {"bf16": Q.BF16, "f16": Q.F16, "f32": Q.F32}[args.outtype]
    for name in ("w_key", "w_val"):
        w.add_tensor(f"engram_graft.{name}.weight", gguf.quants.quantize(tensors[f"{name}.weight"], qtype), raw_dtype=qtype)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"{args.outfile}: width {n_embd}, {n_rows} table rows, tau {meta['calibrated_tau']}")


if __name__ == "__main__":
    main()
