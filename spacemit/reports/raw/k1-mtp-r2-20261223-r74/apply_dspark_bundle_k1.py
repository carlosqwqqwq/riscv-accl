#!/usr/bin/env python3
"""Pure-stdlib GGUF v3 DSpark patcher/appender for K1 (zero numpy dependency).

Two subcommands:
  pack  (run on dev host with numpy): converts a DSparkWarmStartBlock .npz/.safetensors
        into a compact binary bundle containing the 15 pre-quantized MTP payloads
        (Q4_0 / F32) and the 7 extra DSpark tensor payloads (F16 / F32).
  apply (run on K1 with pure stdlib python3): patches the 15 MTP tensors in-place
        and appends the 7 DSpark tensors to a base GGUF v3 file verbatim.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import struct
from pathlib import Path

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2

DSPARK_TO_GGUF_MTP = {
    "fc.weight": "blk.{L}.nextn.eh_proj.weight",
    "pre_fc_norm_embedding.weight": "blk.{L}.nextn.enorm.weight",
    "pre_fc_norm_hidden.weight": "blk.{L}.nextn.hnorm.weight",
    "norm.weight": "blk.{L}.nextn.shared_head_norm.weight",
    "input_layernorm.weight": "blk.{L}.attn_norm.weight",
    "post_attention_layernorm.weight": "blk.{L}.post_attention_norm.weight",
    "q_proj.weight": "blk.{L}.attn_q.weight",
    "k_proj.weight": "blk.{L}.attn_k.weight",
    "v_proj.weight": "blk.{L}.attn_v.weight",
    "o_proj.weight": "blk.{L}.attn_output.weight",
    "q_norm.weight": "blk.{L}.attn_q_norm.weight",
    "k_norm.weight": "blk.{L}.attn_k_norm.weight",
    "gate_proj.weight": "blk.{L}.ffn_gate.weight",
    "up_proj.weight": "blk.{L}.ffn_up.weight",
    "down_proj.weight": "blk.{L}.ffn_down.weight",
}

Q4_0_KEYS = {
    "fc.weight", "q_proj.weight", "k_proj.weight", "v_proj.weight",
    "o_proj.weight", "gate_proj.weight", "up_proj.weight", "down_proj.weight",
}


def align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def read_exact(fh: io.BufferedReader, n: int) -> bytes:
    data = fh.read(n)
    if len(data) != n:
        raise EOFError(f"Expected {n} bytes, got {len(data)}.")
    return data


def read_string(fh: io.BufferedReader) -> str:
    (length,) = struct.unpack("<Q", read_exact(fh, 8))
    return read_exact(fh, length).decode("utf-8")


def encode_string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def skip_value(fh: io.BufferedReader, value_type: int) -> None:
    if value_type in (0, 1, 7):
        fh.seek(1, os.SEEK_CUR)
    elif value_type in (2, 3):
        fh.seek(2, os.SEEK_CUR)
    elif value_type in (4, 5, 6):
        fh.seek(4, os.SEEK_CUR)
    elif value_type == 8:
        (length,) = struct.unpack("<Q", read_exact(fh, 8))
        fh.seek(length, os.SEEK_CUR)
    elif value_type == 9:
        elem_type, count = struct.unpack("<IQ", read_exact(fh, 12))
        for _ in range(count):
            skip_value(fh, elem_type)
    elif value_type in (10, 11, 12):
        fh.seek(8, os.SEEK_CUR)
    else:
        raise ValueError(f"Unsupported GGUF metadata type: {value_type}")


def encode_tensor_info(name: str, dims: list[int] | tuple[int, ...], typ: int, offset: int) -> bytes:
    buf = bytearray()
    buf += encode_string(name)
    buf += struct.pack("<I", len(dims))
    buf += struct.pack(f"<{len(dims)}Q", *dims)
    buf += struct.pack("<IQ", typ, offset)
    return bytes(buf)


def detect_mtp_layer(infos: list[tuple[str, tuple[int, ...], int, int]]) -> int:
    for name, _, _, _ in infos:
        if name.endswith(".nextn.eh_proj.weight") and name.startswith("blk."):
            return int(name.split(".")[1])
    layers = [int(m.group(1)) for name, _, _, _ in infos if (m := re.match(r"^blk\.(\d+)\.", name))]
    if not layers:
        raise ValueError("Cannot detect model layer count from GGUF tensor names.")
    return max(layers)


def cmd_pack(ckpt: Path, bundle_path: Path) -> None:
    import numpy as np
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    from export_dspark_warmstart_gguf import load_checkpoint, quantize_q4_0

    trained = load_checkpoint(ckpt)
    slot_raw = trained["slot_emb"].astype(np.float32)
    n_embd = int(slot_raw.shape[1])
    slot_full = np.zeros((slot_raw.shape[0] + 1, n_embd), dtype=np.float32)
    slot_full[1:] = slot_raw

    manifest: dict[str, list[dict]] = {"patches": [], "appends": []}
    blob = bytearray()

    for ck_key, gg_tmpl in DSPARK_TO_GGUF_MTP.items():
        arr = trained[ck_key].astype(np.float32)
        want_dims = list(reversed(arr.shape))
        if ck_key in Q4_0_KEYS:
            payload = quantize_q4_0(arr)
            typ = GGML_TYPE_Q4_0
            mean_val = None
        else:
            norm_arr = (arr + 1.0).reshape(-1)
            payload = norm_arr.tobytes()
            typ = GGML_TYPE_F32
            mean_val = float(norm_arr.mean())
        off = len(blob)
        blob += payload
        manifest["patches"].append({
            "tmpl": gg_tmpl, "dims": want_dims, "type": typ,
            "offset": off, "size": len(payload),
        })

    if "markov_w1.weight" in trained and "trans_fc1.weight" not in trained:
        w1 = trained["markov_w1.weight"].astype(np.float32)
        n_vocab_dft, rank = int(w1.shape[0]), int(w1.shape[1])
        extras = [
            ("blk.{L}.nextn.dspark_slot_emb.weight", [n_embd, int(slot_full.shape[0])], GGML_TYPE_F32, np.ascontiguousarray(slot_full, dtype=np.float32).tobytes()),
            ("blk.{L}.nextn.dspark_markov_w1.weight", [rank, n_vocab_dft], GGML_TYPE_F16, np.ascontiguousarray(w1, dtype=np.float16).tobytes()),
            ("blk.{L}.nextn.dspark_markov_gate.weight", [n_embd, rank], GGML_TYPE_F16, np.ascontiguousarray(trained["markov_gate.weight"], dtype=np.float16).tobytes()),
            ("blk.{L}.nextn.dspark_markov_gate.bias", [rank], GGML_TYPE_F32, np.ascontiguousarray(trained["markov_gate.bias"], dtype=np.float32).tobytes()),
            ("blk.{L}.nextn.dspark_markov_w2.weight", [rank, n_vocab_dft], GGML_TYPE_F16, np.ascontiguousarray(trained["markov_w2.weight"], dtype=np.float16).tobytes()),
            ("blk.{L}.nextn.dspark_conf.weight", [n_embd, 1], GGML_TYPE_F32, np.ascontiguousarray(trained["conf_head.weight"], dtype=np.float32).tobytes()),
            ("blk.{L}.nextn.dspark_conf.bias", [1], GGML_TYPE_F32, np.ascontiguousarray(trained["conf_head.bias"], dtype=np.float32).tobytes()),
        ]
        kind = "dspark-warmstart"
    elif "trans_fc1.weight" in trained:
        fc1 = trained["trans_fc1.weight"].astype(np.float32)
        gate = trained["trans_gate.weight"].astype(np.float32)
        fc2 = trained["trans_fc2.weight"].astype(np.float32)
        trans_dim = int(fc1.shape[0])
        if fc1.shape != (trans_dim, 3 * n_embd) or gate.shape != (trans_dim, 3 * n_embd):
            raise ValueError(f"trans_fc1/gate shape mismatch: {fc1.shape} {gate.shape} n_embd={n_embd}")
        if fc2.shape != (n_embd, trans_dim):
            raise ValueError(f"trans_fc2 shape mismatch: {fc2.shape} n_embd={n_embd} trans_dim={trans_dim}")
        def _norm_f32(key: str) -> bytes:
            arr = trained[key].astype(np.float32).reshape(-1)
            if arr.size != n_embd:
                raise ValueError(f"{key} shape mismatch: {arr.shape} != {n_embd}")
            return np.ascontiguousarray(arr + 1.0, dtype=np.float32).tobytes()
        extras = [
            ("blk.{L}.nextn.dspark_slot_emb.weight", [n_embd, int(slot_full.shape[0])], GGML_TYPE_F32, np.ascontiguousarray(slot_full, dtype=np.float32).tobytes()),
            ("blk.{L}.nextn.dspark_conf.weight", [n_embd, 1], GGML_TYPE_F32, np.ascontiguousarray(trained["conf_head.weight"], dtype=np.float32).tobytes()),
            ("blk.{L}.nextn.dspark_conf.bias", [1], GGML_TYPE_F32, np.ascontiguousarray(trained["conf_head.bias"], dtype=np.float32).tobytes()),
            ("blk.{L}.nextn.dspark_trans_hnorm.weight", [n_embd], GGML_TYPE_F32, _norm_f32("trans_hnorm.weight")),
            ("blk.{L}.nextn.dspark_trans_enorm.weight", [n_embd], GGML_TYPE_F32, _norm_f32("trans_enorm.weight")),
            ("blk.{L}.nextn.dspark_trans_pnorm.weight", [n_embd], GGML_TYPE_F32, _norm_f32("trans_pnorm.weight")),
            ("blk.{L}.nextn.dspark_trans_fc1.weight", [3 * n_embd, trans_dim], GGML_TYPE_F16, np.ascontiguousarray(fc1, dtype=np.float16).tobytes()),
            ("blk.{L}.nextn.dspark_trans_gate.weight", [3 * n_embd, trans_dim], GGML_TYPE_F16, np.ascontiguousarray(gate, dtype=np.float16).tobytes()),
            ("blk.{L}.nextn.dspark_trans_fc2.weight", [trans_dim, n_embd], GGML_TYPE_F16, np.ascontiguousarray(fc2, dtype=np.float16).tobytes()),
        ]
        kind = "dspark-v2"
    else:
        raise KeyError("Checkpoint has neither markov_w1.weight nor trans_fc1.weight")
    for tmpl, dims, typ, payload in extras:
        off = len(blob)
        blob += payload
        manifest["appends"].append({
            "tmpl": tmpl, "dims": dims, "type": typ, "offset": off, "size": len(payload),
        })

    header = json.dumps(manifest).encode("utf-8")
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    with bundle_path.open("wb") as out:
        out.write(struct.pack("<Q", len(header)))
        out.write(header)
        out.write(blob)
    print(f"PACKED {bundle_path} kind={kind} n_embd={n_embd} size_mb={bundle_path.stat().st_size/1e6:.2f}")


def _f32_stats(raw: bytes) -> tuple[float, float]:
    n = len(raw) // 4
    vals = struct.unpack(f"<{n}f", raw)
    m = sum(vals) / n
    var = sum((v - m) ** 2 for v in vals) / n
    return m, var ** 0.5


def cmd_apply(base_gguf: Path, bundle_path: Path, out_gguf: Path, overwrite: bool) -> None:
    if out_gguf.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite {out_gguf}")
    with bundle_path.open("rb") as bf:
        (hlen,) = struct.unpack("<Q", read_exact(bf, 8))
        manifest = json.loads(read_exact(bf, hlen).decode("utf-8"))
        blob_start = 8 + hlen

        with base_gguf.open("rb") as fh:
            magic = read_exact(fh, 4)
            version, n_tensors, n_kv = struct.unpack("<IQQ", read_exact(fh, 20))
            if magic != b"GGUF" or version != 3:
                raise ValueError(f"Expected GGUF v3, got magic={magic!r} version={version}")
            align = 32
            for _ in range(n_kv):
                key = read_string(fh)
                (vt,) = struct.unpack("<I", read_exact(fh, 4))
                if key == "general.alignment":
                    if vt != 4:
                        raise ValueError(f"Expected uint32 for general.alignment, got type {vt}")
                    (align,) = struct.unpack("<I", read_exact(fh, 4))
                else:
                    skip_value(fh, vt)
            kv_end = fh.tell()

            infos: list[tuple[str, tuple[int, ...], int, int]] = []
            for _ in range(n_tensors):
                nm = read_string(fh)
                (nd,) = struct.unpack("<I", read_exact(fh, 4))
                dims = struct.unpack(f"<{nd}Q", read_exact(fh, 8 * nd))
                typ, off = struct.unpack("<IQ", read_exact(fh, 12))
                infos.append((nm, dims, typ, off))
            src_data_start = align_up(fh.tell(), align)
            src_data_bytes = os.path.getsize(base_gguf) - src_data_start
            info_map = {nm: (dims, typ, off) for nm, dims, typ, off in infos}
            mtp_layer = detect_mtp_layer(infos)

            # Build offsets for appended tensors
            cur_off = align_up(src_data_bytes, align)
            pad_before = cur_off - src_data_bytes
            append_plan = []
            for entry in manifest["appends"]:
                nm = entry["tmpl"].format(L=mtp_layer)
                if nm in info_map:
                    raise ValueError(f"Base GGUF already contains {nm}")
                cur_off = align_up(cur_off, align)
                append_plan.append((nm, entry, cur_off))
                cur_off += entry["size"]

            fh.seek(24)
            kv_bytes = read_exact(fh, kv_end - 24)
            hdr = bytearray(b"GGUF" + struct.pack("<IQQ", 3, n_tensors + len(append_plan), n_kv) + kv_bytes)
            for nm, dims, typ, off in infos:
                hdr += encode_tensor_info(nm, dims, typ, off)
            for nm, entry, off in append_plan:
                hdr += encode_tensor_info(nm, entry["dims"], entry["type"], off)
            dst_data_start = align_up(len(hdr), align)
            hdr += b"\x00" * (dst_data_start - len(hdr))

            by_off = sorted(infos, key=lambda e: e[3])
            spans = {
                nm: (by_off[i + 1][3] if i + 1 < len(by_off) else src_data_bytes) - off
                for i, (nm, _, _, off) in enumerate(by_off)
            }

            out_gguf.parent.mkdir(parents=True, exist_ok=True)
            mode = "wb" if overwrite else "xb"
            with out_gguf.open(mode) as out:
                out.write(hdr)
                fh.seek(src_data_start)
                remain = src_data_bytes
                while remain > 0:
                    out.write(read_exact(fh, min(remain, 16 * 1024 * 1024)))
                    remain -= min(remain, 16 * 1024 * 1024)
                if pad_before:
                    out.write(b"\x00" * pad_before)
                for nm, entry, off in append_plan:
                    target = dst_data_start + off
                    cur_pos = out.tell()
                    if target > cur_pos:
                        out.write(b"\x00" * (target - cur_pos))
                    bf.seek(blob_start + entry["offset"])
                    out.write(read_exact(bf, entry["size"]))
                    print(f"  APPEND {nm:46s} dims={entry['dims']} type={entry['type']} bytes={entry['size']}")

            with out_gguf.open("r+b") as out:
                for entry in manifest["patches"]:
                    nm = entry["tmpl"].format(L=mtp_layer)
                    if nm not in info_map:
                        raise KeyError(f"Base GGUF missing {nm}")
                    dims, typ, off = info_map[nm]
                    if list(dims) != entry["dims"] or typ != entry["type"]:
                        raise ValueError(f"Mismatch for {nm}: base=({list(dims)}, {typ}) bundle=({entry['dims']}, {entry['type']})")
                    if entry["size"] > spans[nm]:
                        raise ValueError(f"Payload too large for {nm}: {entry['size']} > {spans[nm]}")
                    bf.seek(blob_start + entry["offset"])
                    payload = read_exact(bf, entry["size"])
                    if typ == GGML_TYPE_F32:
                        out.seek(dst_data_start + off)
                        om, os_ = _f32_stats(read_exact(out, entry["size"]))
                        nm_m, nm_s = _f32_stats(payload)
                        print(f"  NORM   {nm:46s} orig(mean={om:.4f}, std={os_:.4f}) -> new(mean={nm_m:.4f}, std={nm_s:.4f})")
                    else:
                        print(f"  Q4_0   {nm:46s} dims={list(dims)} bytes={entry['size']}")
                    out.seek(dst_data_start + off)
                    out.write(payload)
    print(f"APPLY_OK dst={out_gguf} n_tensors={n_tensors + len(append_plan)} size={os.path.getsize(out_gguf)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_pack = sub.add_parser("pack")
    p_pack.add_argument("--ckpt", type=Path, required=True)
    p_pack.add_argument("--bundle", type=Path, required=True)
    p_apply = sub.add_parser("apply")
    p_apply.add_argument("--base-gguf", type=Path, required=True)
    p_apply.add_argument("--bundle", type=Path, required=True)
    p_apply.add_argument("--out-gguf", type=Path, required=True)
    p_apply.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.cmd == "pack":
        cmd_pack(args.ckpt, args.bundle)
    else:
        cmd_apply(args.base_gguf, args.bundle, args.out_gguf, args.overwrite)


if __name__ == "__main__":
    main()
