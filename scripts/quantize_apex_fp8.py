#!/usr/bin/env python3
"""
Phase 7 Format 6 — Official vLLM / SGLang Blockwise-128 E4M3 FP8 Quantizer for Apex-Qwen4-35B-A3B!
Produces 100% bit-compatible schema with Qwen/Qwen4-35B-A3B-FP8:
  - Copies exact quantization_config (block_size=[128,128], dynamic activations, modules_to_not_convert)
    from Qwen/Qwen4-35B-A3B-FP8 config.json
  - Unpacks fused MoE expert tensors:
      layers.{L}.mlp.experts.gate_up_proj (256, 1024, 2048) -> experts.{0..255}.{gate_proj,up_proj}.weight (FP8) + weight_scale_inv (FP32)
      layers.{L}.mlp.experts.down_proj    (256, 2048, 512)  -> experts.{0..255}.down_proj.weight (FP8) + weight_scale_inv (FP32)
  - Preserves ALL attention, linear_attn, shared_expert, hyper_connection, PLE, MTP, vision, embed_tokens, lm_head in FULL BF16!
"""
import argparse, json, os, shutil, time
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import save_file

FP8_MAX = float(torch.finfo(torch.float8_e4m3fn).max)  # 448.0


def quantize_block128_fp8(w: torch.Tensor):
    """Exact [128, 128] blockwise FP8 E4M3 quantization matching vLLM/SGLang/Qwen4-FP8."""
    # w: [out_dim, in_dim] on GPU
    M, N = w.shape
    assert M % 128 == 0 and N % 128 == 0, f"Shape {(M, N)} not divisible by 128"
    wf = w.to(torch.float32).view(M // 128, 128, N // 128, 128)
    amax = wf.abs().amax(dim=(1, 3)).clamp_min(1e-12)  # [M//128, N//128]
    scale_inv = amax / FP8_MAX
    q = (wf / scale_inv[:, None, :, None]).clamp(-FP8_MAX, FP8_MAX).reshape(M, N).to(torch.float8_e4m3fn)
    return q.cpu(), scale_inv.to(torch.float32).cpu()


def main():
    workdir = os.environ.get("APEX_WORKDIR", "./work")
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=f"{workdir}/outputs_v3/apex_v3_bf16")
    ap.add_argument("--out", default=f"{workdir}/release/apex_v3_fp8")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"=== QUANTIZING {args.src} -> {args.out} (Block-128 E4M3 FP8 on {device}) ===", flush=True)

    # Fetch official Qwen4-35B-A3B-FP8 quantization_config so vLLM/SGLang recognize it 100% natively!
    ref_cfg = json.load(open(hf_hub_download("Qwen/Qwen4-35B-A3B-FP8", "config.json")))
    qcfg = ref_cfg["quantization_config"]

    if os.path.exists(args.out):
        shutil.rmtree(args.out)
    os.makedirs(args.out, exist_ok=True)

    # Copy tokenizer/python/json metadata files
    for root, _, files in os.walk(args.src):
        rel = os.path.relpath(root, args.src)
        for fn in files:
            if fn.endswith(".safetensors") or fn == "model.safetensors.index.json":
                continue
            dst = os.path.join(args.out, fn) if rel == "." else os.path.join(args.out, rel, fn)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(os.path.join(root, fn), dst)

    # Inject official quantization_config into config.json
    cfg_p = os.path.join(args.out, "config.json")
    cfg = json.load(open(cfg_p))
    cfg["quantization_config"] = qcfg
    json.dump(cfg, open(cfg_p, "w"), indent=2)

    idx = json.load(open(os.path.join(args.src, "model.safetensors.index.json")))["weight_map"]
    shards = sorted(set(idx.values()))

    weight_map = {}
    total_size = 0
    out_buf = {}
    out_bytes = 0
    shard_idx = 0
    MAX_SHARD_BYTES = int(4.6 * 1024**3)
    written_shards = []

    def flush_shard():
        nonlocal out_buf, out_bytes, shard_idx, total_size
        if not out_buf:
            return
        shard_idx += 1
        tmp_name = f"tmp-shard-{shard_idx:05d}.safetensors"
        save_file(out_buf, os.path.join(args.out, tmp_name))
        written_shards.append((tmp_name, list(out_buf.keys())))
        total_size += out_bytes
        out_buf = {}
        out_bytes = 0

    def add_tensor(k, t):
        nonlocal out_bytes
        nb = t.numel() * t.element_size()
        if out_bytes + nb > MAX_SHARD_BYTES and out_buf:
            flush_shard()
        out_buf[k] = t
        out_bytes += nb

    n_experts_quant = 0
    for si, sh in enumerate(shards, 1):
        keys = [k for k, v in idx.items() if v == sh]
        with safe_open(os.path.join(args.src, sh), framework="pt", device="cpu") as f:
            for k in keys:
                t = f.get_tensor(k)
                if k.startswith("model.language_model.layers.") and k.endswith(".mlp.experts.gate_up_proj") and t.ndim == 3:
                    # (E, 2*I, H) -> experts.{e}.gate_proj.weight & experts.{e}.up_proj.weight
                    prefix = k[:-len(".gate_up_proj")]
                    E, twoI, H = t.shape
                    I = twoI // 2
                    tg = t.to(device)
                    for e in range(E):
                        gq, gs = quantize_block128_fp8(tg[e, :I, :])
                        uq, us = quantize_block128_fp8(tg[e, I:, :])
                        add_tensor(f"{prefix}.{e}.gate_proj.weight", gq)
                        add_tensor(f"{prefix}.{e}.gate_proj.weight_scale_inv", gs)
                        add_tensor(f"{prefix}.{e}.up_proj.weight", uq)
                        add_tensor(f"{prefix}.{e}.up_proj.weight_scale_inv", us)
                        n_experts_quant += 2
                    del tg
                elif k.startswith("model.language_model.layers.") and k.endswith(".mlp.experts.down_proj") and t.ndim == 3:
                    prefix = k[:-len(".down_proj")]
                    E = t.shape[0]
                    tg = t.to(device)
                    for e in range(E):
                        dq, ds = quantize_block128_fp8(tg[e])
                        add_tensor(f"{prefix}.{e}.down_proj.weight", dq)
                        add_tensor(f"{prefix}.{e}.down_proj.weight_scale_inv", ds)
                        n_experts_quant += 1
                    del tg
                else:
                    add_tensor(k, t)
        if si % 5 == 0 or si == len(shards):
            print(f"  processed shard {si}/{len(shards)} | quantized_expert_mats={n_experts_quant} [{time.time()-t0:.1f}s]", flush=True)
    flush_shard()

    # Rename shards to standard model-00001-of-0000N.safetensors
    N = len(written_shards)
    for i, (tmp_name, klist) in enumerate(written_shards, 1):
        final_name = f"model-{i:05d}-of-{N:05d}.safetensors"
        os.rename(os.path.join(args.out, tmp_name), os.path.join(args.out, final_name))
        for k in klist:
            weight_map[k] = final_name

    json.dump({"metadata": {"total_size": total_size}, "weight_map": weight_map},
              open(os.path.join(args.out, "model.safetensors.index.json"), "w"), indent=2)
    print(f"=== FP8 DONE: {N} shards, {len(weight_map)} keys, {total_size/1e9:.2f} GB in {time.time()-t0:.1f}s! ===", flush=True)


if __name__ == "__main__":
    main()
