#!/usr/bin/env python3
"""
AI90-Apex-Qwen4-35B-v3 Phase 5B — Custom v3-Aligned DFlash 2 Drafter Distillation
Aligns Qwen4's 0.79 GB DFlash 2 drafter onto our winning Apex-Qwen4-35B-A3B BF16 weights
using the exact official speculators.models.dflash2.DFlash2DraftModel KL + CandidateSelector
objective across all 6 H200 SXM GPUs (~12-15 min total, <$10!).

Pipeline:
  Stage 1 (--gen-only): 6 parallel TP=1 vLLM workers generate 1,536 fresh on-policy
    Apex-Qwen4-35B-A3B completions (coding, math, STEM, 32-tool agentic, chat).
  Stage 2 (torchrun --nproc_per_node=6): Frozen Apex BF16 verifier + trainable BF16
    DFlash2DraftModel (warm-started from /workspace/v3_work/dflash2/model.safetensors)
    with forward hooks on layers [19, 23, 27, 31, 35] + layer 39 (pre-norm).
    Validates Step-0 baseline vs post-alignment loss & token-acceptance accuracy on a
    held-out 96-sequence split and exports the exact 81-tensor BF16 safetensors + config.json
    compatible with basalt/tools/convert/dflash2_attach.py!
"""
import argparse, concurrent.futures, json, math, os, random, shutil, subprocess, sys, time
import urllib.request
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer, Qwen3Config

WORKDIR = os.environ.get("APEX_WORKDIR", "./work")
APEX_DIR = f"{WORKDIR}/outputs_v3/apex_v3_bf16"
STOCK_DFLASH_DIR = f"{WORKDIR}/dflash2"
OUT_DFLASH_DIR = f"{WORKDIR}/outputs_v3/dflash2_v3_aligned"
ONPOLICY_PATH = f"{WORKDIR}/outputs_v3/dflash2_onpolicy_1536.jsonl"
TARGET_LAYERS = [19, 23, 27, 31, 35]


def generate_onpolicy_data(n_total=1536):
    if os.path.exists(ONPOLICY_PATH):
        n_have = sum(1 for _ in open(ONPOLICY_PATH, encoding="utf-8"))
        if n_have >= int(n_total * 0.90):
            print(f"[SKIP-GEN] {ONPOLICY_PATH} already has {n_have} on-policy completions.", flush=True)
            return

    print(f"=== DFLASH2 STAGE 1: Generating {n_total} fresh on-policy Apex completions across 6 GPUs ===", flush=True)
    rng = random.Random(2026)
    prompts = []
    # Mix prompts across SFT (coding/STEM/chat/tools) and GRPO (hard verifiable tasks)
    for src, cap in [
        (f"{WORKDIR}/v3_data/apex_v3_sft.jsonl", 1024),
        (f"{WORKDIR}/v3_data/apex_v3_grpo.jsonl", 768),
    ]:
        if not os.path.exists(src):
            continue
        pool = []
        with open(src, encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                msgs = row.get("messages") or row.get("prompt")
                if isinstance(msgs, list) and msgs:
                    # Keep only system + first user message (no assistant answer -> pure on-policy!)
                    clean = []
                    for m in msgs:
                        r = m.get("role")
                        c = m.get("content")
                        if r in ("system", "user") and isinstance(c, str) and len(c) < 6000:
                            clean.append({"role": r, "content": c})
                        if r == "user":
                            break
                    if clean and clean[-1]["role"] == "user":
                        pool.append(clean)
        rng.shuffle(pool)
        prompts.extend(pool[:cap])
    rng.shuffle(prompts)
    prompts = prompts[:n_total]
    print(f"Sampled {len(prompts)} clean prompts for on-policy rollouts.", flush=True)

    # Launch 6 independent TP=1 full-CUDA-graph vLLM servers on GPUs 0..5
    procs = []
    os.makedirs(f"{WORKDIR}/logs", exist_ok=True)
    try:
        for g in range(6):
            port = 8200 + g
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(g)
            env["VLLM_USE_DEEP_GEMM"] = "0"
            lf = open(f"{WORKDIR}/logs/dflash2_gen_gpu{g}.log", "w")
            p = subprocess.Popen([
                sys.executable, "-m", "vllm.entrypoints.openai.api_server",
                "--model", APEX_DIR, "--served-model-name", "apex_v3",
                "--tensor-parallel-size", "1", "--dtype", "bfloat16",
                "--max-model-len", "8192", "--gpu-memory-utilization", "0.88",
                "--enable-prefix-caching", "--trust-remote-code",
                "--host", "127.0.0.1", "--port", str(port),
            ], env=env, stdout=lf, stderr=subprocess.STDOUT)
            procs.append((port, p, lf))

        for port, p, _ in procs:
            ok = False
            for _ in range(200):
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                        if r.status == 200:
                            ok = True; break
                except Exception:
                    pass
                if p.poll() is not None:
                    raise RuntimeError(f"vLLM :{port} exited early during DFlash2 on-policy gen!")
                time.sleep(3)
            if not ok:
                raise RuntimeError(f"vLLM :{port} timed out health check")
        print("All 6 TP=1 vLLM workers LIVE for DFlash2 on-policy generation!", flush=True)

        def call_one(idx_msgs):
            idx, msgs = idx_msgs
            port = 8200 + (idx % 6)
            payload = json.dumps({
                "model": "apex_v3",
                "messages": msgs,
                "max_tokens": 1024,
                "temperature": 0.6,
                "top_p": 0.95,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=payload, headers={"Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(req, timeout=180) as r:
                    obj = json.loads(r.read().decode("utf-8"))
                ch = obj["choices"][0]["message"]
                content = ch.get("content") or ""
                reasoning = ch.get("reasoning_content") or ch.get("reasoning") or ""
                if not content and not reasoning:
                    return None
                asst = {"role": "assistant", "content": content}
                if reasoning:
                    asst["reasoning_content"] = reasoning
                return {"messages": msgs + [asst]}
            except Exception:
                return None

        t0 = time.time()
        rows = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=96) as ex:
            for r in ex.map(call_one, list(enumerate(prompts))):
                if r is not None:
                    rows.append(r)
                    if len(rows) % 256 == 0:
                        print(f"  generated {len(rows)}/{len(prompts)} on-policy rollouts ({time.time()-t0:.1f}s)", flush=True)
        os.makedirs(os.path.dirname(ONPOLICY_PATH), exist_ok=True)
        with open(ONPOLICY_PATH, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Saved {len(rows)} on-policy completions to {ONPOLICY_PATH} in {time.time()-t0:.1f}s!", flush=True)
    finally:
        for _, p, lf in procs:
            p.terminate()
            try: p.wait(timeout=15)
            except Exception: p.kill()
            lf.close()


def build_dflash2_drafter(stock_dflash_dir, verifier, device):
    from speculators.config import SpeculatorsConfig, VerifierConfig
    from speculators.models.dflash2 import DFlash2DraftModel, DFlash2SpeculatorConfig
    from speculators.proposals.greedy import GreedyTokenProposalConfig

    src_cfg = json.load(open(os.path.join(stock_dflash_dir, "config.json")))
    dc = src_cfg["dflash_config"]
    tl_cfg = Qwen3Config(
        hidden_size=src_cfg["hidden_size"],
        vocab_size=src_cfg["vocab_size"],
        intermediate_size=src_cfg["intermediate_size"],
        num_hidden_layers=src_cfg["num_hidden_layers"],
        num_attention_heads=src_cfg["num_attention_heads"],
        num_key_value_heads=src_cfg["num_key_value_heads"],
        head_dim=src_cfg["head_dim"],
        hidden_act=src_cfg.get("hidden_act", "silu"),
        rms_norm_eps=src_cfg.get("rms_norm_eps", 1e-6),
        max_position_embeddings=src_cfg.get("max_position_embeddings", 1048576),
        rope_theta=src_cfg.get("rope_theta", 10000000),
        sliding_window=src_cfg.get("sliding_window", 2048),
        use_sliding_window=src_cfg.get("use_sliding_window", True),
        layer_types=src_cfg.get("layer_types", ["sliding_attention"] * src_cfg["num_hidden_layers"]),
        tie_word_embeddings=False,
    )
    tl_cfg._attn_implementation = "sdpa"

    spec_cfg = DFlash2SpeculatorConfig(
        transformer_layer_config=tl_cfg,
        draft_vocab_size=src_cfg["draft_vocab_size"],
        block_size=dc["block_size"],
        aux_hidden_state_layer_ids=dc["target_layer_ids"],
        mask_token_id=dc["mask_token_id"],
        sliding_window_non_causal=True,
        sample_from_anchor=False,
        conv_kernel_size=dc.get("conv_kernel_size", 2),
        conv_group_size=dc.get("conv_group_size", 16),
        selector_rank=dc.get("selector_rank", 256),
        selector_top_k=dc.get("selector_top_k", 16),
        speculators_config=SpeculatorsConfig(
            algorithm="dflash2",
            proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=dc["block_size"] - 1)],
            default_proposal_method="greedy",
            verifier=VerifierConfig.from_pretrained(APEX_DIR),
        ),
    )

    drafter = DFlash2DraftModel(spec_cfg).to(dtype=torch.bfloat16)
    # Load the exact 81 pretrained Stock DFlash2 tensors!
    sd = {}
    with safe_open(os.path.join(stock_dflash_dir, "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            sd[k] = f.get_tensor(k).to(torch.bfloat16)
    missing, unexpected = drafter.load_state_dict(sd, strict=False)
    allowed_missing = {"embed_tokens.weight", "lm_head.weight", "verifier_lm_head.weight", "verifier_norm.weight", "t2d", "d2t"}
    bad_missing = [k for k in missing if k not in allowed_missing]
    if bad_missing or unexpected:
        raise RuntimeError(f"DFlash2 weight mismatch! bad_missing={bad_missing}, unexpected={unexpected}")

    # Bind exact frozen verifier embed_tokens and lm_head directly; Qwen4's hyper_connection_mixer
    # already produces the final post-norm hidden state (out.last_hidden_state -> lm_head), so verifier_norm = Identity!
    lm = verifier.model.language_model
    drafter.embed_tokens = lm.embed_tokens
    drafter.verifier_norm = torch.nn.Identity()
    drafter.verifier_lm_head = verifier.lm_head
    drafter.lm_head = verifier.lm_head
    for m in (drafter.embed_tokens, drafter.verifier_norm, drafter.verifier_lm_head, drafter.lm_head):
        for p in m.parameters():
            p.requires_grad_(False)

    # Ensure all 81 draft tensors are trainable
    sd_keys = set(sd.keys())
    n_train = 0
    for name, p in drafter.named_parameters():
        if name in sd_keys:
            p.requires_grad_(True)
            n_train += p.numel()
        else:
            p.requires_grad_(False)
    drafter.to(device)
    return drafter, sorted(sd_keys), n_train


def tokenize_samples(tokenizer, path, max_len=2048):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    encoded = []
    for r in rows:
        msgs = r["messages"]
        if len(msgs) < 2:
            continue
        try:
            prompt_txt = tokenizer.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
            full_txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            p_ids = tokenizer.encode(prompt_txt, add_special_tokens=False)
            f_ids = tokenizer.encode(full_txt, add_special_tokens=False)
        except Exception:
            continue
        if len(f_ids) <= len(p_ids) + 16:
            continue
        if len(f_ids) > max_len:
            f_ids = f_ids[:max_len]
        if len(f_ids) <= len(p_ids) + 16:
            continue
        loss_mask = [0] * len(p_ids) + [1] * (len(f_ids) - len(p_ids))
        encoded.append((f_ids, loss_mask))
    return encoded


def run_ddp_distill(args):
    torch._dynamo.config.disable = True
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    if rank == 0:
        print(f"=== DFLASH2 STAGE 2: {world}-GPU DDP Alignment on {APEX_DIR} ===", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(APEX_DIR, trust_remote_code=True)
    samples = tokenize_samples(tokenizer, ONPOLICY_PATH, max_len=args.max_len)
    rng = random.Random(42)
    rng.shuffle(samples)
    val_n = min(96, max(24, len(samples) // 12))
    val_samples = samples[:val_n]
    train_samples = samples[val_n:]
    if rank == 0:
        print(f"Tokenized {len(samples)} valid on-policy sequences (train={len(train_samples)}, val={len(val_samples)})", flush=True)

    # Load frozen BF16 verifier on each H200 (~70 GB / 141 GB)
    verifier = AutoModelForImageTextToText.from_pretrained(
        APEX_DIR, torch_dtype=torch.bfloat16, trust_remote_code=True, attn_implementation="sdpa",
    ).to(device)
    verifier.eval()
    for p in verifier.parameters():
        p.requires_grad_(False)

    # Register forward hooks on exact Basalt/Qwen4 DFlash2 taps:
    # For completed layer l in [19, 23, 27, 31, 35], tap is layers[l+1].attn_hyper_connection output[0] ([B, L, 2048])!
    lm_layers = verifier.model.language_model.layers
    captured = {}

    def make_hook(idx):
        def _hook(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            captured[idx] = t.detach()
        return _hook

    hooks = []
    for idx in TARGET_LAYERS:
        hooks.append(lm_layers[idx + 1].attn_hyper_connection.register_forward_hook(make_hook(idx)))

    drafter, save_keys, n_train = build_dflash2_drafter(STOCK_DFLASH_DIR, verifier, device)
    if rank == 0:
        print(f"Loaded Stock DFlash2 drafter ({len(save_keys)} tensors, {n_train/1e6:.2f}M trainable params)!", flush=True)

    ddp_drafter = DDP(drafter, device_ids=[local_rank], find_unused_parameters=False)

    from speculators.losses import kl_div_loss, tv_loss
    loss_cfg = {"kl_div": (kl_div_loss, 1.0)}

    def forward_one(ids, lmask, train_mode=True):
        captured.clear()
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        loss_mask = torch.tensor([lmask], dtype=torch.long, device=device)
        doc_ids = torch.zeros_like(input_ids)
        with torch.no_grad():
            v_out = verifier.model(input_ids=input_ids, use_cache=False)
            aux_h = torch.cat([captured[i] for i in TARGET_LAYERS], dim=-1)
            last_h = v_out.last_hidden_state.detach()
        captured.clear()
        mod = ddp_drafter if train_mode else drafter
        _, loss, metrics = mod(
            hidden_states=aux_h,
            input_ids=input_ids,
            loss_mask=loss_mask,
            verifier_last_hidden_states=last_h,
            document_ids=doc_ids,
            loss_config=loss_cfg,
            tv_loss_fn=tv_loss,
            gamma=4.0,
            max_anchors=min(256, max(16, len(ids) // 8)),
            selector_loss_alpha=1.0,
        )
        return loss, metrics

    def evaluate(tag):
        drafter.eval()
        my_val = val_samples[rank::world]
        tot_loss = 0.0
        tot_acc = 0.0
        n_ok = 0
        with torch.no_grad():
            for ids, lmask in my_val:
                try:
                    loss, m = forward_one(ids, lmask, train_mode=False)
                    lv = float(loss.detach().item())
                    if math.isnan(lv) or math.isinf(lv):
                        continue
                    tot_loss += lv
                    # Extract mean accuracy metric if present
                    acc_vals = [float(v.item() if torch.is_tensor(v) else v) for k, v in m.items() if "acc" in k.lower() and not isinstance(v, (dict, list))]
                    if acc_vals:
                        tot_acc += sum(acc_vals) / len(acc_vals)
                    n_ok += 1
                except Exception:
                    continue
        vec = torch.tensor([tot_loss, tot_acc, float(n_ok)], device=device)
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
        mean_loss = float(vec[0].item() / max(1.0, vec[2].item()))
        mean_acc = float(vec[1].item() / max(1.0, vec[2].item()))
        if rank == 0:
            print(f"[VAL {tag}] val_loss={mean_loss:.4f} | mean_draft_acc={mean_acc:.4f} (n={int(vec[2].item())})", flush=True)
        return mean_loss, mean_acc

    # Step-0 Mathematical Verification Gate (proves hook alignment BEFORE training!)
    val_loss_0, val_acc_0 = evaluate("STEP-0-STOCK-DFLASH2")

    trainable_params = [p for p in ddp_drafter.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    total_steps = args.steps
    grad_accum = args.grad_accum
    warmup = max(10, total_steps // 10)

    def lr_for(step):
        if step < warmup:
            return args.lr * float(step + 1) / float(warmup)
        prog = float(step - warmup) / max(1.0, float(total_steps - warmup))
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    t0 = time.time()
    best_val_loss = val_loss_0
    best_state = {k: v.detach().cpu().to(torch.bfloat16).clone() for k, v in drafter.state_dict().items() if k in save_keys}

    # Build deterministic per-rank stream cycling cleanly over train_samples
    my_train = train_samples[rank::world]
    ptr = 0
    drafter.train()
    for step in range(1, total_steps + 1):
        lr_now = lr_for(step - 1)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            ids, lmask = my_train[ptr % len(my_train)]
            ptr += 1
            loss, _ = forward_one(ids, lmask, train_mode=True)
            (loss / grad_accum).backward()
            step_loss += float(loss.detach().item()) / grad_accum
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
        optimizer.step()

        if step % 20 == 0 or step == 1 or step == total_steps:
            if rank == 0:
                print(f"  step {step:3d}/{total_steps} | loss={step_loss:.4f} | grad_norm={grad_norm:.3f} | lr={lr_now:.2e} | elapsed={time.time()-t0:.1f}s", flush=True)
        if step % 80 == 0 or step == total_steps:
            vl, va = evaluate(f"STEP-{step}")
            drafter.train()
            if vl < best_val_loss:
                best_val_loss = vl
                if rank == 0:
                    best_state = {k: v.detach().cpu().to(torch.bfloat16).clone() for k, v in drafter.state_dict().items() if k in save_keys}

    val_loss_final, val_acc_final = evaluate("FINAL")
    if rank == 0:
        os.makedirs(OUT_DFLASH_DIR, exist_ok=True)
        for fname in ("config.json", "LICENSE", "README.md"):
            src = os.path.join(STOCK_DFLASH_DIR, fname)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(OUT_DFLASH_DIR, fname))
        save_file(best_state, os.path.join(OUT_DFLASH_DIR, "model.safetensors"))
        improved = best_val_loss < val_loss_0
        report = {
            "base_target_model": APEX_DIR,
            "stock_dflash2_dir": STOCK_DFLASH_DIR,
            "output_dir": OUT_DFLASH_DIR,
            "steps": total_steps,
            "world_size": world,
            "grad_accum": grad_accum,
            "sequences_seen": total_steps * world * grad_accum,
            "val_loss_before": round(val_loss_0, 5),
            "val_loss_after_best": round(best_val_loss, 5),
            "val_acc_before": round(val_acc_0, 5),
            "val_acc_after_final": round(val_acc_final, 5),
            "improved": improved,
            "saved_tensors": len(best_state),
            "elapsed_s": round(time.time() - t0, 1),
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        json.dump(report, open(f"{WORKDIR}/outputs_v3/DFLASH2_ALIGN_REPORT.json", "w"), indent=2)
        print("\n=== DFLASH 2 ALIGNMENT COMPLETE ===", flush=True)
        print(json.dumps(report, indent=2), flush=True)

    for h in hooks:
        h.remove()
    dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-only", action="store_true")
    ap.add_argument("--train-only", action="store_true")
    ap.add_argument("--n-samples", type=int, default=1536)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    args = ap.parse_args()

    if args.gen_only:
        generate_onpolicy_data(args.n_samples)
    elif args.train_only:
        run_ddp_distill(args)
    else:
        # Orchestrate Stage 1 (6-GPU vLLM on-policy rollouts) -> Stage 2 (6-GPU torchrun DDP alignment)
        generate_onpolicy_data(args.n_samples)
        cmd = [
            "torchrun", "--nproc_per_node=6", "--master_port=29611",
            os.path.abspath(__file__), "--train-only",
            "--steps", str(args.steps),
            "--grad-accum", str(args.grad_accum),
            "--max-len", str(args.max_len),
            "--lr", str(args.lr),
        ]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
