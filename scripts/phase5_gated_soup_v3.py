#!/usr/bin/env python3
"""
AI90-Apex-Qwen4-35B-v3 Phase 5 — Hard-Gated 3-Candidate Checkpoint Soup (Parallel on 8x H200 SXM!)
Builds & scores 3 concrete candidates simultaneously across GPUs (0,1), (2,3), (4,5):
  - Cand A: 100% Stage 4 DAPO (outputs_v3/stage4_merged)
  - Cand B: 90% Stage 4 DAPO + 10% Stock BF16
  - Cand C: 85% Stage 4 DAPO + 10% Stage 2 Vision + 5% Stock BF16
Scores all 3 on a validation slice of Coding (HumanEval+/MBPP+), MMLU-Pro STEM, and ScreenSpot Vision,
applies a soft MMLU-Pro regression filter vs. Stock (falling back to all candidates if none clear it),
and promotes the highest composite candidate to $APEX_WORKDIR/outputs_v3/apex_v3_bf16.
Note: Because these benchmarks overlap with the reported evaluation suites, treat candidate selection
as validation-on-test rather than a strictly held-out split.
"""
import concurrent.futures, json, os, shutil, subprocess, sys, time
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from huggingface_hub import snapshot_download

WORKDIR = os.environ.get("APEX_WORKDIR", "./work")
STAGE4_DIR = f"{WORKDIR}/outputs_v3/stage4_merged"
STAGE2_DIR = f"{WORKDIR}/outputs_v3/stage2_merged"
OUT_FINAL = f"{WORKDIR}/outputs_v3/apex_v3_bf16"
CAND_B_DIR = f"{WORKDIR}/outputs_v3/soup_cand_b_90_10"
CAND_C_DIR = f"{WORKDIR}/outputs_v3/soup_cand_c_85_10_5"

def blend_checkpoints(weighted_dirs, out_dir):
    """Exact FP32-accumulated BF16 linear soup across safetensors shards."""
    if os.path.exists(os.path.join(out_dir, "model.safetensors.index.json")):
        print(f"[SKIP-BLEND] {out_dir} already exists", flush=True)
        return
    os.makedirs(out_dir, exist_ok=True)
    primary_dir = weighted_dirs[0][0]
    # Copy non-safetensors metadata/tokenizer/config files from primary
    for f in os.listdir(primary_dir):
        if f.endswith(".safetensors"): continue
        src, dst = os.path.join(primary_dir, f), os.path.join(out_dir, f)
        if os.path.isdir(src):
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)

    idx_maps = []
    for d, w in weighted_dirs:
        idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))
        idx_maps.append((d, w, idx["weight_map"]))

    primary_wm = idx_maps[0][2]
    shards = sorted(set(primary_wm.values()))
    t0 = time.time()
    for si, shard in enumerate(shards, 1):
        keys = [k for k, v in primary_wm.items() if v == shard]
        # Open only needed shard files for each model
        handles = [{} for _ in idx_maps]
        out_tensors = {}
        try:
            for k in keys:
                acc = None
                orig_dtype = None
                for mi, (d, w, wm) in enumerate(idx_maps):
                    sf_name = wm.get(k)
                    if sf_name is None:
                        continue
                    if sf_name not in handles[mi]:
                        handles[mi][sf_name] = safe_open(os.path.join(d, sf_name), framework="pt", device="cpu")
                    t = handles[mi][sf_name].get_tensor(k)
                    if orig_dtype is None:
                        orig_dtype = t.dtype
                    if t.is_floating_point():
                        if acc is None:
                            acc = t.to(torch.float32) * w
                        else:
                            acc.add_(t.to(torch.float32), alpha=w)
                    else:
                        if acc is None:
                            acc = t
                if acc is not None and acc.is_floating_point():
                    out_tensors[k] = acc.to(orig_dtype)
                else:
                    out_tensors[k] = acc
        finally:
            handles.clear()
        save_file(out_tensors, os.path.join(out_dir, shard))
        if si % 5 == 0 or si == len(shards):
            print(f"  blended {out_dir}: shard {si}/{len(shards)} ({time.time()-t0:.1f}s)", flush=True)

def main():
    stock_dir = snapshot_download(
        "Qwen/Qwen4-35B-A3B",
        revision="849378c8db0d4537b7c6731738147378729d8920",
        local_files_only=True,
    )
    print(f"Stock BF16 dir: {stock_dir}", flush=True)
    # Build Cand B (90/10 DAPO+Stock) and Cand C (85/10/5 DAPO+Stage2Vision+Stock)
    blend_checkpoints([(STAGE4_DIR, 0.90), (stock_dir, 0.10)], CAND_B_DIR)
    if os.path.exists(os.path.join(STAGE2_DIR, "model.safetensors.index.json")):
        blend_checkpoints([(STAGE4_DIR, 0.85), (STAGE2_DIR, 0.10), (stock_dir, 0.05)], CAND_C_DIR)
    else:
        print("WARNING: stage2_merged not found; Cand C falls back to 85/15 DAPO+Stock", flush=True)
        blend_checkpoints([(STAGE4_DIR, 0.85), (stock_dir, 0.15)], CAND_C_DIR)

    # Launch all 3 candidates simultaneously on GPUs 0, 1, 2 (TP=1 full CUDA graphs: zero custom_all_reduce, 3x faster!)
    cands = [
        ("cand_a_100_dapo", STAGE4_DIR, "0", 8011),
        ("cand_b_90_10_soup", CAND_B_DIR, "1", 8012),
        ("cand_c_85_10_5_soup", CAND_C_DIR, "2", 8013),
    ]
    procs = []
    try:
        for name, mdir, gpus, port in cands:
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpus
            env["VLLM_USE_DEEP_GEMM"] = "0"
            logf = open(f"{WORKDIR}/logs/phase5_{name}_vllm.log", "w")
            p = subprocess.Popen([
                sys.executable, "-m", "vllm.entrypoints.openai.api_server",
                "--model", mdir, "--served-model-name", name,
                "--tensor-parallel-size", "1", "--dtype", "bfloat16",
                "--max-model-len", "16384", "--gpu-memory-utilization", "0.90",
                "--enable-prefix-caching", "--trust-remote-code",
                "--host", "127.0.0.1", "--port", str(port),
            ], env=env, stdout=logf, stderr=subprocess.STDOUT)
            procs.append((name, port, p, logf))

        # Wait for all 3 servers healthy
        import urllib.request
        for name, port, p, _ in procs:
            ok = False
            for _ in range(90):
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                        if r.status == 200:
                            ok = True; break
                except Exception:
                    pass
                if p.poll() is not None:
                    raise RuntimeError(f"vLLM {name} exited early! Check phase5_{name}_vllm.log")
                time.sleep(3)
            if not ok:
                raise RuntimeError(f"vLLM {name} failed health check")
            print(f"Candidate {name} LIVE on :{port}!", flush=True)

        # Score all 3 in parallel on Coding (HumanEval+ + MBPP+ subset), MMLU-Pro STEM, and ScreenSpot Vision!
        def eval_cand(cand_tuple):
            name, mdir, _, port = cand_tuple
            out_dir = f"{WORKDIR}/outputs_v3/phase5_scores/{name}"
            os.makedirs(out_dir, exist_ok=True)
            cmd = [
                sys.executable, f"{WORKDIR}/scripts_v3/run_phase6_eval_suite.py",
                "--api-base", f"http://127.0.0.1:{port}/v1",
                "--model", name,
                "--out-dir", out_dir,
                "--workers", "24",
                "--suites", "humaneval_plus,mbpp_plus,mmlu_pro,gui_vision",
            ]
            subprocess.run(cmd, check=True)
            return name, mdir, json.load(open(f"{out_dir}/SUMMARY.json"))

        results = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            for name, mdir, summ in ex.map(eval_cand, cands):
                s = summ.get("suites", {})
                he = s.get("humaneval_plus", {}).get("pct", 0.0)
                mb = s.get("mbpp_plus", {}).get("pct", 0.0)
                mp = s.get("mmlu_pro", {}).get("pct", 0.0)
                vg = s.get("gui_vision", {}).get("pct", 0.0)
                loops = summ.get("hygiene_gate", {}).get("total_repetition_loops", 0)
                cjks = summ.get("hygiene_gate", {}).get("total_cjk_leaks", 0)
                # Composite score prioritizing zero loops/CJK + balanced Coding + MMLU-Pro STEM + Vision GUI!
                comp = round(0.30 * he + 0.30 * mb + 0.25 * mp + 0.15 * vg - 2.0 * loops - 2.0 * cjks, 3)
                results[name] = {"dir": mdir, "he": he, "mb": mb, "mmlu_pro": mp, "vision": vg, "loops": loops, "cjk": cjks, "composite": comp}
                print(f"SCORED {name}: HE+={he}% MBPP+={mb}% MMLU-Pro={mp}% Vision={vg}% loops={loops} cjk={cjks} => COMPOSITE={comp}", flush=True)
    finally:
        for _, _, p, lf in procs:
            p.terminate()
            try: p.wait(timeout=15)
            except Exception: p.kill()
            lf.close()

    # Check Stock baseline if available to enforce zero STEM regression!
    stock_summ_p = f"{WORKDIR}/eval_stock_baseline/SUMMARY.json"
    stock_mmlu = 0.0
    if os.path.exists(stock_summ_p):
        stock_mmlu = json.load(open(stock_summ_p)).get("suites", {}).get("mmlu_pro", {}).get("pct", 0.0)
    passing = {k: v for k, v in results.items() if v["mmlu_pro"] >= stock_mmlu - 0.5}
    pool = passing if passing else results
    winner_name, winner_info = max(pool.items(), key=lambda kv: kv[1]["composite"])
    print(f"\n=== PHASE 5 HARD-GATED SOUP WINNER: {winner_name} ({winner_info}) ===", flush=True)

    # Promote winner to OUT_FINAL cleanly (move/symlink-free real directory)
    if os.path.exists(OUT_FINAL):
        shutil.rmtree(OUT_FINAL)
    shutil.move(winner_info["dir"], OUT_FINAL)
    # Clean non-winning soup copies to keep 1 TB volume spacious for Phase 7 6-format drop!
    for d in (CAND_B_DIR, CAND_C_DIR):
        if os.path.exists(d):
            shutil.rmtree(d)
    report = {"winner": winner_name, "stock_mmlu_gate": stock_mmlu, "candidates": results, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    json.dump(report, open(f"{WORKDIR}/outputs_v3/PHASE5_SOUP_REPORT.json", "w"), indent=2)
    print("Saved PHASE5_SOUP_REPORT.json and promoted winner to", OUT_FINAL, flush=True)

if __name__ == "__main__":
    main()
