import json
import random
import subprocess
import time
import urllib.request
from pathlib import Path

ENDPOINT = "http://127.0.0.1:8090/v1/chat/completions"
MODEL = "apex-qwen4-35b"
OUT_PATH = Path(r"./results/run_5090_longctx_niah.py.json")

# Diverse realistic technical/ops haystack paragraphs (non-repetitive so speculative caching doesn't cheat)
TOPICS = [
    "In structural drying operations across coastal Los Angeles, psychrometric readings must track grains per pound (GPP) inside wall cavities every twelve hours while balancing dehumidifier exhaust temperatures against ambient relative humidity.",
    "Distributed FSDP2 training across NVLink-connected H200 GPUs eliminates NF4 dequantization drift when adapter merges are computed in native BF16 with merge-aware scaling and per-layer norm verification.",
    "During municipal permit plan checks, mechanical, electrical, and plumbing sheets require synchronized load calculations, seismic bracing schedules, and fire-blocking callouts before framing inspection approval.",
    "Speculative decoding with a re-aligned DFlash 2 drafter depends on extracting residual representations from the exact hyper-connection tap layers so draft token acceptance stays high under high-temperature sampling.",
    "When auditing commercial property insurance scopes, separating mitigation tear-out quantities from reconstruction material allowances prevents duplicate line items and accelerates adjuster reconciliation.",
    "High-throughput local inference on 32 GB Blackwell GPUs balances active MoE expert caching in VRAM against pinned DDR5 resident memory to sustain zero SSD spill across 262,144-token context windows.",
    "Software engineering agents operating inside multi-file repositories avoid cascading regressions by reading target line ranges, running focused unit tests after each hunk, and preserving strict JSON tool contracts.",
    "Split-tower weight merging isolates visual encoder projections from language-model reinforcement learning deltas, allowing multimodal coordinate grounding gains without eroding graduate-level STEM reasoning.",
]

def build_haystack(target_tokens: int, needle_text: str, depth_frac: float, seed: int) -> str:
    rng = random.Random(seed)
    # ~32-36 tokens per paragraph + unique paragraph id so every chunk is distinct
    approx_paras = max(20, int(target_tokens / 38))
    needle_idx = max(1, min(approx_paras - 1, int(approx_paras * depth_frac)))
    parts = []
    for i in range(approx_paras):
        if i == needle_idx:
            parts.append(f"[LOG-{i:05d}] CRITICAL VERIFICATION RECORD: {needle_text}")
        base = TOPICS[(i + rng.randint(0, len(TOPICS) - 1)) % len(TOPICS)]
        metric = rng.randint(1000, 9999)
        code = f"REF-{rng.randint(100,999)}-{chr(65 + (i % 26))}{rng.randint(10,99)}"
        parts.append(f"[LOG-{i:05d} | {code} | val={metric}] {base}")
    return "\n".join(parts)

def query_gpu_mem():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu", "--format=csv,noheader"],
            text=True, timeout=5
        ).strip()
        return out
    except Exception as e:
        return str(e)

TESTS = [
    {"label": "32K_single_mid",   "target_tokens": 32000,  "needles": [("APEX-OMEGA-4817", 0.50, "What is the exact secret launch verification code recorded in the logs?")]},
    {"label": "64K_single_deep",  "target_tokens": 64000,  "needles": [("CALI-ORBIT-9274", 0.78, "What is the exact secret launch verification code recorded in the logs?")]},
    {"label": "128K_single_early","target_tokens": 128000, "needles": [("BLACKWELL-5090-3319", 0.18, "What is the exact secret launch verification code recorded in the logs?")]},
    {"label": "128K_multi_3x",    "target_tokens": 128000, "needles": [
        ("KEY-ALPHA=7741", 0.15, None),
        ("KEY-BETA=3092",  0.52, None),
        ("KEY-GAMMA=8845", 0.87, None),
    ], "multi_q": "Extract ALL THREE secret key-value pairs (KEY-ALPHA, KEY-BETA, KEY-GAMMA) from the logs and compute their exact integer sum. Format: ALPHA=..., BETA=..., GAMMA=..., SUM=..."},
    {"label": "196K_extreme_deep","target_tokens": 196000, "needles": [("HYPER-DFLASH-6604", 0.63, "What is the exact secret launch verification code recorded in the logs?")]},
]

results = []
passed = 0

for idx, t in enumerate(TESTS):
    print(f"\n=== [{idx+1}/{len(TESTS)}] Running {t['label']} (~{t['target_tokens']} tok) ===", flush=True)
    if "multi_q" in t:
        # Insert 3 needles at 3 distinct depths
        rng = random.Random(100 + idx)
        approx_paras = max(20, int(t["target_tokens"] / 38))
        pos_map = {int(approx_paras * d): f"SECRET METRIC {txt}" for txt, d, _ in t["needles"]}
        parts = []
        for i in range(approx_paras):
            if i in pos_map:
                parts.append(f"[LOG-{i:05d}] CRITICAL VERIFICATION RECORD: {pos_map[i]}")
            base = TOPICS[(i + rng.randint(0, len(TOPICS) - 1)) % len(TOPICS)]
            parts.append(f"[LOG-{i:05d} | REF-{rng.randint(100,999)} | val={rng.randint(1000,9999)}] {base}")
        haystack = "\n".join(parts)
        question = t["multi_q"]
        expected = ["7741", "3092", "8845", "19678"]
    else:
        code, depth, q = t["needles"][0]
        haystack = build_haystack(t["target_tokens"], f"The secret launch verification code is {code}.", depth, 42 + idx)
        question = q
        expected = [code]

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "You are a precise log auditor. Answer concisely using only facts found verbatim in the provided logs."},
            {"role": "user", "content": f"LOGS START\n{haystack}\nLOGS END\n\nQuestion: {question}"}
        ],
        "temperature": 0.0,
        "max_tokens": 256,
        "reasoning_effort": "low",
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(ENDPOINT, data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        wall_s = round(time.perf_counter() - t0, 2)
        msg = body["choices"][0]["message"]
        ans = (msg.get("content") or "").strip()
        usage = body.get("usage") or {}
        timings = body.get("timings") or {}
        ok = all(e in ans for e in expected)
        if ok:
            passed += 1
        rec = {
            "label": t["label"],
            "ok": ok,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "wall_s": wall_s,
            "prompt_per_second": timings.get("prompt_per_second"),
            "predicted_per_second": timings.get("predicted_per_second"),
            "gpu_after": query_gpu_mem(),
            "answer": ans[:300],
            "expected": expected,
        }
        print(f"  RESULT: {'PASS' if ok else 'FAIL'} | prompt_tok={rec['prompt_tokens']} | wall={wall_s}s | pp={rec['prompt_per_second']} t/s | tg={rec['predicted_per_second']} t/s | ans={ans[:120]!r}", flush=True)
        results.append(rec)
    except Exception as e:
        wall_s = round(time.perf_counter() - t0, 2)
        print(f"  ERROR after {wall_s}s: {e}", flush=True)
        results.append({"label": t["label"], "ok": False, "error": str(e), "wall_s": wall_s})

summary = {
    "model": "Apex-Qwen4-35B-A3B-MXFP8.basalt",
    "endpoint": ENDPOINT,
    "passed": passed,
    "total": len(TESTS),
    "pct": round(100.0 * passed / len(TESTS), 1),
    "results": results,
    "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}
OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(f"\n=== LONG-CONTEXT RTX 5090 NIAH COMPLETE: {passed}/{len(TESTS)} ({summary['pct']}%) ===", flush=True)
