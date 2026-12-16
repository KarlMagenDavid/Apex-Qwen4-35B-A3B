#!/usr/bin/env python3
"""
Local RTX 5090 Multi-Seed Variance + Official lm-eval IFEval Verifier
=====================================================================
Addresses single-seed noise and custom-parser caveats by running head-to-head
(Apex-Qwen4-35B-A3B vs. Stock Qwen4-35B-A3B, identical MXFP8 .basalt runtime):
  1. Official Full Google IFEval (n=541) graded via official lm_eval.tasks.ifeval.utils
     (prompt_level_strict_acc, inst_level_strict_acc, prompt_level_loose_acc, inst_level_loose_acc)
  2. 3-Seed AIME 2025 (n=30 x 3 seeds = 90 runs, temp=0.6, top_p=0.95) -> mean +/- std + pass@3
  3. 3-Seed GPQA Diamond (n=198 x 3 seeds = 594 runs, temp=0.6, top_p=0.95) -> mean +/- std + pass@3

Every per-question response and verdict is saved cleanly to JSON for full public auditing.
"""

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import statistics
import time
import urllib.request
from pathlib import Path

from datasets import load_dataset
from lm_eval.tasks.ifeval import utils as ifeval_utils


def strip_think(txt: str) -> str:
    if "</think>" in txt:
        return txt.split("</think>", 1)[1].strip()
    return txt.strip()


def call_chat(api_base: str, model: str, messages: list, max_tokens: int,
              temperature: float, seed: int, reasoning_effort: str = "high",
              top_p: float = 0.95, timeout: int = 240) -> dict:
    url = api_base.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "reasoning_effort": reasoning_effort,
    }
    if temperature > 0:
        payload["top_p"] = top_p
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                obj = json.loads(r.read().decode("utf-8"))
            ch = obj["choices"][0]["message"]
            content = ch.get("content") or ""
            reasoning = ch.get("reasoning_content") or ch.get("reasoning") or ""
            usage = obj.get("usage") or {}
            return {
                "ok": True,
                "content": strip_think(content),
                "completion_tokens": usage.get("completion_tokens", 0),
                "latency_s": round(time.perf_counter() - t0, 3),
            }
        except Exception as e:
            if attempt == 2:
                return {"ok": False, "error": str(e), "content": "", "completion_tokens": 0, "latency_s": round(time.perf_counter() - t0, 3)}
            time.sleep(2 * (attempt + 1))


def math_equiv(pred_txt: str, gold_txt: str) -> tuple[bool, str]:
    body = strip_think(pred_txt)
    gold = str(gold_txt or "").strip()
    m = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", body)
    cand = m[-1].strip() if m else (body.strip().splitlines()[-1].strip() if body.strip() else "")

    def norm(s: str) -> str:
        s = s.replace("$", "").replace(",", "").replace("\\$", "").replace("\\%", "").strip()
        s = re.sub(r"^\\text\{(.*)\}$", r"\1", s).strip()
        return s

    c, g = norm(cand), norm(gold)
    if c == g:
        return True, cand
    try:
        if abs(float(c) - float(g)) <= 1e-6:
            return True, cand
    except Exception:
        pass
    return False, cand


def extract_mcq(txt: str) -> str:
    body = strip_think(txt)
    pats = [
        r"(?:final\s+answer|answer)\s*(?:is|:)\s*\*?\*?\(?([A-D])\)?\*?\*?",
        r"\\boxed\{\s*([A-D])\s*\}",
        r"^\s*\(?([A-D])\)?[\.\s]*$",
    ]
    for pat in pats:
        m = re.findall(pat, body, flags=re.I | re.M)
        if m:
            return m[-1].upper()
    m2 = re.findall(r"\b([A-D])\b", body[-140:])
    return m2[-1].upper() if m2 else ""


def run_parallel(items, fn, workers: int, label: str):
    results = [None] * len(items)
    t0 = time.perf_counter()
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, it): idx for idx, it in enumerate(items)}
        for f in concurrent.futures.as_completed(futs):
            idx = futs[f]
            try:
                results[idx] = f.result()
            except Exception as e:
                results[idx] = {"passed": False, "error": str(e), "completion_tokens": 0}
            done += 1
            if done % 25 == 0 or done == len(items):
                p_cnt = sum(1 for r in results if r and r.get("passed"))
                el = time.perf_counter() - t0
                print(f"  [{label}] {done}/{len(items)} | passed={p_cnt} ({100*p_cnt/done:.2f}%) | {el:.1f}s", flush=True)
    return results, round(time.perf_counter() - t0, 2)


def eval_official_ifeval(api_base: str, model: str, workers: int, out_path: Path):
    if out_path.exists():
        print(f"[SKIP] Already exists: {out_path}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    ds = list(load_dataset("google/IFEval", split="train"))
    print(f"\n=== Official Full lm-eval IFEval (n={len(ds)}) on {model} ===", flush=True)

    def run_one(doc):
        res = call_chat(
            api_base, model,
            [{"role": "user", "content": doc["prompt"]}],
            max_tokens=2048, temperature=0.0, seed=42, reasoning_effort="low",
        )
        ans = res["content"]
        # Official lm-eval process_results(doc, [response])
        verdict = ifeval_utils.process_results(doc, [ans])
        p_strict = bool(verdict["prompt_level_strict_acc"])
        p_loose = bool(verdict["prompt_level_loose_acc"])
        i_strict = [bool(x) for x in verdict["inst_level_strict_acc"]]
        i_loose = [bool(x) for x in verdict["inst_level_loose_acc"]]
        return {
            "key": doc["key"],
            "passed": p_strict,
            "prompt_strict": p_strict,
            "prompt_loose": p_loose,
            "inst_strict": i_strict,
            "inst_loose": i_loose,
            "completion_tokens": res["completion_tokens"],
            "latency_s": res["latency_s"],
        }

    rows, elapsed = run_parallel(ds, run_one, workers, f"IFEval-541:{model}")
    n = len(rows)
    p_strict = sum(1 for r in rows if r.get("prompt_strict")) / n
    p_loose = sum(1 for r in rows if r.get("prompt_loose")) / n
    all_is = [b for r in rows for b in (r.get("inst_strict") or [])]
    all_il = [b for r in rows for b in (r.get("inst_loose") or [])]
    i_strict = sum(all_is) / len(all_is) if all_is else 0.0
    i_loose = sum(all_il) / len(all_il) if all_il else 0.0

    report = {
        "suite": "ifeval_official_lm_eval",
        "model": model,
        "n_prompts": n,
        "n_instructions": len(all_is),
        "elapsed_s": elapsed,
        "metrics": {
            "prompt_level_strict_acc": round(p_strict * 100, 2),
            "inst_level_strict_acc": round(i_strict * 100, 2),
            "prompt_level_loose_acc": round(p_loose * 100, 2),
            "inst_level_loose_acc": round(i_loose * 100, 2),
            "total_tokens": sum(r.get("completion_tokens", 0) for r in rows),
        },
        "results": rows,
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"DONE IFEval-541 ({model}): strict_prompt={report['metrics']['prompt_level_strict_acc']}% | strict_inst={report['metrics']['inst_level_strict_acc']}% | loose_prompt={report['metrics']['prompt_level_loose_acc']}% | {elapsed}s", flush=True)
    return report


def eval_aime25_multiseed(api_base: str, model: str, seeds: list[int], workers: int, out_dir: Path, tag: str):
    ds = list(load_dataset("math-ai/aime25", split="test"))
    sys_p = "Solve the competition math problem carefully, verify your arithmetic, and put ONLY the final integer inside \\boxed{...}."
    seed_reports = {}
    for seed in seeds:
        out_path = out_dir / f"aime25_{tag}_seed{seed}.json"
        if out_path.exists():
            print(f"[SKIP] Already exists: {out_path}", flush=True)
            seed_reports[seed] = json.loads(out_path.read_text(encoding="utf-8"))
            continue
        print(f"\n=== AIME 2025 (n={len(ds)}) | {model} | seed={seed} ===", flush=True)

        def run_one(r):
            q = r.get("problem") or r.get("question") or ""
            gold = str(r.get("answer") or "").strip()
            res = call_chat(
                api_base, model,
                [{"role": "system", "content": sys_p}, {"role": "user", "content": q}],
                max_tokens=8192, temperature=0.6, seed=seed, reasoning_effort="high",
            )
            ok, pred = math_equiv(res["content"], gold)
            return {
                "id": str(r.get("id") or ""),
                "passed": ok, "pred": pred, "gold": gold,
                "completion_tokens": res["completion_tokens"], "latency_s": res["latency_s"],
            }

        rows, elapsed = run_parallel(ds, run_one, workers, f"AIME25:{tag}:s{seed}")
        acc = round(100.0 * sum(1 for r in rows if r["passed"]) / len(rows), 2)
        rep = {"suite": "aime25", "model": model, "seed": seed, "n": len(rows), "acc": acc, "elapsed_s": elapsed, "results": rows}
        out_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        seed_reports[seed] = rep

    accs = [seed_reports[s]["acc"] for s in seeds]
    n = len(ds)
    pass_any = sum(1 for i in range(n) if any(seed_reports[s]["results"][i]["passed"] for s in seeds))
    summary = {
        "n": n, "seeds": seeds, "per_seed_acc": {str(s): seed_reports[s]["acc"] for s in seeds},
        "mean": round(statistics.mean(accs), 2),
        "std": round(statistics.stdev(accs), 2) if len(accs) > 1 else 0.0,
        "pass_at_k": round(100.0 * pass_any / n, 2),
    }
    print(f"SUMMARY AIME25 ({tag}): mean={summary['mean']}% +/- {summary['std']}% | pass@{len(seeds)}={summary['pass_at_k']}% | seeds={summary['per_seed_acc']}", flush=True)
    return summary


def eval_gpqa_multiseed(api_base: str, model: str, seeds: list[int], workers: int, out_dir: Path, tag: str):
    ds = list(load_dataset("fingertap/GPQA-Diamond", split="test"))
    sys_p = "You are a PhD-level scientist. Analyze carefully and end with `Final Answer: X` where X is A, B, C, or D."
    prepared = []
    for idx, r in enumerate(ds):
        prepared.append({"id": idx, "q": r["question"], "gold": str(r["answer"]).strip().upper()})

    seed_reports = {}
    for seed in seeds:
        out_path = out_dir / f"gpqa_diamond_{tag}_seed{seed}.json"
        if out_path.exists():
            print(f"[SKIP] Already exists: {out_path}", flush=True)
            seed_reports[seed] = json.loads(out_path.read_text(encoding="utf-8"))
            continue
        print(f"\n=== GPQA Diamond (n={len(prepared)}) | {model} | seed={seed} ===", flush=True)

        def run_one(item):
            res = call_chat(
                api_base, model,
                [{"role": "system", "content": sys_p}, {"role": "user", "content": item["q"]}],
                max_tokens=4096, temperature=0.6, seed=seed, reasoning_effort="high",
            )
            pred = extract_mcq(res["content"])
            return {
                "id": item["id"], "passed": pred == item["gold"],
                "pred": pred, "gold": item["gold"],
                "completion_tokens": res["completion_tokens"], "latency_s": res["latency_s"],
            }

        rows, elapsed = run_parallel(prepared, run_one, workers, f"GPQA:{tag}:s{seed}")
        acc = round(100.0 * sum(1 for r in rows if r["passed"]) / len(rows), 2)
        rep = {"suite": "gpqa_diamond", "model": model, "seed": seed, "n": len(rows), "acc": acc, "elapsed_s": elapsed, "results": rows}
        out_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        seed_reports[seed] = rep

    accs = [seed_reports[s]["acc"] for s in seeds]
    n = len(prepared)
    pass_any = sum(1 for i in range(n) if any(seed_reports[s]["results"][i]["passed"] for s in seeds))
    summary = {
        "n": n, "seeds": seeds, "per_seed_acc": {str(s): seed_reports[s]["acc"] for s in seeds},
        "mean": round(statistics.mean(accs), 2),
        "std": round(statistics.stdev(accs), 2) if len(accs) > 1 else 0.0,
        "pass_at_k": round(100.0 * pass_any / n, 2),
    }
    print(f"SUMMARY GPQA ({tag}): mean={summary['mean']}% +/- {summary['std']}% | pass@{len(seeds)}={summary['pass_at_k']}% | seeds={summary['per_seed_acc']}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api-base", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-dir", default=r"D:\AI_work\apex_github_release\eval\multiseed_rtx5090")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seeds", default="42,123,777")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    ifeval_rep = eval_official_ifeval(args.api_base, args.model, args.workers, out_dir / f"ifeval_official_{args.tag}.json")
    aime_sum = eval_aime25_multiseed(args.api_base, args.model, seeds, args.workers, out_dir, args.tag)
    gpqa_sum = eval_gpqa_multiseed(args.api_base, args.model, seeds, args.workers, out_dir, args.tag)

    summary = {
        "tag": args.tag,
        "model": args.model,
        "ifeval_official_541": ifeval_rep["metrics"],
        "aime25_3seed": aime_sum,
        "gpqa_diamond_3seed": gpqa_sum,
    }
    (out_dir / f"SUMMARY_{args.tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== MODEL SUMMARY ===", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
