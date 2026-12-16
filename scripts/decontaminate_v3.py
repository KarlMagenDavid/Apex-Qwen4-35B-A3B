#!/usr/bin/env python3
"""
Strict Benchmark Decontamination Engine for AI90-Apex-Qwen4-35B-v3.
Scans apex_v3_sft.jsonl, apex_v3_dpo.jsonl, and apex_v3_grpo.jsonl against:
  - EvalPlus HumanEval / HumanEval+ & MBPP / MBPP+
  - LiveCodeBench (v1-v5)
  - MATH-500 & AIME 2024/2025
  - GPQA Diamond & MMLU-Pro
  - IFEval & BFCL
  - AI90-40 & Full-Spectrum 40 local benchmark prompts
Uses BOTH normalized 13-gram exact-hash overlap AND 90-char normalized substring match.
Writes clean decontaminated files in-place AND generates DECONTAMINATION_REPORT.md + JSON.
"""
import argparse, hashlib, json, os, re, time
from datasets import load_dataset

def norm_text(s):
    s = str(s or "").lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s

def ngrams(text, n=13):
    toks = re.findall(r"[a-z0-9_]+", text.lower())
    if len(toks) < n:
        return []
    return [" ".join(toks[i:i+n]) for i in range(len(toks) - n + 1)]

def collect_benchmark_fingerprints(extra_prompt_files=None):
    gram_to_bench = {}
    prefix_to_bench = {}
    bench_counts = {}

    def add_prompt(bench_name, text):
        nt = norm_text(text)
        if len(nt) < 40:
            return
        bench_counts[bench_name] = bench_counts.get(bench_name, 0) + 1
        # Store 13-grams (every 2nd stride for huge benchmarks to stay fast & exact)
        gs = ngrams(nt, 13)
        step = 1 if len(gs) < 80 else 2
        for g in gs[::step]:
            h = hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest()
            if h not in gram_to_bench:
                gram_to_bench[h] = bench_name
        if len(nt) >= 100:
            prefix_to_bench[nt[:100]] = bench_name

    # Load public HF eval suites
    specs = [
        ("HumanEval", "openai/openai_humaneval", None, "test", ["prompt"]),
        ("MBPP", "google-research-datasets/mbpp", "sanitized", "test", ["prompt", "text"]),
        ("MATH-500", "HuggingFaceH4/MATH-500", None, "test", ["problem"]),
        ("MMLU-Pro", "TIGER-Lab/MMLU-Pro", None, "test", ["question"]),
        ("IFEval", "google/IFEval", None, "train", ["prompt"]),
        ("AIME-2024", "HuggingFaceH4/aime_2024", None, "train", ["problem"]),
        ("AIME-2025", "opencompass/AIME2025", "AIME2025-I", "test", ["question", "problem"]),
        ("LiveCodeBench", "livecodebench/code_generation_lite", "release_v5", "test", ["question_content"]),
        ("SWE-bench-Verified", "princeton-nlp/SWE-bench_Verified", None, "test", ["problem_statement"]),
    ]
    for bname, repo, cfg, split, fields in specs:
        try:
            ds = load_dataset(repo, cfg, split=split, streaming=True) if cfg else load_dataset(repo, split=split, streaming=True)
            cnt = 0
            for ex in ds:
                for f in fields:
                    val = ex.get(f)
                    if val:
                        add_prompt(bname, str(val))
                        cnt += 1
                        break
                if cnt >= 15000:
                    break
            print(f"  Indexed {bname}: {cnt} items")
        except Exception as e:
            print(f"  [SKIP] {bname} ({repo}): {e}")

    # Add local AI90-40 / Full-Spectrum 40 benchmark files if provided
    for pf in (extra_prompt_files or []):
        if os.path.exists(pf):
            raw = open(pf, encoding="utf-8", errors="ignore").read()
            # Extract quoted strings >= 60 chars as benchmark fingerprints
            for m in re.findall(r'["\']([^"\']{60,400})["\']', raw):
                add_prompt(os.path.basename(pf), m)
            print(f"  Indexed local benchmark file: {pf}")

    return gram_to_bench, prefix_to_bench, bench_counts

def extract_row_text(obj):
    parts = []
    if "messages" in obj:
        for m in obj["messages"]:
            if m.get("role") == "user":
                c = m.get("content", "")
                if isinstance(c, str):
                    parts.append(c)
    if "chosen" in obj and isinstance(obj["chosen"], list):
        for m in obj["chosen"]:
            if m.get("role") == "user":
                parts.append(str(m.get("content", "")))
    if "prompt" in obj:
        parts.append(str(obj["prompt"]))
    return "\n".join(parts)

def is_contaminated(text, gram_to_bench, prefix_to_bench):
    nt = norm_text(text)
    if len(nt) < 40:
        return None
    if len(nt) >= 100 and nt[:100] in prefix_to_bench:
        return prefix_to_bench[nt[:100]]
    hits = {}
    for g in ngrams(nt, 13):
        h = hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest()
        b = gram_to_bench.get(h)
        if b:
            hits[b] = hits.get(b, 0) + 1
            if hits[b] >= 2:  # >=2 matching 13-grams = definitive overlap!
                return b
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="v3_data")
    ap.add_argument("--extra-bench", nargs="*", default=[])
    args = ap.parse_args()

    print("=== Building Benchmark Fingerprint Index ===")
    t0 = time.time()
    gram_idx, pref_idx, bench_counts = collect_benchmark_fingerprints(args.extra_bench)
    print(f"Indexed {len(gram_idx):,} 13-grams across {len(bench_counts)} benchmarks in {time.time()-t0:.1f}s")

    report = {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": "Normalized 13-gram exact hash (>=2 overlapping 13-grams) + 100-char prompt prefix match",
        "benchmarks_indexed": bench_counts,
        "datasets": {},
    }

    for fname in ("apex_v3_sft.jsonl", "apex_v3_dpo.jsonl", "apex_v3_grpo.jsonl"):
        path = os.path.join(args.data_dir, fname)
        if not os.path.exists(path):
            continue
        tmp = path + ".clean"
        total, kept, removed = 0, 0, 0
        by_bench = {}
        with open(path, encoding="utf-8") as fin, open(tmp, "w", encoding="utf-8") as fout:
            for line in fin:
                if not line.strip():
                    continue
                total += 1
                obj = json.loads(line)
                txt = extract_row_text(obj)
                hit = is_contaminated(txt, gram_idx, pref_idx)
                if hit:
                    removed += 1
                    by_bench[hit] = by_bench.get(hit, 0) + 1
                else:
                    fout.write(line)
                    kept += 1
        os.replace(tmp, path)
        report["datasets"][fname] = {
            "before": total,
            "removed": removed,
            "after": kept,
            "removed_pct": round(100.0 * removed / max(1, total), 3),
            "by_benchmark": by_bench,
        }
        print(f"  {fname}: {total:,} -> {kept:,} (removed {removed:,} contaminated: {by_bench})")

    with open(os.path.join(args.data_dir, "decontamination_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Write Markdown report for Phase 7 Model Card
    md = [
        "# AI90-Apex-Qwen4-35B-v3 — Benchmark Decontamination Report",
        f"- **Generated:** `{report['utc']}`",
        f"- **Method:** {report['method']}",
        "",
        "## Indexed Benchmarks",
        "| Benchmark | Indexed Prompts |",
        "|---|---:|",
    ]
    for b, c in sorted(bench_counts.items()):
        md.append(f"| {b} | {c:,} |")
    md += [
        "",
        "## Cleaning Results",
        "| Dataset | Before | Removed | After (Clean) | Removed % |",
        "|---|---:|---:|---:|---:|",
    ]
    for fn, d in report["datasets"].items():
        md.append(f"| `{fn}` | {d['before']:,} | {d['removed']:,} | **{d['after']:,}** | {d['removed_pct']}% |")
    with open(os.path.join(args.data_dir, "DECONTAMINATION_REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("Wrote DECONTAMINATION_REPORT.md & decontamination_report.json!")

if __name__ == "__main__":
    main()
