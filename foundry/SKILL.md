---
name: autonomous-model-foundry
description: End-to-end Full-BF16 post-training, split-tower multimodal rescue, verifiable CISPO/DAPO RL, custom DFlash 2 speculative drafter re-alignment, 13-gram decontamination, multi-format Day-0 packing (BF16, MXFP8/NVFP4 .basalt, FP8, GGUF, MLX, norm-preserving Abliterated), and reproducible benchmarking playbook for open-weight MoE & VLM models.
---

# AI90 Autonomous Model Foundry — Operator Playbook

This skill encodes the battle-tested, zero-BS engineering methodology developed by **Karl (`unreal36`)** to build **`Apex-Qwen4-35B-A3B`** (`+18.75%` ScreenSpot GUI Vision with `54%` fewer tokens, `83.84%` 3-seed GPQA Diamond, `80.41%` official `lm-eval` IFEval with `-16.8%` tokens & `1.27×` speedup, `100%` 244K NIAH, custom `DFlash 2` `-23.0%` val loss → up to `776.9 tok/s` on a single RTX 5090).

Use this playbook whenever you are tasked with autonomously training, auditing, merging, aligning, quantizing, benchmarking, or publishing an open-weight model.

---

## 0. Non-Negotiable Engineering Rules

1. **Zero 4-Bit QLoRA for Flagship MoE Runs:** Always train in native **BF16** (high-rank `r=64–128` BF16 LoRA or full-parameter FSDP2) so `>98%` of deltas survive merge cleanly with zero quantization-erasure drift.
2. **Strict Cost & Zero-Idle Multi-GPU Discipline:**
   - Provision a persistent 1 TB Network Volume in the target multi-GPU region FIRST.
   - Run all dataset prep, 13-gram decontamination, weight souping, multi-format packing, and 10 Gbps Hugging Face uploads on a cheap 1-GPU/CPU pod — NEVER idle an 8×/6× H200 pod!
   - Maintain a hard `>=$40` safety buffer before launching multi-GPU phases, log cumulative spend at every phase boundary, and terminate GPU pods + Network Volume (`$0.00/hr`) the moment uploads & SHA-256 pulls are verified.
3. **100% Open-License Clean + Strict 13-Gram Decontamination:**
   - Only ingest MIT / Apache 2.0 / CC-BY-4.0 datasets and open-weight teachers (zero closed-model ToS risk).
   - Run normalized 13-gram exact hash (`>=2` overlapping 13-grams) + 100-char prefix filtering against **every** reported text benchmark (including `GPQA Diamond` and **both** `AIME 2025` Parts I & II, not just Part I) BEFORE training, and publish `decontamination_report.json` with exact coverage disclosures (including image-based suites like `ScreenSpot` that cannot be checked via text n-grams alone).
4. **Scientific Gate & Clean Eval Parity (Zero Blind Merges, Zero Prompt Confounds):**
   - **Never tune merge ratios on the reported test sets:** Use a strictly held-out validation split for Phase 5 checkpoint/soup selection, separate from the final reported benchmarks.
   - **Pass `reasoning_effort` strictly through the official API parameter**, never as a custom system-prompt line (which only the fine-tuned model responds to and silently under-allocates Stock's thinking budget).
   - **Use official evaluators + multi-seed runs** (`lm-eval` for IFEval, `>=3` seeds with paired bootstrap 95% CIs on small sets like `AIME 2025` and `GPQA Diamond`).
   - Always keep Hugging Face repos `private=True` until all local hardware telemetry, benchmark tables, and Model Cards are verified and the human approves flipping public.

---

## 1. Phase-by-Phase Execution Architecture

### Phase 0 — Error-Guided Multi-Teacher Distillation & Decontamination (Cheap Pod / Local GPU)
- Run a diagnostic failure sweep on the base model to isolate exact misses (e.g., hard DP/automata with strict runtime complexity caps, Olympiad math, large-schema 25–40-tool JSON calling, multi-turn SWE failure→diagnosis→pivot traces, pandas/SQL data audits, negative-constraint IFEval, anti-sycophancy).
- Gate every synthetic or teacher trace through deterministic verification (real Python unit tests with `<=3s` timeouts, SymPy exact checks, strict JSON-schema validators).
- **CRITICAL REASONING RULE:** Never let `>25%` of SFT turns carry empty `reasoning_content=""` if the base model is a hybrid thinking model — empty reasoning traces suppress `<think>` chains and regress STEM/math reasoning!
- Run `decontaminate_v3.py` across SFT, DPO, and RL datasets and archive `decontamination_report.json`.

### Phase 1 — Full-BF16 Balanced SFT (Multi-GPU H200, FSDP2)
- Target mix (`35K–50K` rows):
  - `30%` Hard algorithmic coding (single self-contained ```python``` block hygiene, explicit imports, zero raw `>>>` doctests)
  - `20%` Multi-turn SWE & agentic debugging (`10–40` turns, noisy stack traces, failure→pivot recovery)
  - `20%` PhD STEM & Olympiad math (`>=20%` mandatory to prevent MMLU-Pro / GPQA narrowing!)
  - `15%` Strict large-schema tool calling (`20–40` tools) + negative-constraint IFEval + craft voice
  - `15%` Long-context (`16K–32K`) + official effort calibration (`off` / `low` / `high` / `xhigh`)
- **Step 5–10 Health Audit:** Check `nvidia-smi` and training logs at step 5–10; verify `95–100%` GPU util and `0` `expandable_segments` allocator-flush stalls!

### Phase 2 — Full-BF16 Native Vision & GUI Grounding
- Train the native vision tower + projector on `10K–15K` hybrid DOM + pure visual `[0–1000]` desktop/browser GUI grounding & visual-only slide OCR examples.
- **Keep `stage2_merged` archived** so its `model.visual.*` tower can be surgically isolated in Phase 5!

### Phase 3 — Full-BF16 Contrastive DPO
- Pair verified passing solutions against the model's own actual near-miss failures on the exact same prompts, plus anti-sycophancy, prompt-injection defense, autonomous persistence vs. safety-gate handoff, and zero-overthink `off`/`low` effort pairs.

### Phase 4 — Two-Stage Verifiable Async-vLLM CISPO/DAPO RL (`4K → 8K`)
- **Stage 4A (`4K` completion cap):** Coding + strict single-block Python hygiene + runtime complexity timeouts + tool-schema validation + `-0.5` unexpected CJK penalty + `3×` hard-frontier upweighting (`skip_zero_advantage_batches: true`, `mask_truncated_completions: true`).
- **Stage 4B (`8K` completion cap):** Deep long-chain reasoning push on hardest Olympiad math, DP/graph algorithms, and multi-step SWE traces.

### Phase 5A — Surgical Split-Tower Hybrid Rescue & Gated Soup
- **Architecture Insight:** In multimodal VLMs like `Qwen4-35B-A3B`, `model.visual.*` is cleanly decoupled from `language_model.*`.
- If raw post-training regresses STEM/coding (`MMLU-Pro` / `HumanEval+`), run a fast 4-GPU stage X-ray (`stage1`, `stage2`, `stage3`, `stage4`) to pinpoint the culprit stage, then sweep **Split-Tower Merges**:
  - Lock `100%` of the strongest Vision checkpoint's `model.visual.*` weights.
  - Sweep `language_model.*` blends between Stock BF16 and the RL checkpoint (`Linear`, `Top-K TIES`, and `50/50 Linear + Top-25%-TIES` hybrid).
  - Promote ONLY the candidate with **zero STEM regression** AND simultaneous Vision + Reasoning gains!

### Phase 5B — Custom Re-Aligned DFlash 2 Speculative Drafter (`~2 min` on Multi-GPU)
- Always re-align the speculative drafter onto the final winning BF16 weights so post-training never hurts local decode speed!
- **Qwen4 Architecture Taps:** Extract exact 2048-wide residual streams from `layers[l+1].attn_hyper_connection` (`out[0]`, `l ∈ {19, 23, 27, 31, 35}`) + final `model(...).last_hidden_state` (`verifier_norm = nn.Identity()`). Disable `torch._dynamo` and use `sdpa` + `torch.no_grad()` (not `inference_mode`) for clean autograd.
- Gate on held-out validation loss strictly dropping (`-20%+` target; `Apex` achieved `-23.0%` in `110.9s`).

### Phase 6 — Official Benchmark Suite (Same-Session API-Parameter Parity)
- Evaluate all target suites using **official evaluators** (`lm-eval` for `IFEval`, EvalPlus for `HumanEval+`/`MBPP+`, official `LiveCodeBench`, multi-seed `GPQA Diamond` & `AIME 2025`, `MATH-500`, `MMLU-Pro`, `ScreenSpot GUI`, `128K NIAH`) plus automated **CJK-leak**, **repetition-loop**, and **avg completion-token** parity checks against Stock using identical API `reasoning_effort` parameters and `max_tokens`.
- **IMMEDIATELY TERMINATE** the multi-GPU pod once Phase 6 completes and raw JSONs are backed up locally!

### Phase 7 — Day-0 6-Format Drop + Norm-Preserving Abliterated Twin + Local Hardware Proof (Cheap 1-GPU Pod)
1. **Universal `.basalt` Header Compatibility:** Set `VERSION = 2` in `basalt/tools/model_file.py` for single-file `.basalt` packs so BOTH `basalt v0.7.3` and `v0.7.4+` load them cleanly.
2. **Pack All 6 Formats:**
   - BF16 Safetensors + standalone custom `dflash2/` + `benchmarks/`
   - Blackwell `MXFP8.basalt` (`--experts-mxfp8 0-39 --dense-q8-0 --ple-q iq4_nl --head-i8 --drafter ...`)
   - Blackwell `NVFP4.basalt` (24 GB GPUs + custom drafter)
   - Official Block-128 E4M3 `FP8` (vLLM / SGLang bit-compatible)
   - `GGUF` (`Q4_K_M`, `Q6_K`, `Q8_0` + `mmproj` + `mtp` + `SHA256SUMS.txt`)
   - Apple Silicon `MLX` (`4-bit` & `8-bit` via `mlx_vlm convert`)
3. **Phase 7B Companion Abliterated Twin:** Norm-preserving orthogonal projection along `layers[i].attn_hyper_connection` (`out[0]`), gated on `0%` benign-sensitive refusals + `0` IQ collapse + `0` CJK/loop regression, packed to BF16 + MXFP8 `.basalt` + GGUF in a separate `-Abliterated` repo.
4. **Fast Local Pull & Cloud Teardown:** Pull `.basalt` packs via token-gated 16-stream HTTPS range server (`pull_basalt_16x.py`), verify SHA-256, verify all private HF repos via `HfApi().list_repo_files()`, and **permanently terminate the pod AND delete the Network Volume (`$0.00/hr`)**.
5. **Local Workstation Proof:** Verify live RTX 5090 tok/s, DFlash 2 acceptance, `0.0 GiB` SSD spill, `reasoning_effort` scaling, zero-quant-loss benchmarks, brand-new post-training Zero-Contam tasks, and real Cold Desktop `computer_use` + Browser Gauntlets before flipping repos public!
