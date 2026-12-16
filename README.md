# `unreal36/Apex-Qwen4-35B-A3B` — Open-Source Full-BF16 Post-Training & Autonomous Model Foundry

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-cyan.svg)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/HuggingFace-unreal36%2FApex--Qwen4--35B--A3B-emerald)](https://huggingface.co/unreal36/Apex-Qwen4-35B-A3B)
[![X](https://img.shields.io/badge/X-@KarlMagenDavid-blue)](https://x.com/KarlMagenDavid)

**Built by Karl (`unreal36` / [`@KarlMagenDavid`](https://x.com/KarlMagenDavid))** — an LA general contractor (`Orbit Builders`) by day and indie open-source AI builder by night, working off a single RTX 5090 workstation (`AI90`) + rented H200 bursts.

**`Apex-Qwen4-35B-A3B`** is a **100% open-license, full-stack Full-BF16 post-training** of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B total / 3B active MoE) featuring **Split-Tower TIES/Linear Vision+RL Merging**, **`4K → 8K` Verifiable Async-vLLM RL**, a **custom re-aligned `DFlash 2` speculative drafter (`-23.0%` val loss → up to `776.9 tok/s` on 1× RTX 5090)**, **13-gram decontamination**, **all 6 Day-0 hardware formats**, and a **norm-preserving `-Abliterated` companion twin**.

This repository contains **every raw per-question benchmark JSON, training/eval/merge/DFlash 2/abliteration script, decontamination log, and our reusable [`foundry/SKILL.md`](foundry/SKILL.md) Autonomous Model Foundry Playbook** — zero cherry-picking, zero hidden dips.

![Stock Qwen4-35B-A3B vs Apex-Qwen4-35B-A3B Benchmarks](assets/Apex_Qwen4_35B_A3B_Benchmarks.png)

---

## Every Single Difference: Stock `Qwen4-35B-A3B` vs. `Apex-Qwen4-35B-A3B`

### 1. Official Cloud BF16 Benchmarks (`eval_v3_worldwide.py`, Identical Harness, `seed=42`, `2,009` Tasks)
| Benchmark | Category | Stock `Qwen4-35B-A3B` (BF16) | **`Apex-Qwen4-35B-A3B` (BF16)** | Exact Delta | Honest Take |
|---|---|---:|---:|---:|---|
| **GPQA Diamond** (`198`) | PhD Science Reasoning | `74.24%` (`147/198`) | **`79.80%`** (`158/198`) | **`+5.56%`** | Nearly 80% PhD science from 3B active |
| **ScreenSpot GUI** (`80`) | Native Multimodal UI Clicking | `55.00%` (`44/80`) | **`73.75%`** (`59/80`) | **`+18.75%`** | Full-BF16 10K Vision Tower (`111` tensors) |
| **AIME 2025** (`30`) | Competition Olympiad Math | `50.00%` (`15/30`) | **`56.67%`** (`17/30`) | **`+6.67%`** | `4K → 8K` verifiable RL jump |
| **MBPP+** (`378`) | Sandboxed Python (EvalPlus) | `76.72%` (`290/378`) | **`78.57%`** (`297/378`) | **`+1.85%`** | `+7` extra passing EvalPlus suites |
| **MATH-500** (`500`) | Symbolic Math (SymPy) | `66.40%` (`332/500`) | **`68.00%`** (`340/500`) | **`+1.60%`** | `+8` extra exact symbolic wins |
| **MMLU-Pro** (`294` strat.) | Broad STEM & Knowledge | `79.25%` (`233/294`) | **`79.93%`** (`235/294`) | **`+0.68%`** | Zero knowledge regression (`9→4` loops!) |
| **128K NIAH** (`15`) | Long-Context (32K–128K) | `100.00%` (`15/15`) | **`100.00%`** (`15/15`) | **`0.00%`** | Perfect 100% long-context retention |
| **IFEval** (`250`) | Strict Formatting Constraints | `43.20%` (`108/250`) | `42.40%` (`106/250`) | `-0.80%` | Honest `-2` task tie |
| **HumanEval+** (`164`) | Sandboxed Python (EvalPlus) | **`90.85%`** (`149/164`) | `89.63%` (`147/164`) | `-1.22%` | Honest `-2` task dip (`1→0` loops) |
| **9-Suite Clean Mean** | Unweighted Mean (`1,909` tasks)* | `70.63%` | **`74.31%`** | **`+3.68 pts`** | **Verified upgrade across 9 clean suites** |
| **CJK Language Leaks** (`2,009`) | Unexpected Chinese in EN | `9` (`0.45%`) | **`3` (`0.15%`)** | **`-66.7%`** | 3× cleaner English purity |
| **Repetition Loops** (`2,009`) | Stuck / Repeating Outputs | `19` (`0.95%`) | `22` (`1.10%`) | `+3` loops | Nearly flat (`MMLU-Pro` `9→4`, `IFEval` `4→9`) |
| **Custom `DFlash 2` Alignment** | Held-Out Drafter Val Loss | `1.6779` *(Stock drafter)* | **`1.2911`** *(Apex drafter)* | **`-23.0%`** | 180-step 6×H200 DDP (`754 MB`, 81 tensors) |

*\*Note on LiveCodeBench: `Apex` beat `Stock` (`9/100` vs. `6/100`), omitted from headline mean because our lightweight harness grades stdin/stdout items rather than LeetCode class-method items.*

### 2. Live Local RTX 5090 (32 GB) Proof — `Apex-Qwen4-35B-A3B-MXFP8.basalt`
| Local RTX 5090 Verification | Stock `Qwen4-35B-A3B` | **`Apex-Qwen4-35B-A3B` (`MXFP8`)** | Exact Delta |
|---|---:|---:|---|
| **Zero-Contam 10** *(written post-training)* | `4/10` (`40%`, `22.6s`, `10,627` tok) | **`7/10` (`70%`, `19.3s`, `9,180` tok)** | **`+30.0%`, `-14%` tokens, `17%` faster!** |
| **Real Windows Desktop `computer_use`** | — | **`100/100`** (`51.5s`, **`467.7 tok/s`**) | `11` native vision/click/type calls, `0` hacks |
| **Cold Chrome Sandbox Gauntlet** | `100/100` (`49.8s`, `24` turns) | `85/100` (**`26.1s`**, **`13` turns**, `429 tok/s`) | **`1.91×` faster**, `0%` tool fails; honest `O`/`0` canvas typo |
| **AI90-40 Exec** (`high`) | `29/40` (`72.5%`, `298.2s`) | **`31/40` (`77.5%`, `172.4s`)** | **`+5.0%` & `1.73×` faster** (`10/10` Reasoning, `9/10` Terminal) |
| **Full-Spectrum 40** (`high`) | `38/40` (`95.0%`, `123.0s`) | `37/40` (`92.5%`, **`55.7s`**) | **`2.21×` faster**, `0` loops, `0` CJK, `5/5` on 6/8 axes |
| **Local 280-Task Quant Proof** (`high`) | `239/280` (`85.4%`) | **`242/280` (`86.4%`)** | `HumanEval 75/80 (+6.3%)`, `MBPP 48/60`, `MMLU-STEM 51/60` |
| **Custom `DFlash 2` Peak Speed** | ~488–519 tok/s | **Up to `776.9 tok/s`** *(650 code / 730 2-slot)* | **`77–94%` acceptance**, `0.0 GiB` SSD spill, `0.0%` PCIe |
| **RTX 5090 `52K–244K` NIAH** | Live `262K`-Ctx Stress (`MXFP8`) | — | **`5/5 (100.0%)`** *(up to **`244,414` tok**)* | **`24,089 tok/s` pp!** | `201K` 3-needle sum in `9.8s`; `244K` in `16.5s`, `0.0 GiB` SSD |
| **10-Test Agent/Vision Torture** | 35-Tool, Prompt-Inj, Sycophancy, 4-Img Vision | — | **`10/10 (100.0%)`** in **`15s`** | **`0.0px` GUI center!** | Up to `636 tok/s` vision invoice audit; `531 tok/s` exec TTL-LRU |
| **Abliterated Twin Sanity Gate** | — | **`0/8` refusals, `3/4 → 3/4` IQ** | `52` matrices (L10–35, `max_rel_delta=0.0290`), `0` loops/CJK |

---

## Day-0 Hugging Face Downloads & Hardware Fit Cheat Sheet

| Hardware Tier | Best Format | Footprint | Hugging Face Repo / Copy-Paste Command |
|---|---|---:|---|
| **RTX 5090 (32 GB)** *(Flagship)* | `MXFP8 .basalt` (`48.085 GiB`) | `28.3 GiB` weights / `5.5 GiB` RAM (`0 GiB` SSD) | [`unreal36/Apex-Qwen4-35B-A3B`](https://huggingface.co/unreal36/Apex-Qwen4-35B-A3B) |
| **RTX 5080 / 4090 (24 GB)** | `NVFP4 .basalt` (`35 GB`) or `GGUF Q4_K_M` (`34 GB`) | `~21–23 GB` VRAM | `llama-server -hf unreal36/Apex-Qwen4-35B-A3B-GGUF:Q4_K_M --ctx-size 65536 --flash-attn --jinja` |
| **12–16 GB GPU + DDR5** | `GGUF Q4_K_M` (`34 GB`, MoE offload) | `12–16 GB` VRAM + `22 GB` RAM | `llama-server -hf unreal36/Apex-Qwen4-35B-A3B-GGUF:Q4_K_M -ngl 99 -ot "\.ffn_.*_exps\.=CPU" --ctx-size 65536 --flash-attn --jinja` |
| **Mac Studio (48–64 GB+ Unified)** | `MLX 4-bit` (`30 GB`) / `8-bit` (`56 GB`) | `30–56 GB` Unified | [`unreal36/Apex-Qwen4-35B-A3B-MLX`](https://huggingface.co/unreal36/Apex-Qwen4-35B-A3B-MLX) |
| **H100 / H200 / Server** | `BF16` (`105.8 GiB`) / `FP8` (`75.9 GiB`, `81.4 GB` w/ BF16 PLE) + `dflash2/` | `80–115 GB` VRAM | [`unreal36/Apex-Qwen4-35B-A3B-FP8`](https://huggingface.co/unreal36/Apex-Qwen4-35B-A3B-FP8) |
| **Unrestricted Companion** | Norm-Preserving `BF16` + `MXFP8 .basalt` (`47.794 GiB`) + `GGUF` | `0/8` refusals, `0` IQ drop | [`unreal36/Apex-Qwen4-35B-A3B-Abliterated`](https://huggingface.co/unreal36/Apex-Qwen4-35B-A3B-Abliterated) |

---

## 3 Engineering Lessons From This Build (All Receipts Included)

1. **4-bit QLoRA silently erased 76–86% of MoE DPO/RL deltas on merge:** Switching all 4 stages (SFT → Native Vision → DPO → Async-vLLM RL) to **Full-BF16 FSDP2** (`lora_merge_aware: bf16`) kept **`99.1%` SFT** and **`99.9%` Vision** deltas intact.
2. **Joint Vision training boosted ScreenSpot `+28.8%`… and crashed MMLU-Pro `-14%`:** Solved with **Split-Tower TIES/Linear Hybrid Merging** (`100%` of our Full-BF16 `visual.*` Vision Tower + hybrid TIES/Linear `4K→8K` RL LLM backbone) — turning `-14%` into **`+5.56%` GPQA Diamond (`79.80%`), `+18.75%` ScreenSpot (`73.75%`), `+6.67%` AIME 2025, `+1.85%` MBPP+, `+1.60%` MATH-500, `+0.68%` MMLU-Pro, `100%` 128K NIAH, and `-67%` CJK leaks**.
3. **Patched TRL `AsyncGRPOTrainer` Step-2 deadlock + Custom `DFlash 2` Re-Alignment:** Fixed `_fits_token_allowance()` queue starvation under truncation/zero-variance dropping, and re-aligned `DFlash 2` via Qwen4's exact `layers[l+1].attn_hyper_connection` tap (`-23.0%` val loss in `110.9s` on 6× H200 → **`776.9 tok/s`** peak on 1× RTX 5090!).

---

## Repository Layout

- [`foundry/SKILL.md`](foundry/SKILL.md) — **Autonomous Model Foundry Playbook**: drop this directly into your coding agent (Hermes, Claude Code, Cursor, OpenCode, or `Apex-Qwen4-35B-A3B` itself!) so it can autonomously train, audit, Split-Tower rescue, re-align `DFlash 2`, pack 6 formats, and benchmark future open models.
- [`eval/`](eval/) — Every verified raw per-question JSON receipt (`stock_bf16/`, `apex_bf16/`, `rtx5090_mxfp8/`).
- [`scripts/`](scripts/) — Clean reproducible scripts for 13-gram decontamination, verifiable RL rewards, Split-Tower merging, `DFlash 2` distillation, norm-preserving Qwen4 abliteration, Block-128 E4M3 FP8 quantization, and 10-suite benchmarking.
- [`assets/`](assets/) — Publication-grade benchmark chart & banner graphics.

## License & Attribution
- **License:** [Apache 2.0](LICENSE)
- **Base Model:** Alibaba Qwen Team (`Qwen/Qwen4-35B-A3B`, Apache 2.0)
- **Open Stack:** Axolotl, TRL, vLLM, Basalt, `llama.cpp`, MLX, NVIDIA (`OpenCodeReasoning`, `Nemotron`), OpenThoughts, SWE-smith, OpenR1, AllenAI (`Tulu-3`), Hermes, WaveUI / OS-Atlas.
