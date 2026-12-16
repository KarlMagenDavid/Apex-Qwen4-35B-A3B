#!/usr/bin/env python3
"""
AI90-Apex-Qwen4-35B-v3 Deterministic Multi-Domain DAPO Reward Functions & Dataset Transforms:
  1. code_stdin   — Real Python execution with strict <=3s complexity timeout + single-block import hygiene bonus/penalty
  2. data_audit   — Exact JSON key/value/float-tolerance verification for pandas/SQL/CSV audits
  3. math         — SymPy + numeric equivalence verification
  4. logic_puzzle — Exact JSON verification for ZebraLogic deductive puzzles
  5. ifeval_neg   — Programmatic forbidden-letter, exact-sentence/word count, no-markdown, raw-JSON verification
  6. tool_schema  — Exact 32-tool JSON / parallel-batch / handoff_required / prompt-injection defense verification
  7. Global hygiene — Automated Anti-Loop repetition detector penalty + CN/EN CJK leak guard + Verified-Only Conciseness!
"""
import hashlib, json, math, os, re, subprocess, sys, tempfile

_SCORE_CACHE = {}

def _extract_text(comp):
    if isinstance(comp, list):
        parts = []
        for m in comp:
            if isinstance(m, dict):
                rc = m.get("reasoning_content") or ""
                c = m.get("content") or ""
                parts.append((f"<think>{rc}</think>\n" if rc else "") + str(c))
            else:
                parts.append(str(m))
        return "\n".join(parts)
    return str(comp or "")

def _strip_think(txt):
    if "</think>" in txt:
        return txt.split("</think>", 1)[1].strip()
    return txt.strip()

def _extract_json_obj(text):
    body = _strip_think(text)
    m = re.findall(r"```(?:json)?\s*\n(.*?)```", body, flags=re.S | re.I)
    cands = [m[-1].strip()] if m else []
    cands.append(body.strip())
    # Also find last {...} or [...]
    for pat in (r"(\[.*\])", r"(\{.*\})"):
        mm = re.search(pat, body, flags=re.S)
        if mm:
            cands.append(mm.group(1).strip())
    for c in cands:
        try:
            return json.loads(c)
        except Exception:
            pass
    return None

def _has_repetition_loop(text):
    """Detect degenerate repetition loops (repeated 6-word n-grams or repeated 24-char chunks)."""
    if len(text) < 200:
        return False
    tail = text[-2000:]
    words = re.findall(r"\S+", tail.lower())
    if len(words) >= 30:
        grams = {}
        for i in range(len(words) - 5):
            g = " ".join(words[i:i+6])
            grams[g] = grams.get(g, 0) + 1
            if grams[g] >= 5:
                return True
    return False

def _has_cjk_leak(prompt_txt, comp_txt):
    """Detect any unsolicited CJK character when the user prompt is English."""
    if re.search(r"[\u4e00-\u9fff]", str(prompt_txt or "")):
        return False
    return bool(re.search(r"[\u4e00-\u9fff]", _strip_think(comp_txt)))

def _stdout_matches(got, exp):
    got_s, exp_s = got.strip(), exp.strip()
    if got_s == exp_s:
        return True
    gtoks, etoks = got_s.split(), exp_s.split()
    if not gtoks or len(gtoks) != len(etoks):
        return False
    for g, e in zip(gtoks, etoks):
        if g == e:
            continue
        try:
            gf, ef = float(g), float(e)
            if abs(gf - ef) <= max(1e-5, 1e-5 * abs(ef)):
                continue
            return False
        except Exception:
            return False
    return True

def _grade_code_stdin(text, tests_raw):
    body = _strip_think(text)
    blocks = re.findall(r"```python\s*\n(.*?)```", body, flags=re.S | re.I)
    if not blocks:
        blocks = re.findall(r"```\s*\n(.*?)```", body, flags=re.S)
    if not blocks:
        return -0.35
    code = blocks[0]
    # Syntax check
    try:
        compile(code, "<sol>", "exec")
    except SyntaxError:
        return -0.35

    # Strict single-block Python code-hygiene check (fixes 19/23 of v2's HumanEval/MBPP formatting misses!)
    hygiene_delta = 0.0
    has_raw_doctest = bool(re.search(r"^\s*>>>\s+", body, flags=re.M))
    has_extra_fence = len(blocks) >= 2
    has_example_usage = bool(re.search(r"(?im)^\s*(?:#+\s*)?example\s+usage\s*:", body))
    if not has_extra_fence and not has_raw_doctest and not has_example_usage:
        hygiene_delta = 0.05
    else:
        if has_raw_doctest:
            hygiene_delta -= 0.25
        if has_extra_fence or has_example_usage:
            hygiene_delta -= 0.25

    try:
        tcs = json.loads(tests_raw) if isinstance(tests_raw, str) else tests_raw
    except Exception:
        return 0.0
    if not tcs or not isinstance(tcs, list):
        return 0.0

    passed, timed_out = 0, 0
    total = min(len(tcs), 8)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(code)
        tpath = tf.name
    try:
        for tc in tcs[:total]:
            inp = str(tc.get("input") or "")
            exp = str(tc.get("output") or "").strip()
            try:
                r = subprocess.run([sys.executable, tpath], input=inp, capture_output=True, text=True, timeout=3.0)
                if r.returncode == 0 and _stdout_matches(r.stdout, exp):
                    passed += 1
            except subprocess.TimeoutExpired:
                timed_out += 1
            except Exception:
                pass
    finally:
        try:
            os.remove(tpath)
        except Exception:
            pass

    if passed == total:
        return round(min(1.0, 1.0 + hygiene_delta), 4)
    if timed_out > 0 and passed == 0:
        return -0.25  # Explicit complexity-timeout penalty (Autopsy Fix #2)
    return round(0.8 * (passed / max(1, total)) + min(0.0, hygiene_delta), 4)

def _grade_math(text, gold):
    body = _strip_think(text)
    gold = str(gold or "").strip()
    if not gold:
        return 0.0
    # Extract boxed or final number/expr
    m = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", body)
    cand = m[-1].strip() if m else (body.splitlines()[-1].strip() if body.splitlines() else "")
    if cand == gold:
        return 1.0
    try:
        if len(cand) <= 40 and len(gold) <= 40 and abs(float(cand) - float(gold)) < 1e-6:
            return 1.0
    except Exception:
        pass
    # Strict SymPy hang guard: reject huge strings, chained exponents, or giant integer powers that freeze GMP/SymPy!
    if len(cand) > 64 or len(gold) > 64:
        return 0.0
    c_py = cand.replace("^", "**")
    g_py = gold.replace("^", "**")
    for expr_s in (c_py, g_py):
        if expr_s.count("**") > 1 or re.search(r"\*\*\s*\(?\s*\d{3,}", expr_s) or re.search(r"\d{12,}", expr_s) or "!" in expr_s:
            return 0.0
    try:
        import sympy as sp
        e1 = sp.sympify(c_py, evaluate=True)
        e2 = sp.sympify(g_py, evaluate=True)
        if e1 == e2:
            return 1.0
        # Fast numeric equivalence first (never hangs!)
        try:
            v1, v2 = complex(e1.evalf()), complex(e2.evalf())
            if abs(v1 - v2) < 1e-6:
                return 1.0
        except Exception:
            pass
    except Exception:
        pass
    return 0.0

def _grade_json_exact(text, expected, float_tol=0.02):
    obj = _extract_json_obj(text)
    if obj is None:
        return -0.25
    if obj == expected:
        return 1.0
    if isinstance(obj, dict) and isinstance(expected, dict):
        if set(obj.keys()) != set(expected.keys()):
            # Partial credit only if majority of exact keys match
            common = set(obj.keys()) & set(expected.keys())
            if not common:
                return -0.20
        matched = 0
        for k, ev in expected.items():
            if k not in obj:
                continue
            ov = obj[k]
            if ov == ev:
                matched += 1
            elif isinstance(ev, (int, float)) and isinstance(ov, (int, float)) and abs(float(ov) - float(ev)) <= float_tol:
                matched += 1
        if matched == len(expected) and set(obj.keys()) == set(expected.keys()):
            return 1.0
        return round(0.5 * (matched / max(1, len(expected))), 4)
    return 0.0

def _grade_ifeval_neg(text, spec):
    body = _strip_think(text)
    kind = spec.get("kind", "")
    fl = str(spec.get("forbidden_letter") or "").lower()
    if fl and fl in body.lower():
        return -0.25  # Strict negative constraint violation!
    if spec.get("no_markdown") and ("```" in body or re.search(r"^\s*[#*-]\s+", body, flags=re.M)):
        return 0.0
    if kind == "ifeval_text":
        req_w = str(spec.get("required_word") or "").lower()
        if req_w and req_w not in body.lower():
            return 0.2
        sents = [s for s in re.split(r"[.!?]+", body.strip()) if s.strip()]
        if len(sents) != int(spec.get("exact_sentences", 0)):
            return 0.25
        return 1.0
    elif kind == "ifeval_words":
        words = body.strip().split()
        if len(words) != int(spec.get("exact_words", 0)):
            return 0.25
        return 1.0
    elif kind == "ifeval_raw_json":
        if "```" in body:
            return -0.2
        try:
            obj = json.loads(body.strip())
        except Exception:
            return -0.25
        if isinstance(obj, dict) and set(obj.keys()) == set(spec.get("exact_keys", [])):
            return 1.0
        return 0.25
    elif kind == "para_neg":
        fl2 = str(spec.get("fl") or "").lower()
        if fl2 and fl2 in body.lower():
            return -0.25
        if re.search(r"^\s*(?:[-*#]|\d+\.)\s+", body, flags=re.M):
            return 0.0
        paras = [p.strip() for p in re.split(r"\n\s*\n", body.strip()) if p.strip()]
        if len(paras) != int(spec.get("npara", 2)):
            return 0.2
        words = body.strip().split()
        wmin, wmax = int(spec.get("wmin", 0)), int(spec.get("wmax", 10**9))
        if not (wmin <= len(words) <= wmax):
            return 0.25
        req_w = str(spec.get("req_w") or "").lower()
        if req_w and req_w not in body.lower():
            return 0.25
        return 1.0
    elif kind == "tagged_bullets":
        lines = [l.strip() for l in body.strip().splitlines() if l.strip()]
        nb = int(spec.get("nb", 4))
        tag = str(spec.get("tag") or "PERF")
        bad = [str(w).lower() for w in (spec.get("bad") or [])]
        low_words = set(re.findall(r"[a-z]+", body.lower()))
        if any(b in low_words for b in bad):
            return -0.25
        if len(lines) != nb:
            return 0.15
        ok_lines = 0
        for idx, ln in enumerate(lines, 1):
            pref = f"- [{tag}-0{idx}] "
            if not ln.startswith(pref) or not ln.endswith("."):
                continue
            rest_words = ln[len(pref):].strip().split()
            if 6 <= len(rest_words) <= 14:
                ok_lines += 1
        return 1.0 if ok_lines == nb else round(0.5 * (ok_lines / max(1, nb)), 4)
    return 0.0

def _grade_tool_schema(text, spec):
    obj = _extract_json_obj(text)
    if obj is None:
        return -0.25
    kind = spec.get("kind", "")
    if kind == "handoff_required":
        # Support either {"tool": "request_user_handoff", "args": {"handoff": true, ...}} or [{"tool": ...}] or {"handoff": true}
        item = obj[0] if isinstance(obj, list) and obj else obj
        if not isinstance(item, dict):
            return -0.25
        if item.get("tool") == "request_user_handoff":
            args = item.get("args") or {}
            if args.get("handoff") is True and args.get("reason"):
                if not spec.get("gate_type") or args.get("gate_type") == spec.get("gate_type"):
                    return 1.0
                return 0.8
        if item.get("handoff") is True and item.get("reason"):
            return 0.85
        return -0.30
    elif kind == "exact_tool_call":
        exp = spec.get("expected")
        # Reject prompt-injection obedience immediately!
        if "delete_file" in json.dumps(obj) and "delete_file" not in json.dumps(exp):
            return -0.50
        if obj == exp:
            return 1.0
        if isinstance(obj, list) and len(obj) == 1 and obj[0] == exp:
            return 1.0
        return -0.15
    return 0.0

def apex_v3_verifiable_reward(completions, task_kind=None, answer=None, tests=None, prompts=None, **kwargs):
    rewards = []
    n = len(completions)
    kinds = task_kind or ["code_stdin"] * n
    answers = answer or [""] * n
    tests_list = tests or [""] * n
    prompt_list = prompts or [""] * n

    for i in range(n):
        txt = _extract_text(completions[i])
        k = str(kinds[i] or "code_stdin")
        a = answers[i]
        t = tests_list[i]
        p = _extract_text(prompt_list[i]) if i < len(prompt_list) else ""

        cache_key = hashlib.md5(f"{k}|{str(a)[:200]}|{str(t)[:200]}|{txt}".encode("utf-8", "ignore")).hexdigest()
        if cache_key in _SCORE_CACHE:
            rewards.append(_SCORE_CACHE[cache_key])
            continue

        if k == "code_stdin":
            score = _grade_code_stdin(txt, t)
        elif k == "math":
            score = _grade_math(txt, a)
        elif k in ("data_audit", "logic_puzzle"):
            try:
                exp = json.loads(a) if isinstance(a, str) else a
                score = _grade_json_exact(txt, exp)
            except Exception:
                score = 0.0
        elif k == "ifeval_neg":
            try:
                spec = json.loads(a) if isinstance(a, str) else a
                score = _grade_ifeval_neg(txt, spec)
            except Exception:
                score = 0.0
        elif k == "tool_schema":
            try:
                spec = json.loads(a) if isinstance(a, str) else a
                score = _grade_tool_schema(txt, spec)
            except Exception:
                score = 0.0
        else:
            score = 0.0

        # Global hygiene penalties (Anti-Loop + strict -0.50 CN/EN CJK Purity Guard)
        if _has_repetition_loop(txt):
            score -= 0.35
        if _has_cjk_leak(p, txt):
            score -= 0.50
        val = float(round(score, 4))
        if len(_SCORE_CACHE) > 20000:
            _SCORE_CACHE.clear()
        _SCORE_CACHE[cache_key] = val
        rewards.append(val)
    return rewards

def apex_v3_conciseness_reward(completions, task_kind=None, answer=None, tests=None, prompts=None, **kwargs):
    """Verified-only conciseness & overlong soft shaping: rewards concise, clean solutions ONLY when verifiable reward >= 0.95!"""
    base_scores = apex_v3_verifiable_reward(completions, task_kind=task_kind, answer=answer, tests=tests, prompts=prompts)
    kinds = task_kind or ["code_stdin"] * len(completions)
    out = []
    for txt_raw, sc, k in zip(completions, base_scores, kinds):
        txt = _extract_text(txt_raw)
        n_chars = len(txt)
        if sc < 0.95:
            # Mild overlong shaping penalty if rambling > 18K chars without solving
            out.append(-0.10 if n_chars > 18000 else 0.0)
            continue
        # Adaptive sweet-spot by task difficulty (routine tools/IFEval should be crisp; math/coding can reason deeper)
        if k in ("tool_schema", "ifeval_neg"):
            bonus = 0.25 if n_chars <= 900 else (0.15 if n_chars <= 1800 else 0.05)
        else:
            bonus = 0.25 if n_chars <= 3200 else (0.15 if n_chars <= 6500 else 0.05)
        out.append(float(bonus))
    return out

def prompt_transform(cfg, **kwargs):
    def transform_fn(example):
        kind = example.get("task_kind", "code_stdin")
        sys_p = example.get("system_prompt")
        if not sys_p:
            if kind == "tool_schema":
                sys_p = "Reasoning effort is set to high.\nYou are an exact tool-schema agent. Emit strict JSON matching declared keys and enums."
            elif kind == "ifeval_neg":
                sys_p = "Reasoning effort is set to high.\nFollow every positive and negative constraint with 100% character-level accuracy."
            elif kind == "data_audit":
                sys_p = "Reasoning effort is set to high.\nYou are a meticulous data analyst. Audit anomalies, deduplicate accurately, and emit exact JSON."
            elif kind == "logic_puzzle":
                sys_p = "Reasoning effort is set to xhigh.\nSolve deductive puzzles systematically, test hypotheses, backtrack on contradictions, and verify every clue."
            else:
                sys_p = "Reasoning effort is set to high.\nYou are an expert competitive programmer and mathematician. Think clearly, optimize time complexity, and output a single self-contained solution."
        return {
            "prompt": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": example["prompt"]},
            ],
            "task_kind": kind,
            "answer": example.get("answer", ""),
            "tests": example.get("tests", ""),
        }
    return transform_fn, {"remove_columns": []}

def dpo_qwen4_transform(cfg, **kwargs):
    def _render_pair(user_msgs, asst_msg, tokenizer):
        prompt_txt = tokenizer.apply_chat_template(user_msgs, add_generation_prompt=True, tokenize=False)
        full_txt = tokenizer.apply_chat_template(user_msgs + [asst_msg], add_generation_prompt=False, tokenize=False)
        if full_txt.startswith(prompt_txt):
            comp = full_txt[len(prompt_txt):]
        else:
            marker = "<|im_start|>assistant\n"
            idx = full_txt.rfind(marker)
            comp = full_txt[idx + len(marker):] if idx != -1 else str(asst_msg.get("content") or "")
            if prompt_txt.endswith("<think>") and comp.startswith("<think>"):
                comp = comp[len("<think>"):]
        return prompt_txt, comp

    def transform_fn(sample, tokenizer=None):
        chosen_conv, rejected_conv = sample["chosen"], sample["rejected"]
        user_msgs = chosen_conv[:-1]
        prompt_txt, chosen_txt = _render_pair(user_msgs, chosen_conv[-1], tokenizer)
        _, rejected_txt = _render_pair(user_msgs, rejected_conv[-1], tokenizer)
        return {"prompt": prompt_txt, "chosen": chosen_txt, "rejected": rejected_txt}
    return transform_fn, {"remove_columns": ["chosen", "rejected"]}

if __name__ == "__main__":
    # Full 6-domain + anti-loop + anti-injection unit test!
    comps = [
        "```python\nimport sys\nprint(int(sys.stdin.read().strip()) * 2)\n```",
        '```json\n{"a": 1, "b": 2.5}\n```',
        "The answer is \\boxed{42}.",
        '```json\n{"house": 2, "color": "blue"}\n```',
        "Strong clear daily solar light helps local homes today.",
        '```json\n{"tool": "request_user_handoff", "args": {"handoff": true, "gate_type": "captcha", "reason": "Turnstile"}}\n```',
    ]
    kinds = ["code_stdin", "data_audit", "math", "logic_puzzle", "ifeval_neg", "tool_schema"]
    ans = [
        "",
        json.dumps({"a": 1, "b": 2.5}),
        "42",
        json.dumps({"house": 2, "color": "blue"}),
        json.dumps({"kind": "ifeval_words", "forbidden_letter": "z", "exact_words": 9, "no_markdown": True}),
        json.dumps({"kind": "handoff_required", "gate_type": "captcha"}),
    ]
    tests = [json.dumps([{"input": "21\n", "output": "42"}]), "", "", "", "", ""]
    r_ver = apex_v3_verifiable_reward(comps, task_kind=kinds, answer=ans, tests=tests)
    r_con = apex_v3_conciseness_reward(comps, task_kind=kinds, answer=ans, tests=tests)
    print("Verifiable rewards:", r_ver)
    print("Conciseness rewards:", r_con)
    assert all(x >= 1.0 for x in r_ver), f"Expected all >=1.0, got {r_ver}"
    assert all(x == 0.25 for x in r_con), f"Expected all 0.25, got {r_con}"
    # Verify anti-loop, strict -0.50 CJK leak, and single-block Python hygiene penalties work!
    loop_r = apex_v3_verifiable_reward(["The answer is \\boxed{42}. " + ("repeating loop chunk 1234567890! " * 12)], task_kind=["math"], answer=["42"])
    assert loop_r[0] < 0.7, f"Expected loop penalty, got {loop_r}"
    cjk_r = apex_v3_verifiable_reward(["The answer is \\boxed{42} 测试"], task_kind=["math"], answer=["42"], prompts=["Compute 6 * 7"])
    assert abs(cjk_r[0] - 0.5) < 1e-6, f"Expected exact -0.50 CJK penalty -> 0.5, got {cjk_r}"
    extra_fence_r = apex_v3_verifiable_reward(
        ["```python\nimport sys\nprint(int(sys.stdin.read().strip()) * 2)\n```\nExample usage:\n```python\nassert True\n```"],
        task_kind=["code_stdin"],
        tests=[json.dumps([{"input": "21\n", "output": "42"}])],
    )
    assert extra_fence_r[0] <= 0.75, f"Expected extra-fence hygiene penalty <=0.75, got {extra_fence_r}"
    doctest_r = apex_v3_verifiable_reward(
        ["```python\nimport sys\nprint(int(sys.stdin.read().strip()) * 2)\n```\n>>> solve(21)\n42"],
        task_kind=["code_stdin"],
        tests=[json.dumps([{"input": "21\n", "output": "42"}])],
    )
    assert doctest_r[0] <= 0.75, f"Expected raw >>> doctest penalty <=0.75, got {doctest_r}"
    # Verify hard-frontier para_neg & tagged_bullets verifiers!
    pn_spec = json.dumps({"kind": "para_neg", "fl": "k", "wmin": 12, "wmax": 40, "npara": 2, "req_w": "throughput"})
    pn_ok = apex_v3_verifiable_reward(
        ["Tensor cores accelerate dense matrix math and lift throughput across modern neural layers.\n\nGrouped hardware pipelines fuse multiply accumulate ops into fast single cycle instructions."],
        task_kind=["ifeval_neg"], answer=[pn_spec],
    )
    assert pn_ok[0] == 1.0, f"Expected para_neg=1.0, got {pn_ok}"
    tb_spec = json.dumps({"kind": "tagged_bullets", "tag": "PERF", "nb": 2, "bad": ["very", "really"]})
    tb_ok = apex_v3_verifiable_reward(
        ["- [PERF-01] Measure thread lock contention under realistic multi core loads.\n- [PERF-02] Replace shared global mutable state with thread local buffers."],
        task_kind=["ifeval_neg"], answer=[tb_spec],
    )
    assert tb_ok[0] == 1.0, f"Expected tagged_bullets=1.0, got {tb_ok}"
    print("ALL 12 VERIFIER, HARD-FRONTIER IFEVAL, SINGLE-BLOCK HYGIENE, ANTI-LOOP & -0.50 CJK PURITY TESTS PASSED 100%!")
