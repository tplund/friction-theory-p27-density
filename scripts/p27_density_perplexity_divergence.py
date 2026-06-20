"""
P27 STANDS-1 — density vs perplexity DIVERGENCE under sampled / longer generation.

On near-greedy short spans the realised token is the argmax, so -log p(realised) and the
next-token entropy are mechanically tied: density ~= perplexity is geometry, not a finding.
This run sweeps TEMPERATURE on the SAME ICL cloze items as the greedy note3 data, so the
realised token departs from the mode and density (full-distribution) can come apart from
perplexity (realised-token-only).

Design (matched to scripts/note3_information_overload_icl.py so items are comparable):
  - Prompt: 47 relevant Zorbetik facts (frontloaded) + cloze stem (n_distractors=0, clean ICL).
  - Models: Qwen2.5-7B-Instruct-Turbo + Llama-3.3-70B-Instruct-Turbo (Tomas: add the 70B too).
  - Temperatures: 0.0 (greedy baseline at this span length), 0.7, 1.0 ; top_p=0.95.
  - max_tokens=48 (longer than the greedy run's 24 -> longer spans).
  - Per token saved: realised token + its logprob (-> perplexity) AND full top_logprobs
    (-> per_token_entropy = density, and p_max). realised!=argmax is the mechanism.

Prediction (falsifiable): Spearman(density, perplexity) falls monotonically with temperature,
and the partial correlation controlling for p_max drops sharply from its near-greedy value, as
the fraction of tokens where realised!=argmax rises.

REGEL-7: run --smoke first (1 item x 2 models) to verify non-empty text + token_logprobs +
top_logprobs count > 1 at T>0 on /v1/completions for BOTH models before the full sweep.

Streams JSONL, resumes on (model, temperature, fact_id, sample_idx). Per-call timeout.
"""
from __future__ import annotations
import argparse, json, math, os, sys, time
from datetime import datetime
from pathlib import Path
import httpx


def _load_env():
    for path in [Path(".env")]:
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k not in os.environ:
                    os.environ[k] = v.strip().strip('"').strip("'")
            return
_load_env()

REPO_ROOT = Path(__file__).resolve().parent.parent
FACTS_PATH = REPO_ROOT / "data/encoding_battery_pilot/v13b_icl_ft_equivalence/facts.jsonl"
CLOZE_PATH = REPO_ROOT / "data/encoding_battery_pilot/v13b_icl_ft_equivalence/cloze.jsonl"
RESULTS_DIR = REPO_ROOT / "data/results"
OUT_PATH = RESULTS_DIR / "p27_density_perplexity_divergence.jsonl"

TOGETHER_URL = "https://api.together.xyz/v1/completions"
MODELS = ["Qwen/Qwen2.5-7B-Instruct-Turbo", "meta-llama/Llama-3.3-70B-Instruct-Turbo"]
TEMPERATURES = [0.0, 0.7, 1.0]
TOP_P = 0.95
TOP_LOGPROBS = 5
MAX_TOKENS = 48
TIMEOUT_S = 180.0


def _slug(model):
    return model.lower().split("/")[-1].replace(".", "").replace("-", "_")


def _load_relevant_facts():
    return [json.loads(l)["fact_text"] for l in FACTS_PATH.open(encoding="utf-8")]


def _load_cloze():
    return [json.loads(l) for l in CLOZE_PATH.open(encoding="utf-8")]


def _build_prompt(relevant_facts, cloze_stem):
    lines = [f"Fact {i}: {f}" for i, f in enumerate(relevant_facts, start=1)]
    facts_block = "\n".join(lines)
    return (f"{facts_block}\n\n"
            f"Complete the following statement based on the facts above. Output only the "
            f"completion, keeping it concise (under 30 tokens).\n\n{cloze_stem}")


def _call(prompt, api_key, model, temperature):
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    body = {"model": model, "prompt": prompt, "max_tokens": MAX_TOKENS,
            "temperature": temperature, "top_p": TOP_P,
            "logprobs": True, "top_logprobs": TOP_LOGPROBS, "stop": ["\n\n", "Fact "]}
    with httpx.Client(timeout=TIMEOUT_S) as client:
        r = client.post(TOGETHER_URL, headers=headers, json=body)
        r.raise_for_status()
        return r.json()


def _token_stats(api_response):
    choice = api_response.get("choices", [{}])[0]
    text = choice.get("text", "")
    lp = choice.get("logprobs") or {}
    tokens = lp.get("tokens", []) or []
    token_logprobs = lp.get("token_logprobs", []) or []
    top_logprobs = lp.get("top_logprobs", []) or []

    per_token_entropy, per_token_nll, per_token_pmax, raw = [], [], [], []
    n_realised_ne_argmax = 0
    for tok, tlp, top in zip(tokens, token_logprobs, top_logprobs):
        if tlp is None or top is None:
            continue
        # Together returns top_logprobs with some null entries (esp. at T>0); drop them.
        vals = [v for v in top.values() if v is not None]
        if not vals:
            continue
        probs = [math.exp(v) for v in vals]
        s = sum(probs)
        if s > 0:
            pn = [p / s for p in probs]
            ent = -sum(p * math.log(p) for p in pn if p > 0)
        else:
            ent = 0.0
        argmax_lp = max(vals)
        pmax = math.exp(argmax_lp)
        # realised != argmax: the realised token's logprob is below the top of the distribution
        if tlp < argmax_lp - 1e-9:
            n_realised_ne_argmax += 1
        per_token_entropy.append(ent)
        per_token_nll.append(-tlp)
        per_token_pmax.append(pmax)
        raw.append({"token": tok, "logprob": tlp, "top_logprobs": top})
    n = len(per_token_entropy)
    return {
        "response_text": text[:1000],
        "n_completion_tokens": n,
        "per_token_entropy": per_token_entropy,
        "per_token_nll": per_token_nll,
        "per_token_pmax": per_token_pmax,
        "raw_top_logprobs": raw[:20],
        "frac_realised_ne_argmax": (n_realised_ne_argmax / n) if n else None,
        "density": (sum(per_token_entropy) / n) if n else None,
        "perplexity": (math.exp(min(sum(per_token_nll) / n, 50)) if n else None),
        "mean_pmax": (sum(per_token_pmax) / n) if n else None,
    }


def _is_correct(text, expected):
    t = (text or "").lower()
    return any(str(v).lower() in t for v in expected)


def _done_keys(path):
    if not path.exists():
        return set()
    keys = set()
    for line in path.open(encoding="utf-8"):
        try:
            r = json.loads(line)
            if r.get("error"):
                continue  # don't mark errored items done — let resume retry them
            keys.add((r["model"], r["temperature"], r["fact_id"], r.get("sample_idx", 0)))
        except Exception:
            continue
    return keys


def smoke(api_key, relevant_facts, cloze):
    """REGEL-7: 1 item x 2 models at T=0.7; verify required fields arrive."""
    q = cloze[0]
    prompt = _build_prompt(relevant_facts, q["prompt"])
    all_ok = True
    for model in MODELS:
        try:
            resp = _call(prompt, api_key, model, 0.7)
            st = _token_stats(resp)
            ok = (bool(st["response_text"].strip()) and st["n_completion_tokens"] > 1
                  and len(st["raw_top_logprobs"]) > 0
                  and len(st["raw_top_logprobs"][0]["top_logprobs"]) > 1)
            print(f"SMOKE {model}: text_nonempty={bool(st['response_text'].strip())} "
                  f"n_tokens={st['n_completion_tokens']} "
                  f"top_logprobs_count={len(st['raw_top_logprobs'][0]['top_logprobs']) if st['raw_top_logprobs'] else 0} "
                  f"density={st['density']:.3f} ppl={st['perplexity']:.3f} "
                  f"frac_realised!=argmax={st['frac_realised_ne_argmax']:.2f} -> {'OK' if ok else 'FAIL'}")
            print(f"   text: {st['response_text'][:80]!r}")
            all_ok = all_ok and ok
        except Exception as e:
            print(f"SMOKE {model}: ERROR {e!r} -> FAIL")
            all_ok = False
    print("SMOKE RESULT:", "ALL OK — safe to run full sweep" if all_ok else "FAIL — do NOT run full sweep")
    return all_ok


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true", help="REGEL-7 1-item smoke test, no full run")
    ap.add_argument("--limit", type=int, default=None, help="first K cloze items (debug)")
    ap.add_argument("--samples", type=int, default=1, help="samples per item at T>0")
    args = ap.parse_args()

    api_key = os.environ.get("TOGETHER_API_KEY")
    if not api_key:
        print("ERROR: TOGETHER_API_KEY not set.", file=sys.stderr)
        sys.exit(1)

    relevant_facts = _load_relevant_facts()
    cloze = _load_cloze()
    if args.limit:
        cloze = cloze[: args.limit]

    if args.smoke:
        ok = smoke(api_key, relevant_facts, cloze)
        sys.exit(0 if ok else 1)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    done = _done_keys(OUT_PATH)
    print(f"Models: {MODELS}\nTemperatures: {TEMPERATURES}  top_p={TOP_P}  max_tokens={MAX_TOKENS}")
    print(f"Cloze items: {len(cloze)}  samples@T>0: {args.samples}")
    print(f"Output: {OUT_PATH}  (resume: {len(done)} done)")

    # build worklist
    work = []
    for model in MODELS:
        for temp in TEMPERATURES:
            nsamp = 1 if temp == 0.0 else args.samples
            for si in range(nsamp):
                for q in cloze:
                    work.append((model, temp, si, q))
    total = len(work)
    counter = 0
    t0 = time.monotonic()
    with OUT_PATH.open("a", encoding="utf-8") as out:
        for model, temp, si, q in work:
            counter += 1
            key = (model, temp, q["fact_id"], si)
            if key in done:
                continue
            prompt = _build_prompt(relevant_facts, q["prompt"])
            tc = time.monotonic()
            try:
                resp = _call(prompt, api_key, model, temp)
            except Exception as e:
                print(f"[{counter}/{total}] {_slug(model)} T={temp} fid={q['fact_id']} ERROR {e!r}")
                out.write(json.dumps({"model": model, "temperature": temp, "fact_id": q["fact_id"],
                                      "sample_idx": si, "error": repr(e),
                                      "timestamp": datetime.utcnow().isoformat()}) + "\n")
                out.flush()
                continue
            st = _token_stats(resp)
            correct = _is_correct(st["response_text"], q.get("expected_values", []))
            rec = {"model": model, "temperature": temp, "sample_idx": si,
                   "fact_id": q["fact_id"], "expected_values": q.get("expected_values", []),
                   "response_text": st["response_text"], "correct": correct,
                   "n_completion_tokens": st["n_completion_tokens"],
                   "density": st["density"], "perplexity": st["perplexity"],
                   "mean_pmax": st["mean_pmax"],
                   "frac_realised_ne_argmax": st["frac_realised_ne_argmax"],
                   "per_token_entropy": st["per_token_entropy"],
                   "per_token_nll": st["per_token_nll"],
                   "per_token_pmax": st["per_token_pmax"],
                   "raw_top_logprobs": st["raw_top_logprobs"],
                   "latency_ms": (time.monotonic() - tc) * 1000,
                   "top_p": TOP_P, "max_tokens": MAX_TOKENS,
                   "timestamp": datetime.utcnow().isoformat()}
            out.write(json.dumps(rec) + "\n")
            out.flush()
            print(f"[{counter}/{total}] {_slug(model)} T={temp} fid={q['fact_id']:>2} "
                  f"toks={st['n_completion_tokens']} dens={st['density']:.3f} "
                  f"ppl={st['perplexity']:.3f} ne_argmax={st['frac_realised_ne_argmax']:.2f} "
                  f"correct={correct}")
    print(f"DONE in {time.monotonic()-t0:.1f}s -> {OUT_PATH}")


if __name__ == "__main__":
    main()
