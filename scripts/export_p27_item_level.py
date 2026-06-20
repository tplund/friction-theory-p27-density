"""
P27 STANDS-4 — reproducibility export.

Emits item-level CSVs (one row per item) for every substrate used in the P27 re-analyses,
plus a machine-readable manifest mapping each analyze_* script to its exact datasets, models,
n, the AUROC label construction, and the variance-partition model. This is the appendix the
2E delta review asked for: the re-analyses must be reproducible from the released artifact.

Per-item columns:
  model_id, substrate_id, item_id, load (n_distractors|depth), decoding (greedy unless noted),
  length (#tokens aligned), density (mean per_token_entropy), perplexity (exp mean NLL of
  realised token), realised_tokens (first up-to-8, '|' joined), per_token_entropy (full, JSON),
  correct.

Free re-analysis on existing on-disk data (no API calls).
"""
import json, glob, math, csv, os
import numpy as np

OUTDIR = "data/results/p27_item_level"
os.makedirs(OUTDIR, exist_ok=True)

NOTE3 = sorted(glob.glob("data/results/note3_information_overload_*.with_corrected_cr.jsonl"))
CHAIN = sorted(glob.glob("data/results/chain_integration_overload_*turbo.jsonl"))


def export(f):
    name = f.replace("\\", "/").split("/")[-1]
    sid = name.replace(".with_corrected_cr.jsonl", "").replace(".jsonl", "")
    out = os.path.join(OUTDIR, sid + ".csv")
    n = 0
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["model_id", "substrate_id", "item_id", "load", "decoding",
                    "length", "density", "perplexity", "realised_tokens",
                    "per_token_entropy_json", "correct"])
        for line in open(f, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            ent = rec.get("per_token_entropy") or []
            cor = rec.get("correct")
            if len(ent) < 3 or cor is None:
                continue
            rt = rec.get("raw_top_logprobs") or []
            nll = [-(t.get("logprob")) for t in rt if isinstance(t, dict) and t.get("logprob") is not None]
            toks = [t.get("token") for t in rt if isinstance(t, dict)][:8]
            N = min(len(ent), len(nll)) if nll else len(ent)
            if N < 3:
                N = len(ent)
            density = float(np.mean(ent[:N]))
            ppl = math.exp(min(float(np.mean(nll[:N])), 50)) if nll else ""
            load = rec.get("n_distractors")
            if load is None:
                load = rec.get("depth")
            item = rec.get("fact_id") or rec.get("question_id") or ""
            w.writerow([rec.get("model") or "", sid, item, load if load is not None else "",
                        "greedy", N, f"{density:.5f}", f"{ppl:.5f}" if ppl != "" else "",
                        "|".join(str(t) for t in toks),
                        json.dumps([round(float(e), 5) for e in ent[:N]]),
                        int(bool(cor))])
            n += 1
    return sid, out, n


def main():
    manifest = {"generated_by": "scripts/export_p27_item_level.py", "substrates": []}
    print("Exporting item-level CSVs ->", OUTDIR)
    for f in NOTE3 + CHAIN:
        sid, out, n = export(f)
        if n == 0:
            os.remove(out)
            print(f"  skip {sid} (0 usable rows)")
            continue
        manifest["substrates"].append({"substrate_id": sid, "csv": out, "n": n})
        print(f"  {sid}: {n} rows -> {out}")

    # script -> dataset / model / n / AUROC-label / variance-model manifest
    manifest["script_dataset_map"] = [
        {"script": "scripts/analyze_density_vs_perplexity.py",
         "datasets": "note3_information_overload_{llama-3-8B,qwen2.5-7B,qwen2-1.5B}.with_corrected_cr.jsonl + chain_integration_overload_{llama-3.3-70B,qwen2.5-7B}_turbo.jsonl",
         "purpose": "Finding A (density~perplexity) + B (AUROC) + C (length null)",
         "auroc_label": "y=1 if NOT correct; score=density (mean per_token_entropy); AUROC=P(score(wrong)>score(correct))",
         "decoding": "greedy, answer span = first min(len(entropy),len(realised-token-logprobs)) tokens, raw_top_logprobs truncated to 20 per data protocol"},
        {"script": "scripts/analyze_p27_error_prediction.py",
         "datasets": "same 5 substrates",
         "purpose": "STANDS-2: per-substrate AUROC + bootstrap-by-item 95% CI + PR-AUC + pooled bootstrap-by-model CI + leave-one-model-out logistic",
         "auroc_label": "y=1 if NOT correct; per-substrate roc_auc_score(y, density); regime label = baseline accuracy at min load >= 0.50",
         "n": "100/200/200/264/264; in-regime={llama-3-8B,qwen2.5-7B-distractor,llama-3.3-70B-chain}, crashed={qwen2-1.5B,qwen2.5-7B-chain}"},
        {"script": "scripts/analyze_p27_normalization_hierarchical.py",
         "datasets": "same 5 substrates",
         "purpose": "STANDS-3: Mundlak within/between logistic + pooled raw-vs-normalised AUROC + density variance components",
         "model": "logit(wrong) ~ between(model-mean density) + within(model-centred density), cluster-robust SE by model (n_clusters=5, between treated descriptively); variance: density ~ C(model) [+ load], eta^2",
         "auroc_label": "pooled roc_auc_score(y=wrong, density|within_z|within-centred)"},
        {"script": "scripts/analyze_lix_vs_density.py",
         "datasets": "GSM8K (n=400), SimpleQA (n=4326), e2-retrieval (n=783)",
         "purpose": "Finding D: LIX is not an operational LLM-friction measure (null control)",
         "note": "candidate replacement = corpus n-gram surprisal (text-only baseline)"},
        {"script": "scripts/analyze_training_density_trajectory.py",
         "datasets": "P2E training_trajectory.jsonl (qwen2.5-1.5B, phi-3.5, SmolLM-1.7B; per-token entropy+correct per checkpoint)",
         "purpose": "Finding E: over-training capacity sign-flip (PRELIMINARY: small n/checkpoint, length/format-collapse confound not ruled out)"},
        {"script": "scripts/analyze_input_vs_capacity_density.py",
         "datasets": "e1 knowledge-conflict (qwen2.5-7B base+instruct) + note3 (load x model)",
         "purpose": "Finding G: input-started vs capacity-started density separable; eta^2 capacity 0.70 vs load 0.01"},
    ]
    with open(os.path.join(OUTDIR, "MANIFEST.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"\nmanifest -> {os.path.join(OUTDIR, 'MANIFEST.json')}")


if __name__ == "__main__":
    main()
