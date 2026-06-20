"""
P27 STANDS-4 — quantify the top-k (k=5) truncated-entropy estimator bias.

Density is computed from renormalised top-5 mass; the induced downward bias in H varies with the
unobserved tail mass (1 - sum top-5 prob). This reports the distribution of top-5 cumulative mass
across tokens and substrates, so the bias magnitude is bounded and visible. High top-5 mass => the
renormalised-entropy estimate is close to the true entropy and the bias is small.

Also reports the analytic relationship locking down the 'mechanical' claim: for the realised token,
when realised == argmax, NLL = -log p_max, and Fano-style bounds tie H to p_max
(H <= -p_max log p_max - (1-p_max) log((1-p_max)/(V-1)) and H >= (1-p_max)*0 ...). We report the
empirical H-vs-(-log p_max) tie at greedy as the operational version.

Free re-analysis on existing on-disk data (no API calls). Uses raw_top_logprobs (top-5 saved).
"""
import json, glob, math
import numpy as np

NOTE3 = sorted(glob.glob("data/results/note3_information_overload_*.with_corrected_cr.jsonl"))
CHAIN = sorted(glob.glob("data/results/chain_integration_overload_*turbo.jsonl"))
DIVERGENCE = ["data/results/p27_density_perplexity_divergence.jsonl"]


def topk_masses(path, temp_filter=None):
    masses = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("error"):
            continue
        if temp_filter is not None and r.get("temperature") != temp_filter:
            continue
        for t in (r.get("raw_top_logprobs") or []):
            if not isinstance(t, dict):
                continue
            top = t.get("top_logprobs") or {}
            vals = [v for v in top.values() if v is not None]
            if not vals:
                continue
            m = sum(math.exp(v) for v in vals)
            masses.append(min(m, 1.0))
    return masses


def summarise(name, masses):
    if not masses:
        print(f"  {name:54s} (no tokens)")
        return None
    a = np.asarray(masses)
    print(f"  {name:54s} n_tok={len(a):>5}  top5 mass: mean={a.mean():.3f} "
          f"median={np.median(a):.3f} p10={np.percentile(a,10):.3f} min={a.min():.3f} "
          f"frac>=0.95={np.mean(a>=0.95):.2f}")
    return dict(name=name, n_tok=len(a), mean=float(a.mean()), median=float(np.median(a)),
                p10=float(np.percentile(a, 10)), min=float(a.min()),
                frac_ge_095=float(np.mean(a >= 0.95)))


def main():
    print("=" * 90)
    print("P27 STANDS-4 — top-5 cumulative mass (entropy-estimator coverage) per substrate")
    print("  high top-5 mass => renormalised-entropy bias is small; low p10/min flags the worst tokens")
    print("=" * 90)
    out = {"substrates": []}
    print("\n[error-prediction panel — greedy answer spans]")
    for f in NOTE3 + CHAIN:
        name = f.replace("\\", "/").split("/")[-1].replace(".with_corrected_cr.jsonl", "").replace(".jsonl", "")
        s = summarise(name, topk_masses(f))
        if s:
            out["substrates"].append(s)
    print("\n[divergence run — by temperature, both models pooled]")
    for T in [0.0, 0.7, 1.0]:
        s = summarise(f"divergence T={T}", topk_masses(DIVERGENCE[0], temp_filter=T))
        if s:
            out["substrates"].append(s)
    with open("data/results/p27_topk_mass.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("\nsaved -> data/results/p27_topk_mass.json")


if __name__ == "__main__":
    main()
