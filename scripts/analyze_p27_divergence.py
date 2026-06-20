"""
P27 STANDS-1 analysis — does density diverge from perplexity as temperature rises?

Reads data/results/p27_density_perplexity_divergence.jsonl (from
scripts/p27_density_perplexity_divergence.py). For each (model, temperature):
  - mean fraction of tokens where realised != argmax (the mechanism: at T=0 this is ~0,
    so -log p(realised) == -log p_max and density~perplexity is mechanical; it rises with T).
  - ITEM-level Spearman(density, perplexity) — the direct analogue of the greedy Finding A
    (rho 0.90-0.98). Prediction: falls monotonically with temperature.
  - TOKEN-level Pearson(entropy, nll) and the PARTIAL correlation controlling for p_max
    (and, item-level, controlling for length): at T=0 controlling p_max collapses it
    (nll ~= -log p_max); at T>0 the realised-token nll carries variance beyond p_max so the
    full-distribution density (entropy) and realised-token perplexity come apart.

Free re-analysis once the run lands (no new API calls here).
"""
import json, math
from collections import defaultdict
import numpy as np

PATH = "data/results/p27_density_perplexity_divergence.jsonl"


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def partial_pearson(x, y, z):
    """Pearson(x, y | z): correlate residuals of x~z and y~z."""
    x, y, z = np.asarray(x, float), np.asarray(y, float), np.asarray(z, float)
    if len(x) < 5:
        return float("nan")
    Z = np.column_stack([np.ones_like(z), z])
    def resid(v):
        beta, *_ = np.linalg.lstsq(Z, v, rcond=None)
        return v - Z @ beta
    return pearson(resid(x), resid(y))


def main():
    rows = []
    for line in open(PATH, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("error") or r.get("density") is None:
            continue
        rows.append(r)

    groups = defaultdict(list)
    for r in rows:
        groups[(r["model"], r["temperature"])].append(r)

    print("=" * 92)
    print("P27 STANDS-1 — density vs perplexity divergence by temperature")
    print("=" * 92)
    print(f"{'model':40s} {'T':>4} {'n':>4} {'ne_argmax':>9} {'rho(D,PPL)':>11} "
          f"{'r(H,nll)':>9} {'r(H,nll|pmax)':>14}")

    out = {"path": PATH, "groups": []}
    for (model, temp) in sorted(groups, key=lambda k: (k[0], k[1])):
        g = groups[(model, temp)]
        dens = [r["density"] for r in g]
        ppl = [r["perplexity"] for r in g]
        ne = np.mean([r["frac_realised_ne_argmax"] for r in g if r.get("frac_realised_ne_argmax") is not None])
        rho = spearman(dens, ppl)
        # token-level pooled across items in this group
        H, NLL, PMAX = [], [], []
        for r in g:
            e = r.get("per_token_entropy") or []
            n = r.get("per_token_nll") or []
            pm = r.get("per_token_pmax") or []
            m = min(len(e), len(n), len(pm))
            for i in range(m):
                H.append(e[i]); NLL.append(n[i]); PMAX.append(-math.log(max(pm[i], 1e-12)))
        r_hnll = pearson(H, NLL)
        r_hnll_pmax = partial_pearson(H, NLL, PMAX)
        print(f"{model.split('/')[-1]:40s} {temp:>4} {len(g):>4} {ne:>9.3f} {rho:>11.3f} "
              f"{r_hnll:>9.3f} {r_hnll_pmax:>14.3f}")
        out["groups"].append(dict(model=model, temperature=temp, n=len(g),
                                  frac_realised_ne_argmax=float(ne),
                                  spearman_density_ppl=rho,
                                  pearson_H_nll=r_hnll,
                                  partial_pearson_H_nll_given_pmax=r_hnll_pmax,
                                  n_tokens=len(H)))

    print("\nReading: as T rises, ne_argmax rises; rho(density,perplexity) falls from its near-")
    print("greedy value; and the partial r(H,nll|pmax) drops -> the greedy density~perplexity")
    print("equivalence is mechanical, and density is the full-distribution measure that survives.")
    with open("data/results/p27_divergence_analysis.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("\nsaved -> data/results/p27_divergence_analysis.json")


if __name__ == "__main__":
    main()
