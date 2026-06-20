"""
Retrospective re-analysis (2026-06-12, Tomas thread): is the SUM-of-lost-routes /
information-density operationally captured by PERPLEXITY, and does the density of
lost (non-winning) routes predict ERRORS (constructive vs non-constructive races)?

Free re-analysis on existing on-disk data (no API calls). Uses:
  - density   = mean per_token_entropy  (spread of the next-token distribution =
                the competing routes that did NOT win; the CLEAN per-token friction)
  - sum       = sum  per_token_entropy  (= length x density; length-confounded)
  - perplexity= exp(mean NLL) where NLL = -logprob of the REALISED token
                (the standard operational measure; surprise of the chosen token)
  - correct   = the ground-truth correctness label

Questions:
  (A) Does density correlate with perplexity? (is perplexity a proxy for lost-route mass?)
  (B) Which of {density, perplexity, sum, length} best SEPARATES correct from wrong
      (AUROC)? = is the lost-route mass a predictor of errors (non-constructive races)?
  (C) Capacity contrast (weak 1.5B that crashes vs capable 7B/8B that grounds).

raw_top_logprobs is truncated to 20 tokens (data protocol); per_token_entropy is full.
We align both to the first N = min(len) tokens so density and perplexity are apples-to-apples.
Entropy is unaffected by the CR double-count bug, so per_token_entropy is safe to use directly.
"""
import json, glob, math
import numpy as np

FILES = sorted(glob.glob("data/results/note3_information_overload_*.with_corrected_cr.jsonl")) + \
        sorted(glob.glob("data/results/chain_integration_overload_*turbo.jsonl"))

def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or x.std() == 0 or y.std() == 0: return float("nan")
    return float(np.corrcoef(x, y)[0, 1])

def spearman(x, y):
    def rank(a):
        a = np.asarray(a, float); order = a.argsort(); r = np.empty(len(a)); r[order] = np.arange(len(a))
        return r
    return pearson(rank(x), rank(y))

def auroc(values, labels):
    """P(value(wrong) > value(correct)). labels: True=correct. >0.5 => higher value = more WRONG."""
    v = np.asarray(values, float); lab = np.asarray(labels, bool)
    pos = v[~lab]  # wrong
    neg = v[lab]   # correct
    if len(pos) == 0 or len(neg) == 0: return float("nan"), len(pos), len(neg)
    # Mann-Whitney U / (n1*n2)
    allv = np.concatenate([pos, neg]); order = allv.argsort()
    ranks = np.empty(len(allv)); ranks[order] = np.arange(1, len(allv) + 1)
    # average ties
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    # simple tie-corrected ranks
    sort_idx = allv.argsort(); sorted_v = allv[sort_idx]
    rk = np.empty(len(allv)); i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and sorted_v[j + 1] == sorted_v[i]: j += 1
        avg = (i + j) / 2 + 1
        rk[sort_idx[i:j + 1]] = avg
        i = j + 1
    r_pos = rk[:len(pos)]
    U = r_pos.sum() - len(pos) * (len(pos) + 1) / 2
    return float(U / (len(pos) * len(neg))), len(pos), len(neg)

def per_row(rec):
    ent = rec.get("per_token_entropy") or []
    rt = rec.get("raw_top_logprobs") or []
    if not ent or not rt: return None
    nll = [-(t.get("logprob")) for t in rt if isinstance(t, dict) and t.get("logprob") is not None]
    N = min(len(ent), len(nll))
    if N < 3: return None
    ent = ent[:N]; nll = nll[:N]
    density = float(np.mean(ent))
    sum_ent = float(np.sum(ent))
    mean_nll = float(np.mean(nll))
    ppl = math.exp(min(mean_nll, 50))
    cor = rec.get("correct")
    if cor is None: return None
    return dict(density=density, sum_ent=sum_ent, ppl=ppl, mean_nll=mean_nll,
                length=N, correct=bool(cor), load=rec.get("n_distractors", rec.get("depth")))

for f in FILES:
    rows = []
    for line in open(f, encoding="utf-8"):
        line = line.strip()
        if not line: continue
        try: rec = json.loads(line)
        except: continue
        r = per_row(rec)
        if r: rows.append(r)
    if len(rows) < 10:
        print(f"\n### {f.split(chr(92))[-1]}\n  too few usable rows ({len(rows)})"); continue
    dens = [r["density"] for r in rows]; ppl = [r["ppl"] for r in rows]
    sm = [r["sum_ent"] for r in rows]; ln = [r["length"] for r in rows]
    nll = [r["mean_nll"] for r in rows]; cor = [r["correct"] for r in rows]
    acc = np.mean(cor)
    name = f.split("\\")[-1].split("/")[-1]
    print(f"\n### {name}")
    print(f"  n={len(rows)}  acc={acc:.2f}  mean density={np.mean(dens):.3f}  mean ppl={np.mean(ppl):.2f}  mean len={np.mean(ln):.0f}")
    print(f"  (A) density vs perplexity:   Pearson={pearson(dens, ppl):+.3f}  Spearman={spearman(dens, ppl):+.3f}")
    print(f"      density vs mean_NLL:      Pearson={pearson(dens, nll):+.3f}  Spearman={spearman(dens, nll):+.3f}")
    print(f"      density vs length:        Pearson={pearson(dens, ln):+.3f}   (is density length-confounded?)")
    print(f"      sum     vs length:        Pearson={pearson(sm, ln):+.3f}    (sum IS length-confounded -> expect high)")
    if 0 < acc < 1:
        for label, vals in [("density", dens), ("perplexity", ppl), ("sum_ent", sm), ("length", ln)]:
            a, nw, nc = auroc(vals, cor)
            print(f"  (B) AUROC {label:>10s} predicts WRONG: {a:.3f}   (wrong={nw}, correct={nc})")
    else:
        print(f"  (B) no error/correct split (acc={acc:.2f}) -> AUROC n/a")
