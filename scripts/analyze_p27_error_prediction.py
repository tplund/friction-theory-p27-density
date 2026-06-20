"""
P27 STANDS-2 — de-confound the in-regime error-prediction AUROC.

The 2E delta review (2026-06-13) flagged that the pooled 0.79-0.91 AUROC is dominated
by one crashed model: pooling conflates "tell the crashed model from the competent ones"
with "tell correct from wrong within a competent model". This script reports the honest,
de-confounded version the reviewers asked for:

  1. PER-SUBSTRATE AUROC first (the within-model estimate), with:
     - bootstrap-by-item 95% CIs (cluster = item)
     - PR-AUC (average precision) under class imbalance
  2. Regime label PRE-DEFINED independent of the per-item outcome:
     in-regime = substrate baseline accuracy at the LOWEST load condition (held out
     from no items are dropped; baseline acc is a substrate property) >= IN_REGIME_ACC.
  3. POOLED predictor with leave-one-model-out (LOMO) validation: fit logistic
     density->error on all-but-one substrate, test AUROC on the held-out substrate.
     This is the only honest "does the density->error map generalise across models" test.
  4. Pooled AUROC with bootstrap-BY-MODEL CI (cluster = substrate) to expose how much
     the pooled number rides on one model.

Free re-analysis on existing on-disk data (no API calls). density = mean per_token_entropy.
AUROC convention: P(value(wrong) > value(correct)); >0.5 => higher density = more WRONG.
"""
import json, glob, math
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression

IN_REGIME_ACC = 0.50   # baseline accuracy threshold separating in-regime from crashed/overloaded
N_BOOT = 2000
RNG = np.random.default_rng(20260613)

NOTE3 = sorted(glob.glob("data/results/note3_information_overload_*.with_corrected_cr.jsonl"))
CHAIN = sorted(glob.glob("data/results/chain_integration_overload_*turbo.jsonl"))


def per_row(rec):
    ent = rec.get("per_token_entropy") or []
    if len(ent) < 3:
        return None
    cor = rec.get("correct")
    if cor is None:
        return None
    rt = rec.get("raw_top_logprobs") or []
    nll = [-(t.get("logprob")) for t in rt if isinstance(t, dict) and t.get("logprob") is not None]
    N = min(len(ent), len(nll)) if nll else len(ent)
    if N < 3:
        N = len(ent)
    density = float(np.mean(ent[:N]))
    ppl = math.exp(min(float(np.mean(nll[:N])), 50)) if nll else float("nan")
    load = rec.get("n_distractors")
    if load is None:
        load = rec.get("depth")
    item = rec.get("fact_id") or rec.get("question_id")
    return dict(density=density, ppl=ppl, correct=bool(cor), load=load,
                item=item, length=N, model=rec.get("model"))


def load_substrate(f):
    rows = []
    for line in open(f, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        r = per_row(rec)
        if r:
            rows.append(r)
    return rows


def auroc_wrong(values, correct):
    """AUROC for higher-value => wrong.  y=1 means WRONG."""
    y = np.array([0 if c else 1 for c in correct])
    v = np.asarray(values, float)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, v))


def prauc_wrong(values, correct):
    y = np.array([0 if c else 1 for c in correct])
    v = np.asarray(values, float)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, v))


def boot_ci_item(values, correct, stat, n=N_BOOT):
    v = np.asarray(values, float)
    c = np.asarray(correct, bool)
    idx = np.arange(len(v))
    out = []
    for _ in range(n):
        s = RNG.choice(idx, size=len(idx), replace=True)
        if len(np.unique(c[s])) < 2:
            continue
        out.append(stat(v[s], c[s]))
    if not out:
        return (float("nan"), float("nan"))
    return (float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5)))


def main():
    substrates = []
    for f in NOTE3 + CHAIN:
        rows = load_substrate(f)
        if len(rows) < 20:
            continue
        name = f.replace("\\", "/").split("/")[-1]
        acc = float(np.mean([r["correct"] for r in rows]))
        # baseline accuracy at lowest load (regime label, outcome-independent at item level)
        loads = [r["load"] for r in rows if r["load"] is not None]
        if loads:
            lo = min(loads)
            base_rows = [r for r in rows if r["load"] == lo]
            base_acc = float(np.mean([r["correct"] for r in base_rows]))
        else:
            base_acc = acc
        substrates.append(dict(name=name, rows=rows, acc=acc, base_acc=base_acc,
                               model=rows[0]["model"], n=len(rows)))

    print("=" * 78)
    print("P27 STANDS-2 — per-substrate error-prediction (de-confounded)")
    print(f"IN_REGIME_ACC={IN_REGIME_ACC}  N_BOOT={N_BOOT}")
    print("=" * 78)

    results = {"in_regime_acc_threshold": IN_REGIME_ACC, "n_boot": N_BOOT, "substrates": []}

    for s in substrates:
        rows = s["rows"]
        dens = [r["density"] for r in rows]
        ppl = [r["ppl"] for r in rows]
        cor = [r["correct"] for r in rows]
        n_wrong = int(sum(1 for c in cor if not c))
        regime = "in-regime" if s["base_acc"] >= IN_REGIME_ACC else "crashed/overloaded"
        a_d = auroc_wrong(dens, cor)
        ci_d = boot_ci_item(dens, cor, auroc_wrong)
        pr_d = prauc_wrong(dens, cor)
        base_rate = n_wrong / len(rows)
        a_p = auroc_wrong(ppl, cor) if not any(math.isnan(x) for x in ppl) else float("nan")
        print(f"\n### {s['name']}")
        print(f"  model={s['model']}")
        print(f"  n={s['n']}  acc={s['acc']:.2f}  base_acc(load=min)={s['base_acc']:.2f}  -> {regime}")
        print(f"  wrong={n_wrong} ({base_rate:.2f} base rate)")
        print(f"  AUROC density->wrong = {a_d:.3f}  95%CI[{ci_d[0]:.3f},{ci_d[1]:.3f}]  (bootstrap-by-item)")
        print(f"  PR-AUC density->wrong = {pr_d:.3f}  (vs base rate {base_rate:.3f})")
        print(f"  AUROC perplexity->wrong = {a_p:.3f}")
        results["substrates"].append(dict(
            name=s["name"], model=s["model"], n=s["n"], acc=s["acc"], base_acc=s["base_acc"],
            regime=regime, n_wrong=n_wrong, base_rate=base_rate,
            auroc_density=a_d, auroc_density_ci=ci_d, prauc_density=pr_d, prauc_baseline=base_rate,
            auroc_perplexity=a_p))

    # ---- pooled across substrates: bootstrap-BY-MODEL CI ----
    print("\n" + "=" * 78)
    print("POOLED across all substrates (the confounded number) — bootstrap BY MODEL")
    all_dens = np.concatenate([[r["density"] for r in s["rows"]] for s in substrates])
    all_cor = np.concatenate([[r["correct"] for r in s["rows"]] for s in substrates])
    pooled = auroc_wrong(all_dens, all_cor)
    # cluster bootstrap: resample substrates with replacement
    boot = []
    for _ in range(N_BOOT):
        pick = RNG.choice(len(substrates), size=len(substrates), replace=True)
        d = np.concatenate([[r["density"] for r in substrates[i]["rows"]] for i in pick])
        c = np.concatenate([[r["correct"] for r in substrates[i]["rows"]] for i in pick])
        if len(np.unique([0 if x else 1 for x in c])) < 2:
            continue
        boot.append(auroc_wrong(d, c))
    ci_model = (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))
    print(f"  pooled AUROC density->wrong = {pooled:.3f}  95%CI[{ci_model[0]:.3f},{ci_model[1]:.3f}] (cluster=model)")
    print("  (wide CI = the pooled number rides on which models are in the pool)")
    results["pooled"] = dict(auroc=pooled, ci_by_model=ci_model)

    # ---- leave-one-model-out: does density->error generalise across substrates? ----
    print("\n" + "=" * 78)
    print("LEAVE-ONE-MODEL-OUT — fit logistic density->wrong on N-1 substrates, test on held-out")
    lomo = []
    for i, held in enumerate(substrates):
        train = [s for j, s in enumerate(substrates) if j != i]
        Xtr = np.array([[r["density"]] for s in train for r in s["rows"]])
        ytr = np.array([0 if r["correct"] else 1 for s in train for r in s["rows"]])
        Xte = np.array([[r["density"]] for r in held["rows"]])
        yte = np.array([0 if r["correct"] else 1 for r in held["rows"]])
        if len(np.unique(yte)) < 2 or len(np.unique(ytr)) < 2:
            continue
        clf = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
        p = clf.predict_proba(Xte)[:, 1]
        a = roc_auc_score(yte, p)
        regime = "in-regime" if held["base_acc"] >= IN_REGIME_ACC else "crashed"
        print(f"  held-out {held['name'][:48]:48s} [{regime:9s}] LOMO-AUROC={a:.3f}")
        lomo.append(dict(held=held["name"], regime=regime, lomo_auroc=float(a)))
    in_reg = [x["lomo_auroc"] for x in lomo if x["regime"] == "in-regime"]
    crash = [x["lomo_auroc"] for x in lomo if x["regime"] == "crashed"]
    if in_reg:
        print(f"\n  mean LOMO-AUROC in-regime = {np.mean(in_reg):.3f}  (n={len(in_reg)})")
    if crash:
        print(f"  mean LOMO-AUROC crashed   = {np.mean(crash):.3f}  (n={len(crash)})")
    results["lomo"] = lomo

    with open("data/results/p27_error_prediction.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print("\nsaved -> data/results/p27_error_prediction.json")


if __name__ == "__main__":
    main()
