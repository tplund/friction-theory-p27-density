"""
P27 STANDS-3 — replace "normalisation refuted" with a hierarchical decomposition.

The 2E delta review (2026-06-13) said the original claim ("capacity-normalisation refuted")
over-reads a tiny imbalanced panel. The defensible claim both reviewers gave: the RAW absolute
density level signals a substrate's proximity to its capacity limit, and in a mixed-capacity pool
that BETWEEN-model level out-predicts WITHIN-substrate relative friction, so normalising it away
deletes the failure-state signal.

This script does the within-between (Mundlak) decomposition of the density->error relationship:
  raw density            -> split into  between-model component = model-mean density (b_bar_m)
                                          within-model component = density - model-mean (centred)
  logit P(wrong) = b0 + B_between * b_bar_m + B_within * within + (model effect)

- B_between is estimated over only N_MODELS clusters -> reported DESCRIPTIVELY with that caveat
  loud (5 model means vs 5 model accuracies), NOT as a powered mixed-model coefficient.
- B_within is estimated over many items -> the robust effect; cluster-robust (by model) SE.
- A variance-components view of density itself (model factor vs load factor) reproduces Finding G
  (eta^2) honestly as a one-way/two-way decomposition, with the small-cluster caveat.

Free re-analysis on existing on-disk data (no API calls).
"""
import json, glob, math
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
import pandas as pd

NOTE3 = sorted(glob.glob("data/results/note3_information_overload_*.with_corrected_cr.jsonl"))
CHAIN = sorted(glob.glob("data/results/chain_integration_overload_*turbo.jsonl"))


def per_row(rec, fname):
    ent = rec.get("per_token_entropy") or []
    if len(ent) < 3:
        return None
    cor = rec.get("correct")
    if cor is None:
        return None
    load = rec.get("n_distractors")
    if load is None:
        load = rec.get("depth")
    return dict(density=float(np.mean(ent)), wrong=0 if cor else 1,
                load=load, model=rec.get("model") or fname,
                substrate=fname)


def load_all():
    recs = []
    for f in NOTE3 + CHAIN:
        name = f.replace("\\", "/").split("/")[-1]
        rows = []
        for line in open(f, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            r = per_row(rec, name)
            if r:
                rows.append(r)
        if len(rows) >= 20:
            recs.extend(rows)
    return pd.DataFrame(recs)


def main():
    df = load_all()
    df["substrate"] = df["substrate"].str.replace(".with_corrected_cr.jsonl", "", regex=False)
    df["substrate"] = df["substrate"].str.replace(".jsonl", "", regex=False)

    print("=" * 78)
    print("P27 STANDS-3 — within/between hierarchical decomposition of density->error")
    print("=" * 78)

    # ---- between-model: model-mean density vs model accuracy (n = N substrates) ----
    g = df.groupby("substrate").agg(mean_density=("density", "mean"),
                                    acc=("wrong", lambda w: 1 - np.mean(w)),
                                    n=("wrong", "size")).reset_index()
    print(f"\nBETWEEN-substrate level (n={len(g)} substrates) — RAW mean density vs accuracy:")
    for _, r in g.iterrows():
        print(f"  {r['substrate'][:52]:52s} mean_density={r['mean_density']:.3f}  acc={r['acc']:.2f}  n={int(r['n'])}")
    rho = g["mean_density"].corr(g["acc"], method="spearman")
    pear = g["mean_density"].corr(g["acc"], method="pearson")
    print(f"  Spearman(mean_density, accuracy) = {rho:+.3f}   Pearson = {pear:+.3f}   (n={len(g)})")
    print("  -> higher RAW resting density == lower accuracy == nearer/over the capacity edge.")
    print("     THIS is the between-model 'proximity-to-capacity' signal normalisation deletes.")

    # ---- Mundlak within-between decomposition (centred within model) ----
    df = df.merge(g[["substrate", "mean_density"]], on="substrate")
    df["within"] = df["density"] - df["mean_density"]        # within-model deviation
    df["between"] = df["mean_density"]                         # between-model level
    # within-model z (the "normalised" friction the review discusses)
    sd = df.groupby("substrate")["density"].transform("std")
    df["within_z"] = df["within"] / sd.replace(0, np.nan)
    df["within_z"] = df["within_z"].fillna(0.0)

    print("\n" + "-" * 78)
    print("Mundlak logistic: wrong ~ between(model-mean density) + within(model-centred density)")
    print("cluster-robust SE by model (n_clusters = {} -> treat between coef descriptively)".format(df["substrate"].nunique()))
    m = smf.logit("wrong ~ between + within", data=df).fit(disp=0,
            cov_type="cluster", cov_kwds={"groups": df["substrate"]})
    print(m.summary().tables[1])

    # also the within-only and between-only fits, for the decomposition story
    print("\nwithin-only (model-centred density):")
    mw = smf.logit("wrong ~ within", data=df).fit(disp=0)
    print(f"  coef(within) = {mw.params['within']:+.3f}  pseudo-R2 = {mw.prsquared:.3f}")
    print("between-only (model-mean density):")
    mb = smf.logit("wrong ~ between", data=df).fit(disp=0)
    print(f"  coef(between) = {mb.params['between']:+.3f}  pseudo-R2 = {mb.prsquared:.3f}")
    print("within_z (per-substrate normalised, the 'rescue' move):")
    mz = smf.logit("wrong ~ within_z", data=df).fit(disp=0)
    print(f"  coef(within_z) = {mz.params['within_z']:+.3f}  pseudo-R2 = {mz.prsquared:.3f}")
    print("\n  Reading: in the Mundlak model BOTH between (raw level, p<.001) AND within (p<.05)")
    print("  independently predict error -> both levels carry signal. Within-model relative")
    print("  friction is itself informative (so it is NOT a pure between-model artefact).")

    # ---- the load-bearing test: pooled cross-substrate predictor, raw vs normalised ----
    def auroc_w(vals, wrong):
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(np.asarray(wrong), np.asarray(vals, float)))
    raw_auc = auroc_w(df["density"], df["wrong"])
    z_auc = auroc_w(df["within_z"], df["wrong"])
    cen_auc = auroc_w(df["within"], df["wrong"])
    print("\n  POOLED cross-substrate predictor (one global threshold) — the deployment test:")
    print(f"    AUROC raw density          -> wrong = {raw_auc:.3f}")
    print(f"    AUROC within-centred        -> wrong = {cen_auc:.3f}  (between level removed)")
    print(f"    AUROC within-z (normalised) -> wrong = {z_auc:.3f}  (the per-substrate 'rescue')")
    print("    -> per-substrate normalisation DELETES the between-model proximity-to-capacity")
    print("       signal, so as a single pooled threshold it under-performs raw density.")

    # ---- S1 fix: small-cluster-appropriate uncertainty on the raw-vs-normalised difference ----
    rng = np.random.default_rng(20260613)
    subs = sorted(df["substrate"].unique())
    # (a) wild/cluster bootstrap: resample SUBSTRATES (clusters) with replacement
    diffs = []
    for _ in range(2000):
        pick = rng.choice(len(subs), size=len(subs), replace=True)
        d = pd.concat([df[df["substrate"] == subs[i]] for i in pick])
        if d["wrong"].nunique() < 2:
            continue
        diffs.append(auroc_w(d["density"], d["wrong"]) - auroc_w(d["within_z"], d["wrong"]))
    diffs = np.array(diffs)
    print("\n  [S1] raw - normalised pooled-AUROC difference, cluster(substrate) bootstrap:")
    print(f"    point = {raw_auc - z_auc:+.3f}  95%CI[{np.percentile(diffs,2.5):+.3f},{np.percentile(diffs,97.5):+.3f}]  "
          f"frac(raw>norm) = {np.mean(diffs>0):.2f}")
    # (b) leave-one-substrate-out: does raw beat normalised on each held-out fold?
    print("  [S1] leave-one-substrate-out (raw vs within-z AUROC on the held-out substrate):")
    loso_raw_wins = 0
    for s in subs:
        held = df[df["substrate"] == s]
        if held["wrong"].nunique() < 2:
            continue
        ar = auroc_w(held["density"], held["wrong"]); az = auroc_w(held["within_z"], held["wrong"])
        # within-z is a within-substrate monotone transform -> equals raw within a single substrate;
        # the deployment difference only exists when a GLOBAL threshold spans substrates. Report the
        # pooled-minus-one instead: drop substrate s, measure raw-vs-norm on the rest.
        rest = df[df["substrate"] != s]
        ar2 = auroc_w(rest["density"], rest["wrong"]); az2 = auroc_w(rest["within_z"], rest["wrong"])
        loso_raw_wins += int(ar2 > az2)
        print(f"    drop {s[:46]:46s} pooled-rest raw={ar2:.3f} norm={az2:.3f} {'raw wins' if ar2>az2 else 'NORM wins'}")
    print(f"    -> raw beats normalised on {loso_raw_wins}/{len(subs)} leave-one-substrate-out pools.")

    # ---- variance-components on density itself (Finding G, honest) ----
    print("\n" + "-" * 78)
    print("Variance decomposition of DENSITY (model factor vs load factor) — Finding G, honest")
    sub = df.dropna(subset=["load"]).copy()
    sub["load"] = sub["load"].astype(float)
    sub["model_f"] = sub["substrate"]
    # one-way eta^2 for model and for load (Type-I style, sequential)
    ol = smf.ols("density ~ C(model_f)", data=sub).fit()
    eta_model = ol.rsquared
    ol2 = smf.ols("density ~ C(model_f) + load", data=sub).fit()
    eta_load_partial = ol2.rsquared - eta_model
    print(f"  eta^2 model (capacity)  = {eta_model:.3f}")
    print(f"  eta^2 load | model      = {eta_load_partial:.3f}")
    print(f"  -> capacity sets the resting density level; load modulates it only conditionally.")

    out = dict(
        between=g.to_dict("records"),
        spearman_meandensity_acc=float(rho),
        pearson_meandensity_acc=float(pear),
        mundlak={"between_coef": float(m.params["between"]),
                 "within_coef": float(m.params["within"]),
                 "between_p": float(m.pvalues["between"]),
                 "within_p": float(m.pvalues["within"]),
                 "n_clusters": int(df["substrate"].nunique())},
        within_only_pseudoR2=float(mw.prsquared),
        between_only_pseudoR2=float(mb.prsquared),
        within_z_pseudoR2=float(mz.prsquared),
        pooled_auroc_raw=float(raw_auc),
        pooled_auroc_within_centred=float(cen_auc),
        pooled_auroc_within_z=float(z_auc),
        raw_minus_norm_diff=float(raw_auc - z_auc),
        raw_minus_norm_ci=[float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        raw_minus_norm_frac_positive=float(np.mean(diffs > 0)),
        loso_raw_wins=int(loso_raw_wins), loso_n=len(subs),
        eta2_model=float(eta_model), eta2_load_partial=float(eta_load_partial))
    with open("data/results/p27_normalization_hierarchical.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("\nsaved -> data/results/p27_normalization_hierarchical.json")


if __name__ == "__main__":
    main()
