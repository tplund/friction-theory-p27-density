"""
Retrospective (2026-06-12, Tomas thread): is LIX (Bjornsson readability index of the
INPUT text) an operational measure of friction-DENSITY / errors? Free, on-disk data.

LIX = words/sentences + (long_words*100/words), long_word = >6 letters. It is a pure
TEXT-SIDE measure (no model, no logprobs) — so if it predicted the substrate's friction
it would be a free screen for "how hard is this text for the substrate".

Caveats baked into the interpretation:
  - LIX's sentence-length half is LENGTH, and we already found length does NOT raise density
    (over-explanation = template). So expect the length half to be noise for model density.
  - LIX's long-word half is by LETTER COUNT, not token rarity/surprise — a crude proxy for
    the rarity that actually drives an LLM's friction. So LIX is expected to be a WEAK model
    proxy (it may be a better HUMAN-substrate proxy = Paper 16 territory).
We test both directions honestly rather than assuming.

Correlate LIX(question) with: response density (mean per_token_entropy), pos0/parse
friction (most input-proximal), sum, response length, and correctness.
"""
import json, glob, re, math, sys
import numpy as np

FILES = sys.argv[1:] or [
    "data/results/gsm8k_cr_validation_qwen3_235b.with_corrected_cr.jsonl",
    "data/results/paper3_phase2_abstention_sqa_qwen3_235b.with_corrected_cr.jsonl",
    "data/results/e2_retrieval_vs_application_qwen_2_1_5b_instruct_powered.jsonl",
]

def lix(text):
    text = str(text)
    words = re.findall(r"\b[^\W\d_]+\b", text, flags=re.UNICODE)  # word tokens, no pure numbers
    nw = len(words)
    if nw == 0: return None
    sents = len(re.findall(r"[.!?:]", text)) or 1
    longw = sum(1 for w in words if len(w) > 6)
    return nw / sents + longw * 100.0 / nw

def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 5 or x.std() == 0 or y.std() == 0: return float("nan")
    return float(np.corrcoef(x, y)[0, 1])

def spearman(x, y):
    def rank(a):
        a = np.asarray(a, float); o = a.argsort(); r = np.empty(len(a)); r[o] = np.arange(len(a)); return r
    return pearson(rank(x), rank(y))

def auroc(values, labels):
    v = np.asarray(values, float); lab = np.asarray(labels, bool)
    pos, neg = v[~lab], v[lab]
    if len(pos) == 0 or len(neg) == 0: return float("nan")
    allv = np.concatenate([pos, neg]); si = allv.argsort(); sv = allv[si]
    rk = np.empty(len(allv)); i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and sv[j + 1] == sv[i]: j += 1
        rk[si[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    U = rk[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2
    return float(U / (len(pos) * len(neg)))

for f in FILES:
    rows = []
    qfield = None
    for line in open(f, encoding="utf-8", errors="replace"):
        line = line.strip()
        if not line: continue
        try: rec = json.loads(line)
        except: continue
        if qfield is None:
            qfield = next((x for x in ("question", "prompt", "prompt_text", "input", "problem") if x in rec), None)
        q = rec.get(qfield) if qfield else None
        ent = rec.get("per_token_entropy") or []
        if not q or not ent: continue
        L = lix(q)
        if L is None: continue
        cor = rec.get("correct")
        rows.append(dict(lix=L, density=float(np.mean(ent)), sum_ent=float(np.sum(ent)),
                         length=len(ent), pos0=rec.get("pos0_entropy"),
                         qwords=len(re.findall(r"\b\w+\b", str(q))),
                         correct=None if cor is None else bool(cor)))
    if len(rows) < 20:
        print(f"\n### {f.split('/')[-1].split(chr(92))[-1]}: too few rows ({len(rows)})"); continue
    lx = [r["lix"] for r in rows]; de = [r["density"] for r in rows]
    sm = [r["sum_ent"] for r in rows]; ln = [r["length"] for r in rows]
    qw = [r["qwords"] for r in rows]
    p0 = [r["pos0"] for r in rows if r["pos0"] is not None]
    p0lx = [r["lix"] for r in rows if r["pos0"] is not None]
    name = f.split("/")[-1].split("\\")[-1]
    print(f"\n### {name}")
    print(f"  n={len(rows)}  LIX mean={np.mean(lx):.1f} sd={np.std(lx):.1f} range[{min(lx):.0f},{max(lx):.0f}]  density mean={np.mean(de):.3f}")
    print(f"  LIX vs response density:  Pearson={pearson(lx, de):+.3f}  Spearman={spearman(lx, de):+.3f}")
    if p0: print(f"  LIX vs pos0/parse friction: Pearson={pearson(p0lx, p0):+.3f}  Spearman={spearman(p0lx, p0):+.3f}")
    print(f"  LIX vs response length:   Pearson={pearson(lx, ln):+.3f}   (LIX leaking into output length?)")
    print(f"  LIX vs question wordcount:Pearson={pearson(lx, qw):+.3f}   (how length-driven is LIX here?)")
    cors = [r["correct"] for r in rows if r["correct"] is not None]
    if cors and 0 < np.mean(cors) < 1:
        lx_c = [r["lix"] for r in rows if r["correct"] is not None]
        de_c = [r["density"] for r in rows if r["correct"] is not None]
        print(f"  AUROC LIX     -> WRONG: {auroc(lx_c, cors):.3f}   (does hard-to-read input predict errors?)")
        print(f"  AUROC density -> WRONG: {auroc(de_c, cors):.3f}   (substrate friction, for comparison)")
