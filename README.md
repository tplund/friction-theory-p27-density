# Friction as a Measurement of the Model — data & code (Paper 27)

Reproducibility release for **Pødenphant Lund, T. (2026). *Friction as a Measurement of the Model: What Per-Token Entropy Density Measures, and When It Is Diagnostic*. Zenodo.** https://doi.org/10.5281/zenodo.20679635

This repository holds the item-level data, the raw model-output logs, the analysis scripts, and a script-to-dataset manifest that regenerate every number in §4–§8 of the paper.

## What density is

For each generated token a language model exposes a distribution over its vocabulary. **Density** is the per-token mean Shannon entropy of that distribution over the realised answer span — the spread of probability mass over the routes that did *not* win. The paper characterises density as a measurement instrument: how it relates to perplexity, when it is diagnostic of error, the role of its absolute level, and what it is not.

## Layout

```
scripts/                                  analysis + generation code (plain Python, no local package)
  analyze_density_vs_perplexity.py        §4 greedy baseline: density≈perplexity is mechanical
  p27_density_perplexity_divergence.py    §4 NEW run: temperature sweep (needs a Together API key)
  analyze_p27_divergence.py               §4 divergence analysis (runs on the released JSONL)
  analyze_p27_error_prediction.py         §5 per-substrate AUROC + bootstrap CIs + PR-AUC + LOMO
  analyze_p27_normalization_hierarchical.py §6 within/between (Mundlak) + cluster-bootstrap + LOSO
  analyze_p27_topk_mass.py                §2/§8 top-5 truncated-entropy tail-mass report
  export_p27_item_level.py                regenerates the item-level CSVs + MANIFEST from the raw logs
  analyze_lix_vs_density.py               §7 LIX null control (external inputs — see note below)
data/
  results/
    p27_item_level/*.csv + MANIFEST.json  one row per item (828 rows, 5 substrates) + the script map
    note3_information_overload_*.jsonl     raw greedy logs (distractor-load QA) — §5–§7 inputs
    chain_integration_overload_*turbo.jsonl raw greedy logs (depth-integration) — §5–§7 inputs
    p27_density_perplexity_divergence.jsonl raw sampled-decoding logs (T∈{0,0.7,1.0}, 2 models) — §4
    p27_*.json                            saved analysis outputs (reference values)
  encoding_battery_pilot/v13b_icl_ft_equivalence/
    facts.jsonl, cloze.jsonl              the 47 in-context facts + 50 cloze items (synthetic stimuli)
```

The five **substrates** (model × task) are: Meta-Llama-3-8B-Instruct-Lite (distractor QA), Qwen2.5-7B-Instruct-Turbo (distractor QA and depth-integration), Llama-3.3-70B-Instruct-Turbo (depth-integration), and Qwen2-1.5B-Instruct (distractor QA). Each item row carries: model id, substrate id, item id, load condition, decoding, span length, density, perplexity, the first realised tokens, the full per-token entropy list, and the correctness label.

## Reproduce

```bash
pip install -r requirements.txt
python scripts/analyze_p27_error_prediction.py          # §5 table + LOMO
python scripts/analyze_p27_normalization_hierarchical.py # §6 Mundlak + raw-vs-normalised AUROC
python scripts/analyze_p27_topk_mass.py                  # §2/§8 tail-mass
python scripts/analyze_density_vs_perplexity.py          # §4 greedy baseline
python scripts/analyze_p27_divergence.py                 # §4 sampling-sweep divergence
```

Run from the repository root (the scripts read `data/results/...` by relative path). Every reported number in §4–§8 regenerates from the bundled data; `data/results/p27_*.json` holds the saved outputs to diff against.

### Regenerating the §4 sampling sweep (optional, needs an API key)

`scripts/p27_density_perplexity_divergence.py` calls the Together API. Put `TOGETHER_API_KEY=...` in a `.env` file at the repo root, then `python scripts/p27_density_perplexity_divergence.py --smoke` to verify, and run without `--smoke` for the full sweep. The released `p27_density_perplexity_divergence.jsonl` is the exact output we analysed, so the analysis is reproducible without re-running generation.

### Note on the §7 LIX control

`analyze_lix_vs_density.py` reproduces the §7 result that surface readability (LIX) is not an operational measure of LLM friction. Its inputs are larger external evaluation logs (GSM8K, SimpleQA, a retrieval set) that are **not bundled** in this minimal release; the script and the `MANIFEST.json` entry document exactly what it needs. The core measurement results (§4–§6, §8) are fully reproducible from the data here.

## Companion papers (Friction Theory series)

This paper characterises the measurement of the *model*. It cites — and does not claim — the unifying law (Paper 0, https://doi.org/10.5281/zenodo.19462499), the critical-slowing-down early-warning (Paper 2E), the measurement of the *mind* (Paper 21), and the human-readability side (Paper 16).

## Licence

CC BY 4.0 — see [LICENSE](LICENSE). Please cite the paper (concept DOI https://doi.org/10.5281/zenodo.20679635).
