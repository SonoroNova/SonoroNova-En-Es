# Analysis scripts

Each script regenerates one part of the paper. Input and output paths are set
at the top of `common.py`, which also holds the benchmark loader and the
speaker-clustered paired tests.

| Script | Paper | Output |
|---|---|---|
| `release_stats.py` | Table 1, Sections 3.4 and 4 counts | `release_stats.csv` |
| `table3.py` | Table 3 (run first; the figures and `compounding.py` read its output) | `table3_canonical.csv` |
| `seamless_paired.py` | Finding 1 | `seamless_paired.csv` |
| `mixed_effects.py` | Finding 2, Table 4 | `mixed_effects_variance.csv` |
| `mixed_effects_engine_subsets.py` | Appendix B, Table 7 | `mixed_effects_engine_subsets.csv` |
| `closed_model_tests.py` | Finding 3 | `closed_model_tests.csv` |
| `compounding.py` | Finding 4 | printed |
| `downstream.py` | Finding 5, Tables 5 and 6, Appendix A | `downstream_scores.csv`, `downstream_contrasts.csv` |
| `dnsmos_padding.py` | Section 5.2, DNSMOS padding exposure | `dnsmos_padding.csv` |
| `make_pipeline_figure.py`, `make_cascade_heatmap.py`, `make_gap_vs_wer.py` | Figures 1-3 | `FIGURES` in `common.py` |

Inputs:
- the per-utterance benchmark scores of the 16 cascades and the reference systems;
- the downstream predictions;
- `pool_index.csv.gz`, the filtered source pool with each utterance's release
  status, built by `make_pool_index.py` from pipeline outputs;
- for `release_stats.py` and `dnsmos_padding.py`, the released manifest
  (`manifest.parquet` from Hugging Face), given as the first argument or placed
  at the repository root.

Requires `numpy`, `pandas`, `scipy`, `statsmodels`, `matplotlib`, `seaborn` and
`sacrebleu` 2.6.0.
