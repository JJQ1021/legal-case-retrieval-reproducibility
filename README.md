# Legal Case Retrieval Experiments

Code and derived numerical results for experiments on lexical, dense and hybrid retrieval of Chinese criminal cases using LeCaRD v1. The implementation includes preprocessing, BM25, BGE-M3 dense and learned sparse retrieval, reciprocal rank fusion, recall and NDCG evaluation, and paired statistical analysis.

## Repository structure

| Directory | Contents |
|---|---|
| `src/` | Retrieval, preprocessing and experiment implementations |
| `scripts/` | Baseline workflow and evaluation entry points |
| `results/reference/` | Outputs of the December 2026 rerun, verification decisions without case text, and environment records |
| `tests/` | Metric, statistical and evaluation integration checks |
| `docs/data.md` | Data acquisition and redistribution scope |
| `docs/methods.md` | Retrieval and evaluation protocol |

## Installation

Use Python 3.11 or later. For analysis and tests:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt
python -m unittest discover -s tests -v
```

For retrieval, install PyTorch for the intended CPU or CUDA environment, then install `requirements.txt`. These dependency ranges support new runs; they are not a reconstruction of the original execution environment. Save the installed package versions, model snapshot identifier and device configuration with each run.

## Data

Obtain LeCaRD v1 from the [dataset authors](https://github.com/myx666/LeCaRD). Follow [the acquisition instructions](docs/data.md) to extract the candidate files. Original judgments, query texts and complete relevance annotations are not distributed here.

## Run retrieval and evaluation

Use a pinned local BGE-M3 snapshot and a new work directory for each configuration:

```bash
export LECARD_DIR=/absolute/path/to/LeCaRD/data
export BGE_M3_PATH=/absolute/path/to/bge-m3/snapshot
export LEGAL_IR_WORK=/absolute/path/to/run/work
export LEGAL_IR_RESULTS=/absolute/path/to/run/results
export USE_FP16=0
bash scripts/run_baseline.sh
```

The workflow prepares the corpus, builds indices, runs full-document and fact-extraction retrieval, and evaluates the three primary methods on the same test-query IDs. Outputs include per-query metrics, descriptive summaries, paired comparisons and evaluation metadata. Existing indices are reused; changing the data, model, precision or chunk configuration requires a new work directory.

## Reference outputs

`results/reference/` holds the outputs of a complete rerun carried out on 8–9 December 2026 with the code in this repository. The run used all 107 LeCaRD v1 queries, a merged corpus of 9,088 judgments and a 32/75 development/test split (`split.json`, seed 42). The BGE-M3 snapshot, Python packages and GPU used are recorded in `results/reference/environment/`, and `SHA256SUMS` lists checksums of every released file.

These outputs supersede the reference files released earlier (still available in the git history). The earlier outputs came from a run in which five queries with negative identifiers (`-1071`, `-3859`, `-5180`, `-743`, `-991`) were missing from the extracted data, and some of their source scripts were not included in the repository.

| Article content | Reference file |
|---|---|
| Tables 2 and 3 (full-document field) | `aligned_full/table2.csv`, `aligned_full/table3.csv` |
| Exploratory fact field | `aligned_fact/table2.csv`, `aligned_fact/table3.csv` |
| Table 4 | `exp1_candidate_only.csv`, `aligned_full/table2.csv` |
| Table 5 and the element-density regression | `exp2_anchor_groups.csv`, `exp2_gap_model.txt` |
| Threshold experiment (Table 6 and section 4.4) | `exp3c_final.csv`, `exp3c_raw.csv`, `exp3c_month_summary.csv`, `exp3c_verification.csv` |
| Wording experiment (Table 7 and section 4.5) | `exp4_tests.csv`, `exp4_robust.csv`, `exp4_summary.txt`, `exp4_verification.csv` |

`exp1_significance.csv` and `exp2_regression.txt` are by-products of the experiment scripts and are not reported in the article: the former uses an earlier randomisation estimator (see `docs/methods.md`), and the latter models a dense–sparse score fusion rather than the semantic–lexical gap analysed in the article.

To recompute descriptive summaries from the reference files using only the standard library:

```bash
python scripts/rebuild_tables.py
```

## Additional experiments

Run these after `scripts/run_baseline.sh`, with the same environment variables:

```bash
# Legal-element density (section 4.3)
python src/exp2_anchor.py
python src/exp2_gap_model.py

# Threshold pairs (section 4.4): generate pairs, build the verification sheet,
# complete the manual column, then recompute
python src/exp3c_threshold.py
python src/exp3c_annotate_helper.py
python src/exp3c_recompute.py

# Wording variation (section 4.5); requires DEEPSEEK_API_KEY
python src/exp4_paraphrase.py step1        # generate rewrites and the check sheet
python src/exp4_tools.py runs-all          # rankings of the original queries
python src/exp4_paraphrase.py step2        # after completing the manual review column
python src/exp4_tools.py robust
```

`exp3c_add_reference.py` and `exp4_tools.py rebuild`/`add-ref` were used in the December 2026 rerun to reuse rewrites generated in September 2026 and to display earlier screening notes beside, not in place of, the manual decision columns. `exp3_perturb.py` and `exp5_export_cases.py` are exploratory and are not reported in the article.

Language-model rewrites were generated through the DeepSeek API with the model identifier `deepseek-flash` at temperature 0.3: 408 rewrites on 22 September 2026 and 20 rewrites on 9 December 2026. The rewritten texts are not redistributed because they are derived from the query narratives.

After all experiments have finished, the release files are produced with:

```bash
python scripts/export_reference_outputs.py --results "$LEGAL_IR_RESULTS" --work "$LEGAL_IR_WORK" \
    --env-dir /path/to/env_files --model-revision /path/to/bge_m3_revision.txt
```

The export drops query text, rewritten text and case context from the verification worksheets. Check the free-text note columns before publishing.

See [the methods document](docs/methods.md) for units, test families and statistical procedures.

## Data reference

Ma, Y. et al. *LeCaRD: A Legal Case Retrieval Dataset for Chinese Law System.* Proceedings of SIGIR 2021, 2342–2348. [doi:10.1145/3404835.3463250](https://doi.org/10.1145/3404835.3463250).
