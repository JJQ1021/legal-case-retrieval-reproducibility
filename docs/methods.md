# Retrieval and evaluation protocol

## Retrieval

The primary comparison uses BM25, BGE-M3 dense retrieval and reciprocal rank fusion of their document rankings. RRF uses a rank constant of 60. Additional methods in the implementation include BGE-M3 learned sparse retrieval and a normalised dense–sparse score mixture. The mixture weight is selected on development queries and is independent of the RRF constant.

Documents are segmented into 500-character chunks with a 100-character overlap and a maximum of 40 chunks per document. A document receives the maximum score among its chunks. Full-document and rule-extracted fact fields are indexed and evaluated separately. Ties in the packaged retrieval implementation are resolved deterministically by document identifier.

## Metrics

Recall@10, Recall@30 and Recall@100 use relevance grades of at least 2. NDCG@30 uses gains of `2**grade - 1` and logarithmic position discounts. Unjudged documents have zero gain under this evaluation convention. Scores are macro-averaged across query IDs. The scope is the merged candidate corpus, with original per-query candidate pools as a separate reranking condition.

## Paired evaluation of new runs

`scripts/evaluate_saved_runs.py` reads saved rankings, graded labels and a saved development/test split. It requires disjoint development and test IDs, complete rankings for the three primary methods, unique document IDs and finite scores on a common evaluation set. All descriptive averages and pairwise differences use those same query IDs.

The entry point compares all three method pairs on Recall@30, Recall@100 and NDCG@30. It uses 10,000 paired sign-randomisation samples, with the two-sided Monte Carlo p value `(b + 1)/(B + 1)`, where `b` counts randomised absolute mean differences at least as large as the observed difference. Paired percentile-bootstrap intervals use 10,000 resamples. The default random seed is 42.

Holm correction covers nine tests within each field mode. The full-document analysis is primary and the fact-extraction analysis exploratory. Joint confirmatory conclusions across both modes require a jointly specified test family. Bootstrap intervals are pointwise 95% intervals, rather than simultaneous intervals.

The evaluator exports per-query scores, actual sample size, method differences, confidence intervals, raw and adjusted p values, resampling settings and input hashes. Recall differences are stored as proportions; multiply them by 100 to express percentage points.

## Reference outputs

`results/reference/` preserves retained numerical outputs. `scripts/rebuild_tables.py` calculates descriptive summaries and differences from the unrounded aggregate scores. It does not derive p values or confidence intervals from those averages.

The historical `exp1_significance.csv` contains NDCG comparisons against dense retrieval. It uses the original randomisation estimator `b/B` and a five-comparison Holm family within each field mode. Those entries are historical outputs, distinct from the nine-test new-run protocol above. The helper functions in `src/evaluate.py` retain that earlier estimator for compatibility with additional experiment scripts.

## Additional experiment inputs

Threshold analyses require the paired raw numerical measurements and manually verified inclusion decisions. The numerical decisions are released as `exp3c_verified_labels.csv`; original case context remains outside the repository. Wording analyses require the original and rewritten query texts, their fidelity-review decisions and corresponding rankings. The retained wording script expects `runs_all_fact.json`; users must explicitly generate rankings for the intended query set before using it. Qualitative omission categories require completed human annotations and should not be inferred from an unfilled export worksheet.
