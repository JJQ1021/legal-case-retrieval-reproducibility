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

`results/reference/` contains the outputs of the December 2026 rerun. The article's Tables 2 and 3 come from `aligned_full/`, produced by `scripts/evaluate_saved_runs.py` under the nine-test protocol above. `scripts/rebuild_tables.py` calculates descriptive summaries and differences from the unrounded aggregate scores in `exp1_main.csv`; it does not derive p values or confidence intervals.

`exp1_significance.csv` is written by `src/exp1_compare.py`. It contains NDCG comparisons against dense retrieval using the earlier randomisation estimator `b/B` and a five-comparison Holm family within each field mode, and it is not reported in the article. The helper functions in `src/evaluate.py` retain that estimator for compatibility with the additional experiment scripts.

## Additional experiments

Element density. `src/exp2_anchor.py` groups the test queries into quartiles of decisive-element density in the fact field. `src/exp2_gap_model.py` regresses the per-query dense − BM25 NDCG@30 gap on decisive-element density and query length, with and without offence fixed effects (HC3 standard errors), and reports Spearman correlations with overall and quantitative element density.

Threshold pairs. `src/exp3c_threshold.py` modifies each query in four ways: the first monetary amount ×10 (cross-band) or ×1.1 (within-band); 轻伤二级 to 重伤二级 (cross-band) or 轻伤一级 (within-band); all blood-alcohol values to 60 (cross-band) or ×0.8 (within-band); and the month of the first dated offence shifted by one month (irrelevant change). Original and modified queries search the whole corpus in the full-document field, and the outcome is the Jaccard similarity of the top 30 documents. Only pairs marked 1 in the manual verification column enter `exp3c_recompute.py`.

Wording variation. Rewrites are checked automatically; flagged rewrites and a 20% random sample are reviewed manually, and a manual decision overrides the automatic check. Overlap is the Jaccard similarity of the top 30 documents in the fact field. `src/exp4_tools.py robust` regresses the within-query difference in overlap (prosecution/defence pair minus neutral pair) on the corresponding difference in lexical similarity, defined as the Jaccard similarity of jieba token sets, with HC3 standard errors; the intercept is the stance effect. The number of differing documents is derived from Jaccard similarity as `30 − 60J/(1+J)`.
