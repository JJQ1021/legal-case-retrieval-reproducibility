# Data acquisition

Use LeCaRD v1 from the [authors' repository](https://github.com/myx666/LeCaRD). Record the dataset commit and checksums of the acquired files. LeCaRDv2 is a different dataset and should be evaluated as a separate experimental condition.

Extract `data/candidates/candidates1.zip` and `candidates2.zip` inside `data/candidates/`. Depending on the archive version, `candidates2.zip` may extract into a nested folder such as `similar_case/candidates2/`; move its query folders up so that every query folder sits directly under `candidates/`. Five query identifiers are negative numbers (`-1071`, `-3859`, `-5180`, `-743`, `-991`); shell commands that list or loop over these folders should use `--` or `find` so that the names are not read as options. After extraction there should be 107 query folders, each containing 100 candidate files. The resulting layout should be:

```text
LeCaRD/data/
  query/query.json
  candidates/<query_id>/<document_id>.json
  label/label_top30_dict.json
```

Set `LECARD_DIR` to the `data` directory above. Set `LECARD_LABEL_FILE` if the graded label file has a different location. The loader expects a dictionary mapping query IDs to document IDs and integer relevance grades; ungraded document lists are not converted to graded labels.

Before running retrieval, confirm the query, document and relevance-label schema. The preprocessing output records usable-query counts, excluded queries, corpus size and fact-extraction fallback counts. Corpus size refers to unique retained candidate judgments, rather than the number of query–candidate instances in the source dataset.

## Distribution scope

This repository distributes code and derived numerical measurements. Original judgments, query text, complete relevance annotations, rewritten case text, embeddings and model checkpoints are obtained or generated separately. Consult and retain the dataset authors' licence and applicable source-data terms.

`results/reference/` contains aggregate metrics, query identifiers, similarity measurements, counts and verification flags. It contains no judgment bodies or query narratives. `SHA256SUMS` records the checksums of the released reference files.
