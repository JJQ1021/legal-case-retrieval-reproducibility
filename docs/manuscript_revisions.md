# Table 2与Table 3修改文本

以下文本采用现存汇总输出能支持的描述性结果。原论文不直接覆盖。实际测试集ID和原始排名恢复后，再补入统一重算的推断统计与样本数。

## Table 2

保留原Recall数值，并明确全文字段与混合算法。建议标题：

**Table 2. Recall in the merged candidate corpus using full-document retrieval (%)**

| Retrieval method | Recall@10 | Recall@30 | Recall@100 |
|---|---:|---:|---:|
| BGE-M3 dense | 15.2 | 33.2 | 60.6 |
| BM25 | 22.4 | 46.6 | 74.5 |
| RRF of BGE-M3 dense and BM25 | 23.5 | 48.1 | 79.0 |

建议表注：

Recall is computed against the annotated documents with relevance grades of at least 2. Results are macro-averaged across queries and use the full-document field. The hybrid method combines the dense and BM25 document rankings by reciprocal rank fusion with k = 60. Unjudged documents contribute no relevance gain under the evaluation protocol.

最终稿须在该注补入实际核实的n；现存汇总表不含n，不能直接填102或72。8,716只保留为原稿报告值，待corpus文件确认。原“whole corpus”建议改为“merged candidate corpus”，因为保存代码只合并候选文书，未检索全部43,000余篇背景语料。

## Table 3

现阶段用描述性表替换含不可核实p值的表；无需在正文保留“Before final submission...”内部提醒。

**Table 3. Descriptive differences between retrieval methods in the full-document setting**

| Comparison | Recall@30 difference (percentage points) | Recall@100 difference (percentage points) | NDCG@30 difference |
|---|---:|---:|---:|
| BM25 − BGE-M3 dense | +13.39 | +13.83 | +0.1332 |
| RRF − BGE-M3 dense | +14.88 | +18.34 | +0.1467 |
| RRF − BM25 | +1.49 | +4.51 | +0.0135 |

建议表注：

Differences are calculated from the unrounded aggregate scores used for Table 2. Recall differences are expressed in percentage points; NDCG differences are expressed on the original metric scale. This table reports descriptive comparisons.

## Table 2后替换段落

In the merged candidate corpus, the first 100 results recover 60.6% of the annotated relevant documents with dense semantic retrieval, 74.5% with BM25, and 79.0% with RRF. Thus, between 21.0% and 39.4% of the annotated relevant documents remain outside the first 100 positions. These results measure omission relative to the available relevance annotations. They show that extending inspection depth improves coverage while leaving a substantial share of annotated relevant material unretrieved.

## Table 3后替换段落

The full-document results show higher recall and NDCG@30 for BM25 and RRF than for dense semantic retrieval. Relative to BM25, RRF increases Recall@30 by 1.49 percentage points, Recall@100 by 4.51 percentage points, and NDCG@30 by 0.0135. The larger gain at depth 100 indicates that the benefit of RRF is more pronounced in deeper recall than at depth 30. This pattern supports distinguishing the quality of early ranking from the coverage achieved by inspecting a longer result list.

撤回原“Recall@30和NDCG不显著”“Recall@100显著”“mainly recovers documents beyond first30”的推断性或位置机制表述。均值改善不足以证明具体文书来自何位置，也不能证明无差异。

## 方法段的处理

现在可准确说明算法和指标的文本：

The evaluation compares BM25 lexical retrieval, BGE-M3 dense retrieval, and reciprocal rank fusion of their document rankings. Documents are divided into overlapping 500-character chunks, with an overlap of 100 characters and a maximum of 40 chunks per document. Document scores use the maximum chunk score. Recall@10, Recall@30 and Recall@100 use relevance grades of at least 2; NDCG@30 uses gains of 2^grade − 1. Unjudged documents receive zero gain. The full-document and fact-extraction settings are analysed separately.

原“30%dev、72test；无需调参方法102查询”的段落不能作为已证实事实保留。代码设计是所有方法同一test集，RRF没有待选alpha，alpha只用于dense+sparse的分数融合。应先恢复split/runs后写清每表实际ID集。

若依本仓库统一协议重新运行，两表共同采用test集，再使用以下统计方法文字，并从新输出补入实际n：

All three methods are evaluated on the same held-out queries. Pairwise differences in Recall@30, Recall@100 and NDCG@30 are assessed using 10,000 paired sign-randomisation samples. Monte Carlo p values are calculated as (b + 1)/(10,001), where b is the number of randomised absolute mean differences at least as large as the observed difference. Paired percentile bootstrap intervals use 10,000 resamples. Holm adjustment is applied to the nine comparisons in the primary full-document analysis. The fact-extraction analysis is reported separately as exploratory. Confidence intervals are pointwise 95% intervals.

这段描述新协议，只有运行完成后才可写成已经实施。

## Data availability

公开仓库已建立。下面声明提供真实地址，并区分可公开的代码与尚未找回的历史材料：

The study uses the LeCaRD dataset, available from its authors at https://github.com/myx666/LeCaRD. The accompanying code package is available at https://github.com/JJQ1021/legal-case-retrieval-reproducibility. It preserves the available analysis scripts and derived numerical outputs and includes procedures for rerunning retrieval and paired evaluation. It excludes original judgment texts and query texts. The historical query-level rankings and evaluation split were not retained in the available experiment archive.

原排名或划分找回后同步更新最后一句。该缺失直接影响推断统计复现，应保留一次明确说明。
