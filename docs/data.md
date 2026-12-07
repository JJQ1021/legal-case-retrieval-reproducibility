# 数据获取与公开范围

本研究使用 LeCaRD v1。作者数据仓库为 https://github.com/myx666/LeCaRD ，论文 DOI 为 https://doi.org/10.1145/3404835.3463250 。作者 README 说明107个查询与10,700个候选实例；这些实例合并去重后的数量须由本地数据重新统计，不能将10,700等同于唯一文书数，也不能由此确认稿件中的8,716。

在自己的数据目录克隆作者仓库，记录 `git rev-parse HEAD`。按其 README 分别解压 `data/candidates/candidates1.zip` 与 `candidates2.zip` 到 `data/candidates`，保证最终结构如下：

```text
LeCaRD/data/
  query/query.json
  candidates/<query_id>/<doc_id>.json
  label/label_top30_dict.json
```

`LECARD_DIR` 指向上面的 `data` 目录。标注路径可用 `LECARD_LABEL_FILE` 明确指定。本代码需要 `{query_id: {doc_id: integer_grade}}`，等级0–3；不将无等级文书列表擅自转为最高等级。使用前核对真实字段与版本，记录候选压缩包、查询与标注文件的 SHA256。不要下载 LeCaRDv2 替代缺失的历史版本。

作者仓库列示 MIT 许可证（2026-12-07查看）。本次不据此重新分发裁判文本；保留作者原许可，并检查取得版本与文书来源的适用条件。原始查询、候选判决、标注全集、分块文本、模型向量和包含案情的人工表均不进入发布包。

公开派生数据仅包含 `archive/results/` 中的指标、方法名、匿名基准 query ID、相似度与计数，不含案情原文、裁判文书正文或人工改写。C3RD、CAIL压缩包和与本论文无关的LoCoMo文件也未收录。

参考文献：Ma, Y. et al. LeCaRD: A Legal Case Retrieval Dataset for Chinese Law System. SIGIR 2021, 2342–2348. https://doi.org/10.1145/3404835.3463250
