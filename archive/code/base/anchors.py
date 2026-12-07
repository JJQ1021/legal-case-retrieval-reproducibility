# -*- coding: utf-8 -*-
"""
法律锚点抽取：从案情描述中识别对定罪量刑有决定意义的精确要素。

规则方法一定有漏抽误抽，务必用 exp2 导出的样本做人工核验并在论文中报告准确率。
"""
import re

CN_NUM = "零一二三四五六七八九十百千万亿两"

PATTERNS = {
    # 法条编号
    "法条": re.compile(rf"第[{CN_NUM}\d]{{1,8}}条(?:之[{CN_NUM}\d]{{1,3}})?"),
    # 金额：阿拉伯数字或中文数字 + 元/万元
    "金额": re.compile(rf"(?:人民币)?[\d{CN_NUM}][\d{CN_NUM}\.,]*\s*(?:万元|余元|元|万)"),
    # 毒品、物品重量
    "重量": re.compile(rf"[\d{CN_NUM}][\d{CN_NUM}\.]*\s*(?:千克|公斤|克|吨|毫升|升)"),
    # 伤情等级
    "伤情": re.compile(r"(轻微伤|轻伤[一二]级|重伤[一二]级|轻伤|重伤|死亡|残疾|[一二三四五六七八九十]级伤残)"),
    # 日期与期间
    "日期": re.compile(r"\d{4}\s*年(?:\s*\d{1,2}\s*月)?(?:\s*\d{1,2}\s*日)?"),
    # 量刑情节
    "情节": re.compile(
        r"(入户|持械|携带凶器|多次|结伙|未遂|中止|预备|自首|立功|坦白|累犯|"
        r"从犯|主犯|胁从犯|教唆|认罪认罚|退赃|退赔|谅解|缓刑|数额较大|数额巨大|数额特别巨大)"),
    # 主体身份
    "主体": re.compile(r"(未成年人|已满十[四五六七]周岁|国家工作人员|公司员工|无业|累犯)"),
    # 次数
    "次数": re.compile(rf"[\d{CN_NUM}]{{1,4}}\s*(?:次|起|人|名|辆|部|台)"),
}

# 对定罪量刑有决定意义的类型（用于"是否含决定性锚点"分组）
DECISIVE = {"法条", "金额", "重量", "伤情", "情节", "主体", "次数"}


def extract(text: str) -> dict:
    """返回 {类型: [匹配到的字符串]}"""
    return {k: p.findall(text) for k, p in PATTERNS.items()}


def flatten(found: dict) -> list:
    out = []
    for k, vs in found.items():
        for v in vs:
            out.append((k, v if isinstance(v, str) else v[0]))
    return out


def anchor_stats(text: str) -> dict:
    """返回一组可直接进回归模型的特征。"""
    found = extract(text)
    items = flatten(found)
    n_dec = sum(1 for k, _ in items if k in DECISIVE)
    n_len = max(len(text), 1)
    return {
        "n_anchor": len(items),
        "n_decisive": n_dec,
        "anchor_density": len(items) / n_len * 100,      # 每百字锚点数
        "decisive_density": n_dec / n_len * 100,
        "has_decisive": int(n_dec > 0),
        "has_amount": int(len(found["金额"]) > 0),
        "has_article": int(len(found["法条"]) > 0),
        "has_injury": int(len(found["伤情"]) > 0),
        "has_circumstance": int(len(found["情节"]) > 0),
        "query_len": len(text),
        "anchors": items,
    }


if __name__ == "__main__":
    demo = ("2019年3月15日晚，被告人张某伙同李某持械入户，窃得现金人民币8000元及"
            "金项链一条，致户主轻伤二级。张某系累犯，到案后如实供述。")
    st = anchor_stats(demo)
    print("锚点：", st["anchors"])
    print({k: v for k, v in st.items() if k != "anchors"})
