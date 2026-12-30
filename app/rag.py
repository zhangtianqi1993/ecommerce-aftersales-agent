"""售后政策 RAG：BM25 + 字符 n-gram TF-IDF 向量混合召回与规则重排。

不依赖外部embedding服务即可离线复现；回答强制附带条款来源(clause_id)。
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from .policies import POLICIES, PolicyClause


def tokenize(text: str) -> list[str]:
    """中文字符 bigram + 英文/数字词元，免分词器依赖。"""
    text = text.lower()
    tokens = re.findall(r"[a-z0-9]+", text)
    zh = "".join(re.findall(r"[\u4e00-\u9fff]", text))
    tokens.extend(zh[i : i + 2] for i in range(len(zh) - 1))
    if len(zh) == 1:
        tokens.append(zh)
    return tokens


class PolicyRAG:
    def __init__(self, clauses: list[PolicyClause] | None = None, alpha: float = 0.5, vector_store: Any = None):
        self.clauses = clauses or POLICIES
        self.alpha = alpha  # BM25 权重；向量权重为 1-alpha
        self.vector_store = vector_store
        self.docs = [tokenize(c.title + " " + c.text + " " + " ".join(c.tags)) for c in self.clauses]
        self.doc_tf = [Counter(d) for d in self.docs]
        self.doc_len = [len(d) for d in self.docs]
        self.avg_len = sum(self.doc_len) / len(self.doc_len)
        self.df: Counter = Counter()
        for d in self.docs:
            for t in set(d):
                self.df[t] += 1
        self.n = len(self.docs)

    def _idf(self, term: str) -> float:
        return math.log(1 + (self.n - self.df[term] + 0.5) / (self.df[term] + 0.5))

    def _bm25(self, q_terms: list[str], idx: int) -> float:
        k1, b = 1.5, 0.75
        score = 0.0
        for t in q_terms:
            tf = self.doc_tf[idx].get(t, 0)
            if tf:
                score += self._idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * self.doc_len[idx] / self.avg_len))
        return score

    def _vec_sim(self, q_terms: list[str], idx: int) -> float:
        q_tf = Counter(q_terms)
        q_norm = math.sqrt(sum((tf * self._idf(t)) ** 2 for t, tf in q_tf.items())) or 1.0
        d_norm = math.sqrt(sum((tf * self._idf(t)) ** 2 for t, tf in self.doc_tf[idx].items())) or 1.0
        dot = sum(q_tf.get(t, 0) * tf * (self._idf(t) ** 2) for t, tf in self.doc_tf[idx].items())
        return dot / (q_norm * d_norm)

    def _rerank_bonus(self, query: str, clause: PolicyClause) -> float:
        """标签命中重排：显式标签命中视为高置信来源。"""
        return 0.15 * sum(1 for tag in clause.tags if tag in query)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        if self.vector_store is not None:
            return self.vector_store.search(query, top_k=top_k)
        q_terms = tokenize(query)
        bm25_scores = [self._bm25(q_terms, i) for i in range(self.n)]
        vec_scores = [self._vec_sim(q_terms, i) for i in range(self.n)]
        max_bm25 = max(bm25_scores) or 1.0

        scored = []
        for i, clause in enumerate(self.clauses):
            hybrid = self.alpha * (bm25_scores[i] / max_bm25) + (1 - self.alpha) * vec_scores[i]
            final = hybrid + self._rerank_bonus(query, clause)
            scored.append({
                "clause_id": clause.clause_id,
                "title": clause.title,
                "text": clause.text,
                "score": round(final, 4),
                "bm25": round(bm25_scores[i], 4),
                "vector": round(vec_scores[i], 4),
            })
        scored.sort(key=lambda x: x["score"], reverse=True)
        # 相关性阈值：过滤弱相关条款，避免"有引用但无依据"的伪溯源
        return [x for x in scored if x["score"] >= 0.30][:top_k]
