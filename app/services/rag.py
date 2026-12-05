"""知识库 RAG：char-bigram BM25 → top8 → 规则重排 → top3；回答必须带来源。

离线可用、无外部 embedding 依赖（EMBEDDING_ENABLED 预留 bge-m3 向量召回接口，默认关闭）。
实时数据问题由 llm_router 意图路由强制走工具，不会进入本模块。
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.config import get_settings

STOP_CHARS = set("的了是在和与及或就都而也么吗呢啊吧这那哪些个我你他她它们")


def _clean(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", str(text or "").lower())


def tokenize(text: str) -> list[str]:
    """中文按字符 bigram 切分（不足 2 字时退化为单字），英文/数字按整词。"""
    cleaned = _clean(text)
    tokens: list[str] = re.findall(r"[a-z0-9]+", str(text or "").lower())
    tokens = [token for token in tokens if len(token) > 1]
    chars = [ch for ch in cleaned if ch not in STOP_CHARS]
    if len(chars) == 1:
        tokens.append(chars[0])
    for i in range(len(chars) - 1):
        tokens.append(chars[i] + chars[i + 1])
    return tokens


def _load_documents() -> list[dict[str, Any]]:
    settings = get_settings()
    directory = Path(settings.knowledge_dir)
    docs: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.jsonl")):
        with open(path, encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                for key in ("id", "title", "content", "category", "source"):
                    if not item.get(key):
                        raise ValueError(f"知识库 {path.name}:{line_no} 缺少字段 {key}")
                item["file"] = path.name
                item["tokens"] = tokenize(f"{item['title']} {item['content']} {item['category']}")
                docs.append(item)
    if len(docs) < 30:
        raise ValueError(f"知识库条目不足 30 条（当前 {len(docs)}）")
    return docs


class KnowledgeBase:
    def __init__(self, docs: list[dict[str, Any]] | None = None, k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs if docs is not None else _load_documents()
        self.k1 = k1
        self.b = b
        self.doc_freq: Counter[str] = Counter()
        for doc in self.docs:
            for token in set(doc["tokens"]):
                self.doc_freq[token] += 1
        self.avgdl = sum(len(doc["tokens"]) for doc in self.docs) / max(len(self.docs), 1)
        self._tf = [Counter(doc["tokens"]) for doc in self.docs]

    def _idf(self, token: str) -> float:
        n = len(self.docs)
        df = self.doc_freq.get(token, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def _bm25(self, query_tokens: list[str], index: int) -> float:
        tf = self._tf[index]
        dl = len(self.docs[index]["tokens"])
        score = 0.0
        for token in set(query_tokens):
            freq = tf.get(token, 0)
            if not freq:
                continue
            denom = freq + self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1e-9))
            score += self._idf(token) * freq * (self.k1 + 1) / denom
        return score

    def search(self, query: str, top_k: int = 3, recall: int = 8) -> list[dict[str, Any]]:
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        scored = []
        for index, doc in enumerate(self.docs):
            base = self._bm25(query_tokens, index)
            if base <= 0:
                continue
            title_hit = len(set(query_tokens) & set(tokenize(doc["title"]))) / max(len(set(query_tokens)), 1)
            category_hit = 1.0 if any(token in tokenize(doc["category"]) for token in query_tokens) else 0.0
            score = base + 0.25 * title_hit + 0.1 * category_hit
            scored.append((score, index))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        out = []
        for score, index in scored[: max(top_k, recall)]:
            doc = self.docs[index]
            out.append(
                {
                    "id": doc["id"],
                    "title": doc["title"],
                    "content": doc["content"],
                    "category": doc["category"],
                    "source": doc["source"],
                    "score": round(float(score), 4),
                }
            )
        return out[:top_k]

    def rerank(self, query: str, hits: list[dict[str, Any]], top_k: int = 3) -> list[dict[str, Any]]:
        """规则重排：问题里出现分类关键词时，该分类的文档优先（稳定排序，分数为主）。"""
        query_tokens = set(tokenize(query))
        category_terms = {
            "夜": "夜间高速",
            "高速": "夜间高速",
            "咖啡": "咖啡因",
            "提神": "咖啡因",
            "法规": "法规",
            "违法": "法规",
            "处罚": "法规",
            "服务区": "服务区",
            "休息": "休息规范",
            "困": "疲劳成因",
            "哈欠": "疲劳成因",
            "应急": "应急处理",
            "救援": "应急处理",
            "误区": "误区",
        }
        bonus = {}
        for term, category in category_terms.items():
            if term in query:
                bonus[category] = 0.2
        ranked = sorted(
            hits,
            key=lambda hit: (hit["score"] + bonus.get(hit["category"], 0.0)),
            reverse=True,
        )
        return ranked[:top_k]


@lru_cache(maxsize=1)
def get_knowledge_base() -> KnowledgeBase:
    return KnowledgeBase()


def reset_knowledge_base() -> None:
    get_knowledge_base.cache_clear()


def retrieve(query: str, top_k: int = 3) -> list[dict[str, Any]]:
    kb = get_knowledge_base()
    recall = kb.search(query, top_k=max(top_k, 8))
    ranked = kb.rerank(query, recall, top_k=top_k)
    return [
        {
            "id": hit["id"],
            "title": hit["title"],
            "category": hit["category"],
            "source": hit["source"],
            "content": hit["content"],
            "score": hit["score"],
        }
        for hit in ranked
    ]


def answer_question(query: str, top_k: int = 3) -> dict[str, Any]:
    """离线确定性回答：摘取 top 文档要点并标注来源；无命中时明确说不知道。"""
    sources = retrieve(query, top_k=top_k)
    if not sources:
        return {
            "reply": "知识库里没有检索到与这个问题直接相关的内容；为避免编造，我不做推测回答。可以换个问法，或询问疲劳信号、休息规范、服务区、法规、咖啡因、夜间高速、应急处理等主题。",
            "sources": [],
        }
    parts = []
    for index, hit in enumerate(sources, start=1):
        text = hit["content"]
        if len(text) > 150:
            text = text[:150] + "…"
        parts.append(f"{index}. {text}（来源：{hit['title']}）")
    reply = "根据知识库：" + "".join(parts)
    return {"reply": reply, "sources": sources}
