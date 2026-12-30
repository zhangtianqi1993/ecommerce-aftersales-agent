"""Redis 与 PostgreSQL+pgvector 可选后端。

默认不启用（内存模式）；在 app/server.py 中设置 USE_EXTERNAL_BACKEND=1
并启动 docker-compose.yml 后可切换为真实 Redis + pgvector。
注意：text_to_vector 为字符 n-gram 哈希投影向量（非语义 embedding），
可通过替换该函数接入真实 embedding 服务。

环境变量：
  REDIS_URL     默认 redis://127.0.0.1:6379/0
  DATABASE_URL  默认 postgresql://agent:agent@127.0.0.1:5432/aftersales
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from copy import deepcopy
from typing import Any

import psycopg
import redis
from pgvector.psycopg import register_vector

from .policies import POLICIES, PolicyClause
from .rag import tokenize


DEFAULT_REDIS_URL = "redis://127.0.0.1:6379/0"
DEFAULT_DATABASE_URL = "postgresql://agent:agent@127.0.0.1:5432/aftersales"
VECTOR_DIM = 384
IDEM_TTL_SECONDS = 86400


def text_to_vector(text: str, dim: int = VECTOR_DIM) -> list[float]:
    """确定性 384 维字符 n-gram 哈希投影向量（无需外部 embedding 服务）。"""
    vec = [0.0] * dim
    for tok in tokenize(text):
        h = int(hashlib.sha256(tok.encode("utf-8")).hexdigest()[:8], 16)
        idx = h % dim
        sign = 1.0 if (h >> 8) % 2 == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [round(v / norm, 6) for v in vec]


class RedisSessionStore:
    """会话状态与幂等键持久化（Redis 服务端真实读写）。"""

    def __init__(self, url: str | None = None, namespace: str = "aftersales"):
        self.client = redis.Redis.from_url(
            url or os.getenv("REDIS_URL", DEFAULT_REDIS_URL), decode_responses=True, protocol=2
        )
        self.ns = namespace
        self.client.ping()

    def _idem_key(self, tool: str, key: str) -> str:
        return f"{self.ns}:idem:{tool}:{key}"

    def _session_key(self, session_id: str) -> str:
        return f"{self.ns}:session:{session_id}"

    def get_idempotent_result(self, tool: str, key: str) -> dict | None:
        raw = self.client.get(self._idem_key(tool, key))
        return json.loads(raw) if raw else None

    def set_if_absent(self, tool: str, key: str, result: dict) -> bool:
        """SET NX：返回 True 表示首次写入，False 表示已有结果（幂等命中）。"""
        return bool(self.client.set(
            self._idem_key(tool, key), json.dumps(result, ensure_ascii=False),
            nx=True, ex=IDEM_TTL_SECONDS,
        ))

    def get_session(self, session_id: str) -> dict:
        raw = self.client.get(self._session_key(session_id))
        return json.loads(raw) if raw else {"gap_count": 0, "turns": 0}

    def update_session(self, session_id: str, patch: dict, ttl: int = 86400) -> dict:
        data = {**self.get_session(session_id), **patch}
        self.client.set(self._session_key(session_id), json.dumps(data, ensure_ascii=False), ex=ttl)
        return data


class RedisStateStore:
    """工单与退款业务状态持久化（跨实例共享）；订单/物流/库存基线仍来自合成数据。"""

    def __init__(self, url: str | None = None, namespace: str = "aftersales"):
        self.client = redis.Redis.from_url(
            url or os.getenv("REDIS_URL", DEFAULT_REDIS_URL), decode_responses=True, protocol=2
        )
        self.ns = namespace
        self.client.ping()

    def _key(self, kind: str, ident: str) -> str:
        return f"{self.ns}:state:{kind}:{ident}"

    def load_state(self, base: dict) -> dict:
        state = deepcopy(base)
        for kind in ("tickets", "refunds"):
            for key in self.client.scan_iter(match=f"{self.ns}:state:{kind}:*"):
                raw = self.client.get(key)
                if raw:
                    state[kind][key.rsplit(":", 1)[-1]] = json.loads(raw)
        return state

    def save(self, kind: str, ident: str, record: dict, ttl: int = 86400) -> None:
        self.client.set(self._key(kind, ident), json.dumps(record, ensure_ascii=False), ex=ttl)

    def clear_namespace(self) -> None:
        """仅用于评测隔离：清除本命名空间下的业务状态与幂等键。"""
        keys = list(self.client.scan_iter(match=f"{self.ns}:*"))
        if keys:
            self.client.delete(*keys)


class PgVectorPolicyStore:
    """PostgreSQL + pgvector 政策向量存储与混合检索。"""

    def __init__(self, dsn: str | None = None, clauses: list[PolicyClause] | None = None):
        if dsn is not None and not isinstance(dsn, str):
            raise TypeError("dsn 必须是 PostgreSQL 连接字符串；政策条款请使用 clauses 参数")
        self.dsn = dsn or os.getenv("DATABASE_URL", DEFAULT_DATABASE_URL)
        self.clauses = clauses or POLICIES
        self._init_schema()
        self._upsert_clauses()

    def _connect(self, register: bool = True):
        conn = psycopg.connect(self.dsn)
        # 首次部署时 vector 扩展尚未创建，register_vector 会查询 pg_type 并报错；
        # _init_schema 先以 register=False 建扩展，之后的数据读写连接再注册适配器。
        if register:
            register_vector(conn)
        return conn

    def _init_schema(self) -> None:
        with self._connect(register=False) as conn, conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute(f"""
                CREATE TABLE IF NOT EXISTS policy_clauses (
                    clause_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    text TEXT NOT NULL,
                    tags TEXT[] NOT NULL DEFAULT '{{}}',
                    embedding vector({VECTOR_DIM}) NOT NULL
                );
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_policy_embedding
                ON policy_clauses USING hnsw (embedding vector_cosine_ops);
            """)

    def _upsert_clauses(self) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            for c in self.clauses:
                vec = text_to_vector(f"{c.title} {c.text} {' '.join(c.tags)}")
                cur.execute("""
                    INSERT INTO policy_clauses (clause_id, title, text, tags, embedding)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (clause_id) DO UPDATE SET
                        title = EXCLUDED.title, text = EXCLUDED.text,
                        tags = EXCLUDED.tags, embedding = EXCLUDED.embedding;
                """, (c.clause_id, c.title, c.text, list(c.tags), vec))

    def search(self, query: str, top_k: int = 3, min_score: float = 0.30) -> list[dict]:
        """pgvector 余弦距离 + 关键词/标签命中混合召回与重排。"""
        q_vec = text_to_vector(query)
        q_terms = tokenize(query)
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("""
                SELECT clause_id, title, text, tags,
                       1 - (embedding <=> %s::vector) AS cosine_sim
                FROM policy_clauses
                ORDER BY embedding <=> %s::vector
                LIMIT 8;
            """, (q_vec, q_vec))
            rows = cur.fetchall()

        scored = []
        for clause_id, title, text, tags, sim in rows:
            tag_bonus = 0.15 * sum(1 for t in tags if t in query)
            term_hits = sum(1 for t in set(q_terms) if t in tokenize(title + text))
            lexical = term_hits / max(len(set(q_terms)), 1)
            score = round(0.6 * float(sim) + 0.25 * lexical + tag_bonus, 4)
            scored.append({
                "clause_id": clause_id, "title": title, "text": text,
                "score": score, "pgvector_cosine": round(float(sim), 4),
            })
        scored.sort(key=lambda x: x["score"], reverse=True)
        return [x for x in scored if x["score"] >= min_score][:top_k]


def backend_status() -> dict:
    """只读探测服务端是否真实可用（不静默降级，不写入数据）。"""
    status = {"redis": False, "pgvector": False, "error": {}}
    try:
        RedisSessionStore().client.ping()
        status["redis"] = True
    except Exception as exc:  # noqa: BLE001
        status["error"]["redis"] = f"{type(exc).__name__}: {exc}"
    try:
        with psycopg.connect(os.getenv("DATABASE_URL", DEFAULT_DATABASE_URL)) as conn, conn.cursor() as cur:
            # 只探测 PostgreSQL 连通性，不依赖业务表（首次部署时表由 PgVectorPolicyStore 建）；
            # pgvector 扩展与表结构在 PgVectorPolicyStore 初始化时强制创建，否则评测报错退出。
            cur.execute("SELECT 1;")
            cur.fetchone()
        status["pgvector"] = True
    except Exception as exc:  # noqa: BLE001
        status["error"]["pgvector"] = f"{type(exc).__name__}: {exc}"
    return status
