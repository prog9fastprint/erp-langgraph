"""
Dynamic Semantic Tool Registry Service for FastPrint ERP LangGraph Orchestrator (TASK-5.1).
Provides semantic similarity tool retrieval using PostgreSQL with pgvector (HNSW index)
and Google Gemini embeddings, RBAC permission filtering, and resilient in-memory fallback.
"""
import asyncio
import json
import logging
import os
import re
import sys
from threading import Lock
from typing import Callable, Any, Dict, List, Optional, Sequence, Set, Tuple

from app.core.config import settings
from app.services.vector_service import VectorService, vector_service as global_vector_service

logger = logging.getLogger("tool_registry_service")


def build_tool_search_text(tool: Dict[str, Any]) -> str:
    """
    Construct canonical enriched tool card text for PGVector embeddings and FTS indexing.
    Combines tool identity, description, keywords, sample queries, and negative hints.
    """
    tool_name = str(tool.get("tool_name") or "").strip()
    domain = str(tool.get("domain") or "").strip()
    description = str(tool.get("description") or "").strip()
    keywords = [str(k).strip() for k in (tool.get("keywords") or []) if str(k).strip()]
    sample_queries = [str(q).strip() for q in (tool.get("sample_queries") or []) if str(q).strip()]
    negative_hints = str(tool.get("negative_hints") or "").strip()

    lines = [
        f"Tool: {tool_name} ({domain})",
        f"Deskripsi: {description}",
        f"Kata Kunci: {', '.join(keywords)}",
    ]
    if sample_queries:
        lines.append(f"Contoh Pertanyaan: {' | '.join(sample_queries)}")
    if negative_hints:
        lines.append(f"Bukan Untuk: {negative_hints}")
    return "\n".join(lines)


FALLBACK_STOP_WORDS: Set[str] = {
    "dan", "atau", "yang", "ini", "itu", "untuk", "dari", "pada", "ke", "di",
    "ada", "apa", "bagaimana", "cara", "alur", "rencana", "bahan", "barang",
    "informasi", "perusahaan", "kantor", "toko", "bisa", "tolong", "cek", "lihat",
    "saya", "kami", "kita", "kamu", "anda", "dia", "mereka", "dengan", "secara",
    "terkait", "tentang", "mengenai", "atas", "bawah", "dalam", "luar", "semua",
    "tampilkan", "cari", "berapa", "mana", "saja", "dong", "ya", "mohon", "bantu",
}

SHORT_ERP_ACRONYMS: Set[str] = {
    "so", "gl", "ap", "ar", "hp", "wa", "po", "do", "mp", "je", "pc", "pl",
}

RRF_K_CONSTANT: float = 60.0


def _extract_query_tokens(query: str) -> List[str]:
    """Extract normalized search tokens preserving short ERP acronyms (so, gl, ap, ar, etc.)."""
    cleaned = (query or "").lower().strip()
    if not cleaned:
        return []
    raw_tokens = re.findall(r"[a-z0-9]+", cleaned)
    tokens: List[str] = []
    seen: Set[str] = set()
    for tok in raw_tokens:
        if tok in FALLBACK_STOP_WORDS:
            continue
        if len(tok) <= 2 and tok not in SHORT_ERP_ACRONYMS:
            continue
        if tok not in seen:
            seen.add(tok)
            tokens.append(tok)
        # Add light Indonesian affix-stripped root forms (e.g. stocknya -> stock, contactnya -> contact, dimapping -> mapping)
        if tok.endswith("nya") and len(tok) >= 6:
            stem = tok[:-3]
            if stem not in FALLBACK_STOP_WORDS and stem not in seen:
                seen.add(stem)
                tokens.append(stem)
        if tok.startswith("di") and len(tok) >= 7:
            stem = tok[2:]
            if stem not in FALLBACK_STOP_WORDS and stem not in seen:
                seen.add(stem)
                tokens.append(stem)
    return tokens


def _extract_short_acronyms(query: str) -> List[str]:
    """Return distinct short ERP acronyms present in query for bounded FTS/regex matching."""
    cleaned = (query or "").lower().strip()
    if not cleaned:
        return []
    raw_tokens = re.findall(r"[a-z0-9]+", cleaned)
    found: List[str] = []
    for tok in raw_tokens:
        if tok in SHORT_ERP_ACRONYMS and tok not in found:
            found.append(tok)
    if re.search(r"\bp\s*&\s*l\b", cleaned) and "pl" not in found:
        found.append("pl")
    return found


def _resolve_rbac_roles(
    user_roles: Optional[List[str]],
    enforce_rbac: Optional[bool] = None,
) -> Tuple[bool, List[str]]:
    """
    Resolve Conditional RBAC policy:
    - Default (enforce_rbac=None): enforce required_permission only when verified user_roles is non-empty.
      When user_roles is None or empty, return all read-only (is_write=False) tools and defer final
      authorization to Django Core JWT (HTTP 403).
    """
    cleaned_roles = [str(r).strip() for r in (user_roles or []) if str(r).strip()]
    should_enforce = bool(cleaned_roles) if enforce_rbac is None else bool(enforce_rbac)
    return should_enforce, cleaned_roles


def merge_rrf_candidates(
    candidate_lists: List[List[Dict[str, Any]]],
    k: float = RRF_K_CONSTANT,
    max_results: int = 12,
) -> List[Dict[str, Any]]:
    """
    Deduplicate and fuse multiple ranked tool candidate lists (e.g. per-clause retrieval)
    using Reciprocal Rank Fusion (RRF), retaining highest-scoring metadata per tool_name.
    """
    merged: Dict[str, Dict[str, Any]] = {}
    rrf_scores: Dict[str, float] = {}
    best_distance: Dict[str, Optional[float]] = {}

    for cand_list in candidate_lists:
        for rank_idx, cand in enumerate(cand_list or [], start=1):
            t_name = cand.get("tool_name")
            if not t_name:
                continue
            base_rrf = cand.get("rrf_score")
            contrib = float(base_rrf) if isinstance(base_rrf, (int, float)) and base_rrf > 0 else (1.0 / (k + rank_idx))
            rrf_scores[t_name] = rrf_scores.get(t_name, 0.0) + contrib

            dist = cand.get("distance")
            prev_dist = best_distance.get(t_name)
            if isinstance(dist, (int, float)):
                if prev_dist is None or dist < prev_dist:
                    best_distance[t_name] = float(dist)
            elif t_name not in best_distance:
                best_distance[t_name] = None

            if t_name not in merged:
                merged[t_name] = dict(cand)

    ranked_names = sorted(
        merged.keys(),
        key=lambda name: (
            -rrf_scores[name],
            best_distance[name] if best_distance[name] is not None else 1.0,
            name,
        ),
    )

    results: List[Dict[str, Any]] = []
    for name in ranked_names[:max_results]:
        item = dict(merged[name])
        item["rrf_score"] = round(rrf_scores[name], 6)
        item["distance"] = best_distance[name]
        results.append(item)
    return results


class ToolRegistryService:
    """
    Central service for managing and searching ERP tool metadata.
    Supports PGVector cosine similarity search, RBAC filtering, and in-memory fallback.
    """

    def __init__(
        self,
        vector_service: Optional[VectorService] = None,
        table_name: Optional[str] = None,
        default_definitions: Optional[List[Dict[str, Any]]] = None,
        *,
        tool_definitions: Optional[List[Dict[str, Any]]] = None,
    ):
        self.vector_service = vector_service or global_vector_service
        resolved_table = (table_name or settings.TOOL_CATALOG_TABLE_NAME or "").strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", resolved_table):
            raise ValueError(f"Invalid SQL identifier for table_name: {resolved_table!r}")
        self.table_name = resolved_table
        self.definitions = list(
            tool_definitions if tool_definitions is not None else (default_definitions or [])
        )
        self._in_memory_catalog: Dict[str, Dict[str, Any]] = {}
        self._build_in_memory_catalog()

    def _build_in_memory_catalog(self) -> None:
        """Construct local in-memory catalog atomically from tool definitions."""
        new_catalog: Dict[str, Dict[str, Any]] = {}
        for tool in self.definitions:
            schema_cls = tool.get("schema_cls")
            params_schema = (
                schema_cls.model_json_schema()
                if schema_cls and hasattr(schema_cls, "model_json_schema")
                else tool.get("params_schema", {})
            )
            new_catalog[tool["tool_name"]] = {
                "tool_name": tool["tool_name"],
                "domain": tool["domain"],
                "description": tool["description"],
                "params_schema": params_schema,
                "required_permission": tool.get("required_permission"),
                "is_write": bool(tool.get("is_write", False)),
                "keywords": [k.lower() for k in tool.get("keywords", [])],
                "sample_queries": [str(q).strip() for q in tool.get("sample_queries", []) if str(q).strip()],
                "negative_hints": str(tool.get("negative_hints") or "").strip(),
                "search_text": build_tool_search_text(tool),
            }
        self._in_memory_catalog = new_catalog

    async def initialize_catalog(
        self,
        force_update: bool = False,
        domain_filter: Optional[str] = None,
    ) -> Dict[str, int]:
        """
        Create table & HNSW index if needed, and incrementally seed tools.

        Args:
            force_update: If True, updates existing tools and recalculates embeddings.
            domain_filter: Optional domain filter to only seed specific domain tools.

        Returns:
            Dict containing counts of 'created', 'updated', 'skipped'.
        """
        result = await self._sync_pgvector(
            force_update=force_update,
            domain_filter=domain_filter,
            prune_removed=False,
        )
        result.pop("deleted", None)
        return result

    async def sync_definitions(
        self,
        new_defs: Sequence[Dict[str, Any]],
        *,
        prune_removed: bool = True,
        force_update: bool = False,
    ) -> Dict[str, int]:
        """Atomically replace active definitions and sync PGVector+FTS with optional pruning."""
        self.definitions = list(new_defs)
        self._build_in_memory_catalog()
        return await self._sync_pgvector(
            force_update=force_update,
            domain_filter=None,
            prune_removed=prune_removed,
        )

    async def load_persisted_catalog(self) -> List[Dict[str, Any]]:
        """Load last-known-good tool definitions persisted in PostgreSQL ai_tool_catalog."""
        pool = await self.vector_service.get_pool()
        if pool is None:
            return []
        try:
            async with pool.acquire() as conn:
                rows = await conn.fetch(
                    f"SELECT tool_name, domain, description, params_schema, required_permission, is_write "
                    f"FROM {self.table_name} ORDER BY domain ASC, tool_name ASC;"
                )
        except Exception as exc:
            logger.warning("Unable to load LKG catalog from PostgreSQL: %s", exc)
            return []
        loaded: List[Dict[str, Any]] = []
        for row in rows:
            ps = row["params_schema"]
            if isinstance(ps, str):
                try:
                    ps = json.loads(ps)
                except ValueError:
                    ps = {}
            loaded.append({
                "tool_name": row["tool_name"],
                "domain": row["domain"],
                "description": row["description"],
                "params_schema": ps if isinstance(ps, dict) else {},
                "required_permission": row["required_permission"],
                "is_write": bool(row["is_write"]),
            })
        return loaded

    async def _sync_pgvector(
        self,
        *,
        force_update: bool = False,
        domain_filter: Optional[str] = None,
        prune_removed: bool = False,
    ) -> Dict[str, int]:
        pool = await self.vector_service.get_pool()
        if pool is None:
            logger.warning("PGVector connection pool unavailable. Tool catalog table cannot be initialized.")
            return {"created": 0, "updated": 0, "skipped": 0, "deleted": 0, "error": 1}

        # 1. Create table, idempotent search_text/search_tsv columns, HNSW & GIN indexes
        ddl_sql = f"""
            CREATE EXTENSION IF NOT EXISTS vector;

            CREATE TABLE IF NOT EXISTS {self.table_name} (
                id SERIAL PRIMARY KEY,
                tool_name VARCHAR(64) UNIQUE NOT NULL,
                domain VARCHAR(32) NOT NULL,
                description TEXT NOT NULL,
                params_schema JSONB NOT NULL,
                required_permission VARCHAR(64),
                is_write BOOLEAN DEFAULT FALSE,
                search_text TEXT,
                search_tsv tsvector GENERATED ALWAYS AS (
                    to_tsvector('simple', coalesce(search_text, ''))
                ) STORED,
                embedding vector(768),
                created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
                updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
            );

            ALTER TABLE {self.table_name}
                ADD COLUMN IF NOT EXISTS search_text TEXT;

            ALTER TABLE {self.table_name}
                ADD COLUMN IF NOT EXISTS search_tsv tsvector GENERATED ALWAYS AS (
                    to_tsvector('simple', coalesce(search_text, ''))
                ) STORED;

            CREATE INDEX IF NOT EXISTS idx_{self.table_name}_embedding
            ON {self.table_name} USING hnsw (embedding vector_cosine_ops);

            CREATE INDEX IF NOT EXISTS idx_{self.table_name}_search_tsv
            ON {self.table_name} USING gin (search_tsv);
        """
        async with pool.acquire() as conn:
            await conn.execute(ddl_sql)

        # 2. Check existing tools in DB (track description & search_text for incremental sync)
        async with pool.acquire() as conn:
            rows = await conn.fetch(f"SELECT tool_name, description, search_text FROM {self.table_name};")
            existing_tools = {
                r["tool_name"]: {
                    "description": r.get("description") if hasattr(r, "get") else r["description"],
                    "search_text": r.get("search_text") if hasattr(r, "get") else None,
                }
                for r in rows
            }

        created = 0
        updated = 0
        skipped = 0
        deleted = 0

        for tool in self.definitions:
            t_name = tool["tool_name"]
            t_domain = tool["domain"]
            if domain_filter and t_domain != domain_filter:
                continue

            t_desc = tool["description"]
            t_search_text = build_tool_search_text(tool)
            schema_cls = tool.get("schema_cls")
            params_schema = (
                schema_cls.model_json_schema()
                if schema_cls and hasattr(schema_cls, "model_json_schema")
                else tool.get("params_schema", {})
            )
            req_perm = tool.get("required_permission")
            is_write = bool(tool.get("is_write", False))

            if t_name in existing_tools:
                existing = existing_tools[t_name]
                if (
                    not force_update
                    and existing["description"] == t_desc
                    and existing["search_text"] == t_search_text
                ):
                    skipped += 1
                    continue

                # Update existing tool (forced, legacy NULL search_text, or enriched card changed)
                embedding = await self.vector_service.get_embedding(t_search_text)
                emb_vec = [float(v) for v in embedding] if embedding else None
                update_sql = f"""
                    UPDATE {self.table_name}
                    SET domain = $2,
                        description = $3,
                        params_schema = $4::jsonb,
                        required_permission = $5,
                        is_write = $6,
                        search_text = $7,
                        embedding = $8,
                        updated_at = NOW()
                    WHERE tool_name = $1;
                """
                async with pool.acquire() as conn:
                    await conn.execute(
                        update_sql,
                        t_name,
                        t_domain,
                        t_desc,
                        json.dumps(params_schema),
                        req_perm,
                        is_write,
                        t_search_text,
                        emb_vec,
                    )
                updated += 1
            else:
                # Incremental Insert (New tool)
                embedding = await self.vector_service.get_embedding(t_search_text)
                emb_vec = [float(v) for v in embedding] if embedding else None
                insert_sql = f"""
                    INSERT INTO {self.table_name}
                    (tool_name, domain, description, params_schema, required_permission, is_write, search_text, embedding)
                    VALUES ($1, $2, $3, $4::jsonb, $5, $6, $7, $8)
                    ON CONFLICT (tool_name) DO NOTHING;
                """
                async with pool.acquire() as conn:
                    await conn.execute(
                        insert_sql,
                        t_name,
                        t_domain,
                        t_desc,
                        json.dumps(params_schema),
                        req_perm,
                        is_write,
                        t_search_text,
                        emb_vec,
                    )
                created += 1

        if prune_removed and not domain_filter:
            active_names = {tool["tool_name"] for tool in self.definitions}
            removed_names = sorted(name for name in existing_tools if name not in active_names)
            if removed_names:
                async with pool.acquire() as conn:
                    await conn.execute(
                        f"DELETE FROM {self.table_name} WHERE tool_name = ANY($1::text[]);",
                        removed_names,
                    )
                deleted = len(removed_names)

        logger.info(
            "Tool catalog sync completed: %d created, %d updated, %d skipped, %d deleted.",
            created, updated, skipped, deleted,
        )
        return {"created": created, "updated": updated, "skipped": skipped, "deleted": deleted}

    def _hydrate_db_record(self, r: Any) -> Dict[str, Any]:
        """Convert a PGVector record into a normalized candidate tool dictionary enriched with local metadata."""
        ps = r["params_schema"]
        if isinstance(ps, str):
            try:
                ps = json.loads(ps)
            except Exception:
                pass
        t_name = r["tool_name"]
        cached = self._in_memory_catalog.get(t_name) or {}
        raw_dist = r.get("distance") if hasattr(r, "get") else r["distance"]
        raw_rrf = r.get("rrf_score") if hasattr(r, "get") else None
        item: Dict[str, Any] = {
            "tool_name": t_name,
            "domain": r["domain"],
            "description": r["description"],
            "params_schema": ps,
            "required_permission": r["required_permission"],
            "is_write": bool(r["is_write"]),
            "negative_hints": cached.get("negative_hints", ""),
            "sample_queries": list(cached.get("sample_queries", [])),
            "distance": float(raw_dist) if raw_dist is not None else None,
        }
        if raw_rrf is not None:
            item["rrf_score"] = round(float(raw_rrf), 6)
        return item

    async def search_tools(
        self,
        query: str,
        domain: Optional[str] = None,
        user_roles: Optional[List[str]] = None,
        top_k: Optional[int] = None,
        distance_threshold: Optional[float] = None,
        enforce_rbac: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """
        Dynamically retrieve top relevant tools using PGVector cosine similarity and Conditional RBAC.

        Args:
            query: User input query text.
            domain: Optional ERP domain filter ('accounting', 'inventory', 'sales', 'marketplace').
            user_roles: Optional list of verified user roles/permissions.
            top_k: Maximum candidate tools to return (defaults to settings.TOOL_RETRIEVAL_TOP_K).
            distance_threshold: Maximum cosine distance cutoff (defaults to settings.TOOL_RETRIEVAL_DISTANCE_THRESHOLD).
            enforce_rbac: Optional override for Conditional RBAC (default: True iff user_roles is non-empty).

        Returns:
            List of candidate tool dicts sorted by cosine distance ascending.
        """
        limit = top_k if top_k is not None else settings.TOOL_RETRIEVAL_TOP_K
        max_dist = (
            distance_threshold
            if distance_threshold is not None
            else settings.TOOL_RETRIEVAL_DISTANCE_THRESHOLD
        )

        # Check feature flag or fallback condition
        if not settings.DYNAMIC_TOOL_RETRIEVAL_ENABLED:
            return self.search_tools_fallback(
                query=query,
                domain=domain,
                user_roles=user_roles,
                top_k=limit,
                enforce_rbac=enforce_rbac,
            )

        pool = await self.vector_service.get_pool()
        if pool is None:
            logger.info("Vector DB pool unavailable. Using in-memory tool retrieval fallback.")
            return self.search_tools_fallback(
                query=query,
                domain=domain,
                user_roles=user_roles,
                top_k=limit,
                enforce_rbac=enforce_rbac,
            )

        # 1. Embed user query via Gemini
        query_vector = await self.vector_service.get_embedding(query)
        if query_vector is None:
            logger.info("Query embedding failed or unavailable. Using in-memory tool retrieval fallback.")
            return self.search_tools_fallback(
                query=query,
                domain=domain,
                user_roles=user_roles,
                top_k=limit,
                enforce_rbac=enforce_rbac,
            )

        try:
            vector_arr = [float(v) for v in query_vector]
            should_enforce, roles_param = _resolve_rbac_roles(user_roles, enforce_rbac=enforce_rbac)

            sql = f"""
                SELECT
                    tool_name,
                    domain,
                    description,
                    params_schema,
                    required_permission,
                    is_write,
                    (embedding <=> $1) AS distance
                FROM {self.table_name}
                WHERE ($2::text IS NULL OR domain = $2)
                  AND (
                      (NOT $3::boolean AND is_write = FALSE)
                      OR (
                          $3::boolean
                          AND (
                              required_permission IS NULL
                              OR required_permission = ANY($4::text[])
                              OR 'admin' = ANY($4::text[])
                          )
                      )
                  )
                  AND (embedding <=> $1) <= $5
                ORDER BY distance ASC
                LIMIT $6;
            """
            async with pool.acquire() as conn:
                records = await conn.fetch(sql, vector_arr, domain, should_enforce, roles_param, max_dist, limit)

            return [self._hydrate_db_record(r) for r in records]

        except Exception as exc:
            logger.warning(f"Error querying PGVector for tool catalog: {exc}. Falling back to in-memory catalog.")
            return self.search_tools_fallback(
                query=query,
                domain=domain,
                user_roles=user_roles,
                top_k=limit,
                enforce_rbac=enforce_rbac,
            )

    async def search_tools_hybrid(
        self,
        query: str,
        domain: Optional[str] = None,
        user_roles: Optional[List[str]] = None,
        top_k: Optional[int] = None,
        distance_threshold: Optional[float] = None,
        enforce_rbac: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """
        Hybrid semantic + lexical tool retrieval combining PGVector cosine distance and
        PostgreSQL FTS ('simple') + ERP acronym matching via Reciprocal Rank Fusion (k=60),
        scoped by Conditional RBAC with automatic in-memory fallback when offline.
        """
        limit = top_k if top_k is not None else settings.TOOL_RETRIEVAL_TOP_K
        max_dist = (
            distance_threshold
            if distance_threshold is not None
            else settings.TOOL_RETRIEVAL_DISTANCE_THRESHOLD
        )

        if not settings.DYNAMIC_TOOL_RETRIEVAL_ENABLED:
            return self.search_tools_fallback(
                query=query,
                domain=domain,
                user_roles=user_roles,
                top_k=limit,
                enforce_rbac=enforce_rbac,
            )

        pool = await self.vector_service.get_pool()
        if pool is None:
            logger.info("Vector DB pool unavailable for hybrid search. Using in-memory fallback.")
            return self.search_tools_fallback(
                query=query,
                domain=domain,
                user_roles=user_roles,
                top_k=limit,
                enforce_rbac=enforce_rbac,
            )

        query_vector = await self.vector_service.get_embedding(query)
        if query_vector is None:
            logger.info("Query embedding unavailable for hybrid search. Using in-memory fallback.")
            return self.search_tools_fallback(
                query=query,
                domain=domain,
                user_roles=user_roles,
                top_k=limit,
                enforce_rbac=enforce_rbac,
            )

        try:
            vector_arr = [float(v) for v in query_vector]
            should_enforce, roles_param = _resolve_rbac_roles(user_roles, enforce_rbac=enforce_rbac)
            cleaned_query = (query or "").strip()
            tokens = _extract_query_tokens(cleaned_query)
            or_tsquery = " | ".join(tokens[:16]) if tokens else ""
            acronyms = _extract_short_acronyms(cleaned_query)
            acronym_regex = rf"\m({'|'.join(re.escape(a) for a in acronyms)})\M" if acronyms else ""

            sql = f"""
                WITH base AS (
                    SELECT
                        tool_name,
                        domain,
                        description,
                        params_schema,
                        required_permission,
                        is_write,
                        search_text,
                        search_tsv,
                        embedding
                    FROM {self.table_name}
                    WHERE ($2::text IS NULL OR domain = $2)
                      AND (
                          (NOT $3::boolean AND is_write = FALSE)
                          OR (
                              $3::boolean
                              AND (
                                  required_permission IS NULL
                                  OR required_permission = ANY($4::text[])
                                  OR 'admin' = ANY($4::text[])
                              )
                          )
                      )
                ),
                vec_ranked AS (
                    SELECT
                        tool_name,
                        (embedding <=> $1) AS distance,
                        ROW_NUMBER() OVER (ORDER BY (embedding <=> $1) ASC, tool_name ASC) AS vec_rank
                    FROM base
                    WHERE embedding IS NOT NULL
                      AND (embedding <=> $1) <= $5
                    ORDER BY distance ASC, tool_name ASC
                    LIMIT 15
                ),
                fts_scored AS (
                    SELECT
                        tool_name,
                        (
                            CASE
                                WHEN $6::text <> '' AND search_tsv IS NOT NULL
                                     AND search_tsv @@ websearch_to_tsquery('simple', $6)
                                THEN ts_rank_cd(search_tsv, websearch_to_tsquery('simple', $6)) * 2.0
                                ELSE 0.0
                            END
                            + CASE
                                WHEN $7::text <> '' AND search_tsv IS NOT NULL
                                     AND search_tsv @@ to_tsquery('simple', $7)
                                THEN ts_rank_cd(search_tsv, to_tsquery('simple', $7))
                                ELSE 0.0
                            END
                            + CASE
                                WHEN $8::text <> '' AND coalesce(search_text, description) ~* $8
                                THEN 0.25
                                ELSE 0.0
                            END
                        ) AS fts_score
                    FROM base
                    WHERE (
                        ($6::text <> '' AND search_tsv IS NOT NULL AND search_tsv @@ websearch_to_tsquery('simple', $6))
                        OR ($7::text <> '' AND search_tsv IS NOT NULL AND search_tsv @@ to_tsquery('simple', $7))
                        OR ($8::text <> '' AND coalesce(search_text, description) ~* $8)
                    )
                ),
                fts_ranked AS (
                    SELECT
                        tool_name,
                        fts_score,
                        ROW_NUMBER() OVER (ORDER BY fts_score DESC, tool_name ASC) AS fts_rank
                    FROM fts_scored
                    ORDER BY fts_score DESC, tool_name ASC
                    LIMIT 15
                ),
                combined AS (
                    SELECT
                        COALESCE(v.tool_name, f.tool_name) AS tool_name,
                        v.distance,
                        (
                            COALESCE(1.0 / (60.0 + v.vec_rank), 0.0)
                            + COALESCE(1.0 / (60.0 + f.fts_rank), 0.0)
                        ) AS rrf_score
                    FROM vec_ranked v
                    FULL OUTER JOIN fts_ranked f ON v.tool_name = f.tool_name
                )
                SELECT
                    b.tool_name,
                    b.domain,
                    b.description,
                    b.params_schema,
                    b.required_permission,
                    b.is_write,
                    c.distance,
                    c.rrf_score
                FROM combined c
                JOIN base b ON b.tool_name = c.tool_name
                ORDER BY c.rrf_score DESC, COALESCE(c.distance, 1.0) ASC, b.tool_name ASC
                LIMIT $9;
            """
            async with pool.acquire() as conn:
                records = await conn.fetch(
                    sql,
                    vector_arr,
                    domain,
                    should_enforce,
                    roles_param,
                    max_dist,
                    cleaned_query,
                    or_tsquery,
                    acronym_regex,
                    limit,
                )

            return [self._hydrate_db_record(r) for r in records]

        except Exception as exc:
            logger.warning(f"Error executing hybrid PGVector/FTS tool search: {exc}. Falling back to in-memory catalog.")
            return self.search_tools_fallback(
                query=query,
                domain=domain,
                user_roles=user_roles,
                top_k=limit,
                enforce_rbac=enforce_rbac,
            )

    def _run_async_search_sync(
        self,
        coro_fn,
        query: str,
        domain: Optional[str],
        user_roles: Optional[List[str]],
        top_k: Optional[int],
        distance_threshold: Optional[float],
        enforce_rbac: Optional[bool],
        label: str,
    ) -> List[Dict[str, Any]]:
        """Shared safe sync wrapper around async retrieval coroutines with offline fallback."""
        limit = top_k if top_k is not None else settings.TOOL_RETRIEVAL_TOP_K
        is_test = "unittest" in sys.modules or os.environ.get("FASTPRINT_TEST_ENV") == "true" or settings.APP_ENV == "test"
        if is_test or not settings.DYNAMIC_TOOL_RETRIEVAL_ENABLED or not settings.VECTOR_DB_URL:
            return self.search_tools_fallback(
                query=query,
                domain=domain,
                user_roles=user_roles,
                top_k=limit,
                enforce_rbac=enforce_rbac,
            )

        try:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None

            kwargs = {
                "query": query,
                "domain": domain,
                "user_roles": user_roles,
                "top_k": limit,
                "distance_threshold": distance_threshold,
                "enforce_rbac": enforce_rbac,
            }
            if loop is not None and loop.is_running():
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                    return executor.submit(asyncio.run, coro_fn(**kwargs)).result(
                        timeout=settings.REQUEST_TIMEOUT_SEC
                    )
            return asyncio.run(coro_fn(**kwargs))
        except Exception as exc:
            logger.warning(f"{label} execution failed: {exc}. Using in-memory fallback.")
            return self.search_tools_fallback(
                query=query,
                domain=domain,
                user_roles=user_roles,
                top_k=limit,
                enforce_rbac=enforce_rbac,
            )

    def search_tools_sync(
        self,
        query: str,
        domain: Optional[str] = None,
        user_roles: Optional[List[str]] = None,
        top_k: Optional[int] = None,
        distance_threshold: Optional[float] = None,
        enforce_rbac: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """
        Synchronous wrapper around search_tools with automatic fallback to in-memory matching.
        Safe for use inside synchronous nodes or test suites.
        """
        return self._run_async_search_sync(
            coro_fn=self.search_tools,
            query=query,
            domain=domain,
            user_roles=user_roles,
            top_k=top_k,
            distance_threshold=distance_threshold,
            enforce_rbac=enforce_rbac,
            label="search_tools_sync",
        )

    def search_tools_hybrid_sync(
        self,
        query: str,
        domain: Optional[str] = None,
        user_roles: Optional[List[str]] = None,
        top_k: Optional[int] = None,
        distance_threshold: Optional[float] = None,
        enforce_rbac: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """
        Synchronous wrapper around search_tools_hybrid with automatic fallback to in-memory matching.
        """
        return self._run_async_search_sync(
            coro_fn=self.search_tools_hybrid,
            query=query,
            domain=domain,
            user_roles=user_roles,
            top_k=top_k,
            distance_threshold=distance_threshold,
            enforce_rbac=enforce_rbac,
            label="search_tools_hybrid_sync",
        )

    def search_tools_fallback(
        self,
        query: str,
        domain: Optional[str] = None,
        user_roles: Optional[List[str]] = None,
        top_k: int = 8,
        enforce_rbac: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """
        In-memory hybrid keyword, sample-query, description, and Conditional RBAC fallback scorer
        used when PostgreSQL/PGVector or embeddings are offline or inside unit tests.
        """
        cleaned_query = (query or "").lower().strip()
        if not cleaned_query:
            return []

        tokens = _extract_query_tokens(cleaned_query)
        token_set = set(tokens)
        should_enforce, cleaned_roles = _resolve_rbac_roles(user_roles, enforce_rbac=enforce_rbac)
        is_admin = "admin" in cleaned_roles
        roles_set = set(cleaned_roles)

        candidates: List[Tuple[float, Dict[str, Any]]] = []

        for tool in self._in_memory_catalog.values():
            # Domain check
            if domain and tool["domain"] != domain:
                continue

            # Conditional RBAC check
            if should_enforce:
                req_perm = tool.get("required_permission")
                if req_perm is not None and not is_admin and req_perm not in roles_set:
                    continue
            elif tool.get("is_write", False):
                continue

            score = 0.0
            desc_lower = tool["description"].lower()
            desc_tokens = set(re.findall(r"[a-z0-9]+", desc_lower))
            name_lower = tool["tool_name"].lower()
            name_parts = set(name_lower.split("_"))
            keywords = tool.get("keywords", [])
            sample_queries = tool.get("sample_queries", [])

            # 1. Exact keyword phrase matches
            for kw in keywords:
                if kw and re.search(rf"(?<!\w){re.escape(kw)}(?!\w)", cleaned_query):
                    score += 3.5

            # 2. Sample query overlap scoring (captures natural phrasing & slang)
            best_sample_overlap = 0.0
            all_sample_tokens: Set[str] = set()
            for sq in sample_queries:
                sq_low = sq.lower()
                sq_tokens = set(_extract_query_tokens(sq_low))
                all_sample_tokens.update(sq_tokens)
                if not token_set or not sq_tokens:
                    continue
                overlap = len(token_set & sq_tokens)
                if overlap >= 2:
                    sample_score = min(4.5, overlap * 1.5)
                    if sample_score > best_sample_overlap:
                        best_sample_overlap = sample_score
                elif overlap == 1 and len(token_set) == 1:
                    best_sample_overlap = max(best_sample_overlap, 1.5)
            score += best_sample_overlap

            # 3. Individual token scoring against tool_name, description, and sample vocabulary
            for token in tokens:
                if token in name_parts or (len(token) >= 4 and token in name_lower):
                    score += 3.0
                elif token in desc_tokens or (len(token) >= 4 and token in desc_lower):
                    score += 1.0
                elif token in all_sample_tokens:
                    score += 0.75

            if score >= 3.0:
                candidates.append((score, tool))

        candidates.sort(key=lambda x: (-x[0], x[1]["tool_name"]))

        selected: List[Dict[str, Any]] = []
        for rank_idx, (score, tool) in enumerate(candidates[:top_k], start=1):
            item = dict(tool)
            item["fallback_score"] = round(score, 4)
            item["rrf_score"] = round(1.0 / (RRF_K_CONSTANT + rank_idx), 6)
            item["distance"] = None
            selected.append(item)
        return selected

    def get_tool_by_name(self, tool_name: str) -> Optional[Dict[str, Any]]:
        """Retrieve tool metadata by tool_name from in-memory catalog."""
        return self._in_memory_catalog.get(tool_name)

    def register_dynamic_tool(
        self, tool_def: Dict[str, Any], *,
        on_register: Callable[[str, str], None] | None = None,
    ) -> None:
        """
        Register a tool card locally and notify the caller's catalog if requested.
        """
        tool_name = tool_def.get("tool_name")
        if not tool_name:
            return
        schema_cls = tool_def.get("schema_cls")
        params_schema = (
            schema_cls.model_json_schema()
            if schema_cls and hasattr(schema_cls, "model_json_schema")
            else tool_def.get("params_schema", {})
        )
        self._in_memory_catalog[tool_name] = {
            "tool_name": tool_name,
            "domain": tool_def.get("domain", "general"),
            "description": tool_def.get("description", ""),
            "params_schema": params_schema,
            "required_permission": tool_def.get("required_permission"),
            "is_write": bool(tool_def.get("is_write", False)),
            "keywords": [k.lower() for k in tool_def.get("keywords", [])],
            "sample_queries": [str(q).strip() for q in tool_def.get("sample_queries", []) if str(q).strip()],
            "negative_hints": str(tool_def.get("negative_hints") or "").strip(),
            "search_text": build_tool_search_text(tool_def),
        }
        if on_register is not None:
            on_register(tool_name, self._in_memory_catalog[tool_name]["domain"])


# Global singleton instance
_tool_registry_service: Optional[ToolRegistryService] = None


_registry_lock = Lock()


def get_tool_registry_service(
    tool_definitions: Optional[List[Dict[str, Any]]] = None,
) -> ToolRegistryService:
    """Access the singleton and install injected defaults on first use."""
    global _tool_registry_service
    with _registry_lock:
        if _tool_registry_service is None:
            _tool_registry_service = ToolRegistryService(tool_definitions=tool_definitions)
        elif tool_definitions and not _tool_registry_service.definitions:
            configured = ToolRegistryService(tool_definitions=tool_definitions)
            # Keep any extension cards registered before the defaults arrived.
            _tool_registry_service._in_memory_catalog = {
                **configured._in_memory_catalog, **_tool_registry_service._in_memory_catalog,
            }
            _tool_registry_service.definitions = configured.definitions
        return _tool_registry_service
