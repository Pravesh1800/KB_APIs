from __future__ import annotations

import json
import os
import re
import time
import types
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from django.conf import settings

from files_app.services_scoped_rag_indexing import project_index_root, read_json, tenant_index_root


DEFAULT_MODEL = "google/gemini-3.1-flash-lite"
DEFAULT_USE_CASE = "summarisation"
DEFAULT_MAX_TOPICS = 80
DEFAULT_MAX_EVIDENCE_ITEMS = 12
DEFAULT_MAX_SEARCH_ROUNDS = 2
DEFAULT_TOPIC_CONTENT_CHARS = 1200
DEFAULT_SKILL_TEXT = """# Summarisation Agent Skill

Create a concise, tender-specific executive summary from the provided indexed evidence.

Return plain text with:
- One opening positioning paragraph.
- Numbered sections for Executive Summary, Bid Positioning, Expected Outcomes, Why This Bid Is Competitive, and Immediate Response Actions.
- A compact Expected Outcomes table when useful.

Rules:
- Use only provided evidence and supplied internet-search context.
- Do not invent web facts if internet search is skipped, empty, or failed.
- Avoid generic capability boilerplate.
- Tie every material claim to the available evidence.
"""


@dataclass(frozen=True)
class AgentRequest:
    tenant_slug: str
    tenant_id: str
    project_id: str
    use_case: str
    skill_key: str
    query: str
    excluded_tags: set[str]
    excluded_kb_folders: set[str]
    excluded_project_doc_types: set[str]
    excluded_corpus_scopes: set[str]
    use_internet_search: bool
    internet_search_repetitions: int
    max_topics: int
    max_evidence_items: int


class OpenRouterHTTPClient:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        timeout: float,
        max_retries: int,
        default_headers: dict[str, str],
    ) -> None:
        self.base_url = base_url.rstrip("/")
        if self.base_url.endswith("/api"):
            self.base_url = f"{self.base_url}/v1"
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max(1, max_retries)
        self.default_headers = default_headers
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create_chat_completion))

    def create_chat_completion(self, **payload: Any) -> Any:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            **self.default_headers,
        }
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = requests.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=self.timeout,
                )
                response.raise_for_status()
                data = response.json()
                message = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                return types.SimpleNamespace(
                    model=data.get("model", ""),
                    choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=message))],
                )
            except Exception as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    raise
                time.sleep(min(2 * attempt, 8))
        raise last_error or RuntimeError("OpenRouter request failed.")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def machine_id(value: object) -> str:
    text = str(value or "").strip().lower()
    cleaned = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return cleaned


def normalize_set(values: Any) -> set[str]:
    if values is None:
        return set()
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, list | tuple | set):
        values = [values]
    return {machine_id(value) for value in values if machine_id(value)}


def normalize_tag_set(values: Any) -> set[str]:
    if values is None:
        return set()
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, list | tuple | set):
        values = [values]
    tags: set[str] = set()
    for value in values:
        text = str(value or "").strip().lower().replace("-", "_")
        if ":" in text:
            prefix, suffix = text.split(":", 1)
            normalized = f"{machine_id(prefix)}:{machine_id(suffix)}"
        else:
            normalized = machine_id(text)
        if normalized:
            tags.add(normalized)
    return tags


def parse_agent_request(*, payload: dict[str, Any], tenant_slug: str, tenant_id: str, project_id: str) -> AgentRequest:
    use_case = machine_id(payload.get("use_case") or DEFAULT_USE_CASE) or DEFAULT_USE_CASE
    skill_key = machine_id(payload.get("skill_key") or payload.get("skill") or use_case) or DEFAULT_USE_CASE
    query = str(payload.get("query") or payload.get("instruction") or "").strip()
    if not query:
        query = (
            "Create a concise executive summary of the tender or project opportunity, "
            "including bid positioning, expected outcomes, competitiveness, and immediate response actions."
        )
    return AgentRequest(
        tenant_slug=tenant_slug,
        tenant_id=tenant_id,
        project_id=str(project_id),
        use_case=use_case,
        skill_key=skill_key,
        query=query,
        excluded_tags=normalize_tag_set(payload.get("excluded_tags") or payload.get("exclude_tags")),
        excluded_kb_folders=normalize_set(payload.get("excluded_kb_folders") or payload.get("exclude_kb_folders")),
        excluded_project_doc_types=normalize_set(
            payload.get("excluded_project_doc_types") or payload.get("exclude_project_doc_types")
        ),
        excluded_corpus_scopes=normalize_set(payload.get("excluded_corpus_scopes") or payload.get("exclude_corpus_scopes")),
        use_internet_search=bool(payload.get("use_internet_search") or payload.get("search_internet") or False),
        internet_search_repetitions=max(
            0,
            min(
                int(payload.get("internet_search_repetitions") or payload.get("search_repetitions") or 0),
                int(getattr(settings, "SUMMARISATION_AGENT_MAX_SEARCH_ROUNDS", DEFAULT_MAX_SEARCH_ROUNDS)),
            ),
        ),
        max_topics=max(1, min(int(payload.get("max_topics") or DEFAULT_MAX_TOPICS), 300)),
        max_evidence_items=max(1, min(int(payload.get("max_evidence_items") or DEFAULT_MAX_EVIDENCE_ITEMS), 40)),
    )


def agent_skill_dir() -> Path:
    configured = str(getattr(settings, "RAG_AGENT_SKILL_DIR", "") or os.getenv("RAG_AGENT_SKILL_DIR", "")).strip()
    if configured:
        return Path(configured)
    return Path(__file__).resolve().parent / "agent_skills"


def load_agent_skill(skill_key: str) -> dict[str, Any]:
    requested_key = machine_id(skill_key) or DEFAULT_USE_CASE
    directory = agent_skill_dir()
    requested_path = directory / f"{requested_key}.md"
    fallback_path = directory / f"{DEFAULT_USE_CASE}.md"

    selected_key = requested_key
    selected_path = requested_path
    fallback_used = False
    if not requested_path.exists():
        selected_key = DEFAULT_USE_CASE
        selected_path = fallback_path
        fallback_used = requested_key != DEFAULT_USE_CASE

    if selected_path.exists():
        content = selected_path.read_text(encoding="utf-8-sig").strip()
    else:
        content = DEFAULT_SKILL_TEXT.strip()
        fallback_used = True

    return {
        "requested_key": requested_key,
        "selected_key": selected_key,
        "path": str(selected_path),
        "fallback_used": fallback_used,
        "content": content,
    }


def load_topics_for_agent(request: AgentRequest) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    kb_root = tenant_index_root(tenant_slug=request.tenant_slug)
    project_root = project_index_root(tenant_slug=request.tenant_slug, project_id=request.project_id)
    kb_topics = read_json(kb_root / "indexes" / "topic_index.json", [])
    project_topics = read_json(project_root / "indexes" / "topic_index.json", [])
    if not isinstance(kb_topics, list):
        kb_topics = []
    if not isinstance(project_topics, list):
        project_topics = []
    loaded = {
        "kb_root": str(kb_root),
        "project_root": str(project_root),
        "kb_topic_count": len(kb_topics),
        "project_topic_count": len(project_topics),
    }
    return [*project_topics, *kb_topics], loaded


def topic_tags(topic: dict[str, Any]) -> set[str]:
    tags = topic.get("tags") or []
    if isinstance(tags, str):
        tags = [tags]
    return normalize_tag_set(tags)


def should_exclude_topic(topic: dict[str, Any], request: AgentRequest) -> tuple[bool, str]:
    tags = topic_tags(topic)
    kb_folder = machine_id(topic.get("kb_folder"))
    project_doc_type = machine_id(topic.get("project_doc_type"))
    corpus_scope = machine_id(topic.get("corpus_scope"))
    if request.excluded_corpus_scopes and corpus_scope in request.excluded_corpus_scopes:
        return True, f"excluded_corpus_scope:{corpus_scope}"
    if request.excluded_kb_folders and kb_folder in request.excluded_kb_folders:
        return True, f"excluded_kb_folder:{kb_folder}"
    if request.excluded_project_doc_types and project_doc_type in request.excluded_project_doc_types:
        return True, f"excluded_project_doc_type:{project_doc_type}"
    matched_tag = sorted(tags & request.excluded_tags)
    if matched_tag:
        return True, f"excluded_tag:{matched_tag[0]}"
    return False, ""


def score_topic(topic: dict[str, Any], query: str) -> float:
    haystack = " ".join(
        str(topic.get(key) or "")
        for key in ("topic_name", "topic_description", "content", "document_name", "kb_folder", "project_doc_type")
    ).lower()
    query_terms = {term for term in re.findall(r"[a-z0-9]{3,}", query.lower())}
    if not query_terms:
        return 1.0
    overlap = sum(1 for term in query_terms if term in haystack)
    scope_boost = 0.4 if topic.get("corpus_scope") == "project_documents" else 0.1
    return overlap + scope_boost


def select_topics(all_topics: list[dict[str, Any]], request: AgentRequest) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    included: list[dict[str, Any]] = []
    excluded_counts: dict[str, int] = {}
    for topic in all_topics:
        excluded, reason = should_exclude_topic(topic, request)
        if excluded:
            excluded_counts[reason] = excluded_counts.get(reason, 0) + 1
            continue
        included.append(topic)
    ranked = sorted(included, key=lambda item: score_topic(item, request.query), reverse=True)
    return ranked[: request.max_topics], {
        "candidate_topic_count": len(all_topics),
        "included_topic_count": len(included),
        "selected_topic_count": min(len(ranked), request.max_topics),
        "excluded_counts": excluded_counts,
    }


def evidence_items(topics: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for topic in topics[:limit]:
        items.append(
            {
                "topic_name": topic.get("topic_name", ""),
                "document_name": topic.get("document_name", ""),
                "page_no": topic.get("page_no"),
                "corpus_scope": topic.get("corpus_scope", ""),
                "kb_folder": topic.get("kb_folder", ""),
                "project_doc_type": topic.get("project_doc_type", ""),
                "source_document_uid": topic.get("source_document_uid", ""),
                "snippet": str(topic.get("content") or topic.get("topic_description") or "")[:500],
            }
        )
    return items


def format_topic_context(topics: list[dict[str, Any]]) -> str:
    chunks: list[str] = []
    for index, topic in enumerate(topics, start=1):
        content = str(topic.get("content") or topic.get("topic_description") or "").strip()
        chunks.append(
            "\n".join(
                [
                    f"[{index}] {topic.get('topic_name', 'Untitled')}",
                    f"Document: {topic.get('document_name', '')} | Page: {topic.get('page_no', '')}",
                    f"Scope: {topic.get('corpus_scope', '')} | KB folder: {topic.get('kb_folder', '')} | Project doc type: {topic.get('project_doc_type', '')}",
                    f"Content: {content[:DEFAULT_TOPIC_CONTENT_CHARS]}",
                ]
            )
        )
    return "\n\n".join(chunks)


def internet_search(query: str, *, round_no: int) -> dict[str, Any]:
    endpoint = str(getattr(settings, "SUMMARISATION_AGENT_WEB_SEARCH_URL", "") or os.getenv("SUMMARISATION_AGENT_WEB_SEARCH_URL", "")).strip()
    if not endpoint:
        return {
            "round": round_no,
            "query": query,
            "status": "skipped",
            "reason": "SUMMARISATION_AGENT_WEB_SEARCH_URL is not configured.",
            "results": [],
        }
    try:
        response = requests.post(endpoint, json={"query": query, "round": round_no}, timeout=30)
        response.raise_for_status()
        payload = response.json()
        results = payload.get("results") if isinstance(payload, dict) else payload
        if not isinstance(results, list):
            results = []
        return {"round": round_no, "query": query, "status": "complete", "results": results[:8]}
    except Exception as exc:
        return {"round": round_no, "query": query, "status": "failed", "reason": str(exc)[:500], "results": []}


def run_internet_search_rounds(request: AgentRequest, selected_topics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not request.use_internet_search or request.internet_search_repetitions <= 0:
        return []
    topic_terms = ", ".join(str(topic.get("topic_name") or "") for topic in selected_topics[:5] if topic.get("topic_name"))
    searches: list[dict[str, Any]] = []
    for round_no in range(1, request.internet_search_repetitions + 1):
        query = f"{request.query} {topic_terms}".strip()
        if round_no > 1:
            query = f"{query} missing risks clarifications public infrastructure delivery"
        searches.append(internet_search(query, round_no=round_no))
    return searches


def build_agent_prompt(
    request: AgentRequest,
    topics: list[dict[str, Any]],
    searches: list[dict[str, Any]],
    skill: dict[str, Any],
) -> list[dict[str, Any]]:
    internet_context = json.dumps(searches, ensure_ascii=False, indent=2) if searches else "No internet search context."
    return [
        {
            "role": "system",
            "content": (
                "You are a configurable RAG document agent. Follow the loaded skill file as the source of truth for "
                "document purpose, structure, style, completion criteria, and quality rules. Use only the provided "
                "indexed evidence and internet context. If internet search is skipped, empty, or failed, do not invent "
                "web facts. Preserve document-specific precision and avoid generic boilerplate.\n\n"
                f"Loaded skill file ({skill.get('selected_key')}):\n{skill.get('content')}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"Use case: {request.use_case}\n"
                f"Skill key: {skill.get('selected_key')}\n"
                f"User instruction: {request.query}\n\n"
                f"Indexed evidence:\n{format_topic_context(topics)}\n\n"
                f"Internet context:\n{internet_context}\n\n"
                "Now generate the final output according to the loaded skill file."
            ),
        },
    ]


def build_client() -> OpenRouterHTTPClient | None:
    api_key = str(getattr(settings, "OPENROUTER_API_KEY", "") or os.getenv("OPENROUTER_API_KEY", "")).strip()
    if not api_key:
        return None
    return OpenRouterHTTPClient(
        base_url=str(getattr(settings, "OPENROUTER_API_BASE", "") or os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")),
        api_key=api_key,
        timeout=float(os.getenv("OPENROUTER_TIMEOUT_SECONDS", "120")),
        max_retries=int(os.getenv("OPENROUTER_MAX_RETRIES", "2")),
        default_headers={
            "HTTP-Referer": str(getattr(settings, "OPENROUTER_HTTP_REFERER", "") or os.getenv("OPENROUTER_SITE_URL", "http://localhost")),
            "X-Title": str(getattr(settings, "OPENROUTER_APP_TITLE", "") or os.getenv("OPENROUTER_APP_NAME", "Scoped RAG APIs")),
        },
    )


def fallback_summary(request: AgentRequest, topics: list[dict[str, Any]], skill: dict[str, Any]) -> str:
    names = [str(topic.get("topic_name") or "Tender evidence") for topic in topics[:6]]
    lead = names[0] if names else "Tender opportunity"
    return (
        f"{lead} with evidence-led compliance review and delivery planning.\n"
        "The available indexed material indicates a documentation-heavy opportunity where the response should connect scope, "
        "risk controls, compliance evidence, programme discipline, and immediate clarification actions.\n\n"
        f"Skill used: {skill.get('selected_key')}\n\n"
        "1 Executive Summary\n"
        "This section should summarize the tender position, expected client value, and the bidder's practical delivery fit.\n\n"
        "1.1 Bid Positioning\n"
        "Position the bidder as a dependable delivery partner with strong document control, practical site coordination, "
        "and clear assumptions against the indexed tender evidence.\n\n"
        "1.2 Expected Outcomes\n"
        "Outcome | How the response addresses it\n"
        "Delivery readiness | Mobilisation plan, named owners, and milestone-led sequencing.\n"
        "Lower compliance risk | Evidence matrix, statutory checks, and clear deviation handling.\n"
        "Programme control | Reporting cadence, escalation paths, and document governance.\n\n"
        "1.3 Why This Bid Is Competitive\n"
        "The bid is competitive if the response converts the indexed evidence into precise commitments, avoids generic language, "
        "and closes gaps through clarification questions.\n\n"
        "2 Immediate Response Actions\n"
        "Confirm evidence owners, validate assumptions, check compliance gaps, and prepare clarifications before the client deadline."
    )


def generate_summary_answer(
    request: AgentRequest,
    topics: list[dict[str, Any]],
    searches: list[dict[str, Any]],
    skill: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    client = build_client()
    model = str(os.getenv("OPENROUTER_SUMMARISATION_MODEL") or os.getenv("OPENROUTER_MODEL") or DEFAULT_MODEL)
    if client is None:
        return fallback_summary(request, topics, skill), {"model": "", "mode": "fallback_no_llm_key"}
    response = client.chat.completions.create(
        model=model,
        messages=build_agent_prompt(request, topics, searches, skill),
        temperature=float(os.getenv("SUMMARISATION_AGENT_TEMPERATURE", "0.2")),
        max_tokens=int(os.getenv("SUMMARISATION_AGENT_MAX_TOKENS", "2200")),
    )
    return response.choices[0].message.content.strip(), {"model": model, "mode": "llm"}


def run_summarisation_agent(
    *,
    tenant_slug: str,
    tenant_id: str,
    project_id: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    request = parse_agent_request(payload=payload, tenant_slug=tenant_slug, tenant_id=tenant_id, project_id=project_id)
    skill = load_agent_skill(request.skill_key)
    all_topics, load_stats = load_topics_for_agent(request)
    selected_topics, selection_stats = select_topics(all_topics, request)
    searches = run_internet_search_rounds(request, selected_topics)
    answer, generation = generate_summary_answer(request, selected_topics, searches, skill)
    return {
        "status": "complete",
        "use_case": request.use_case,
        "skill": {
            "requested_key": skill.get("requested_key"),
            "selected_key": skill.get("selected_key"),
            "path": skill.get("path"),
            "fallback_used": skill.get("fallback_used"),
        },
        "project_id": request.project_id,
        "generated_at": utc_now(),
        "answer": answer,
        "evidence": evidence_items(selected_topics, request.max_evidence_items),
        "filters": {
            "excluded_tags": sorted(request.excluded_tags),
            "excluded_kb_folders": sorted(request.excluded_kb_folders),
            "excluded_project_doc_types": sorted(request.excluded_project_doc_types),
            "excluded_corpus_scopes": sorted(request.excluded_corpus_scopes),
        },
        "internet_search": {
            "enabled": request.use_internet_search,
            "repetitions": request.internet_search_repetitions,
            "rounds": searches,
        },
        "stats": {
            **load_stats,
            **selection_stats,
            "evidence_count": min(len(selected_topics), request.max_evidence_items),
        },
        "generation": generation,
    }
