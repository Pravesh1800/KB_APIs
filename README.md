# Scoped RAG Indexing APIs

Standalone snapshot of the tenant Knowledge Base and project-document scoped indexing API implementation.

## Included files

- `files_app/api/scoped_rag_indexing.py` - Django REST API views for tenant KB and project document indexing.
- `files_app/api/summarisation_agent.py` - Django REST API view for the summarisation agent.
- `files_app/services_scoped_rag_indexing.py` - scoped manifest generation, locking, progress payloads, and index runner orchestration.
- `files_app/services_summarisation_agent.py` - skill-driven agent retrieval, exclusion filters, optional repeated internet search, evidence packaging, and answer generation.
- `files_app/agent_skills/summarisation.md` - default replaceable markdown skill file used by the agent.
- `files_app/scoped_index_urls.py` - URL routes for the scoped index APIs.
- `files_app/tasks.py` - Celery task integration for scoped index execution.
- `knowledge_rag/indexer.py` - core page/topic indexing logic with scoped metadata and underscore-normalized tags.

## API endpoints

```txt
POST /api/tenants/current/knowledge-base/index
GET  /api/tenants/current/knowledge-base/index
POST /api/projects/{project_id}/documents/index
GET  /api/projects/{project_id}/documents/index
POST /api/projects/{project_id}/agents/summarisation
```

## Metadata conventions

Machine-readable scope fields and tags use underscore style consistently:

```txt
corpus_scope = knowledge_base | project_documents
kb_folder = risk_playbooks
project_doc_type = tender_document
tags = knowledge_base, kb:risk_playbooks, project_document, project_doc_type:tender_document
```

## Summarisation agent API

Default use case and skill are `summarisation`.

```http
POST /api/projects/{project_id}/agents/summarisation
Content-Type: application/json
```

Example request:

```json
{
  "query": "Create an executive summary with bid positioning, outcomes, competitiveness, and immediate response actions.",
  "use_case": "summarisation",
  "skill_key": "summarisation",
  "use_internet_search": true,
  "internet_search_repetitions": 2,
  "excluded_kb_folders": ["clause_library"],
  "excluded_tags": ["kb:legal_standards"],
  "excluded_project_doc_types": ["supporting_document"],
  "max_topics": 80,
  "max_evidence_items": 12
}
```

Skill behavior:

- The endpoint is intentionally generic even though the route is named `summarisation`.
- `skill_key` selects `files_app/agent_skills/{skill_key}.md`.
- If `skill_key` is omitted, the API uses `use_case`; if both are omitted, it uses `summarisation`.
- To reuse the same agent for another document type, add or replace a markdown skill file and call the API with that `skill_key`.
- The skill file controls purpose, output structure, quality rules, and style. Retrieval, tag exclusions, internet-search repetitions, and evidence packaging stay the same.
- If a requested skill file is missing, the API falls back to `summarisation.md` and returns that in the `skill` response metadata.

Filtering behavior:

- `excluded_kb_folders` removes KB folders such as `clause_library`, `risk_playbooks`, or `legal_standards`.
- `excluded_tags` removes exact machine tags such as `kb:clause_library` or `project_document`.
- `excluded_project_doc_types` removes project document groups such as `tender_document` or `supporting_document`.
- `excluded_corpus_scopes` can remove full scopes such as `knowledge_base` or `project_documents`.

Internet search behavior:

- If `use_internet_search` is `false`, the agent only uses indexed KB/project topics.
- If `use_internet_search` is `true`, the agent repeats search up to `internet_search_repetitions`.
- The code expects an optional `SUMMARISATION_AGENT_WEB_SEARCH_URL` setting/env var. If not configured, search rounds are reported as `skipped` and no web facts are invented.

Example response shape:

```json
{
  "status": "complete",
  "use_case": "summarisation",
  "skill": {
    "requested_key": "summarisation",
    "selected_key": "summarisation",
    "path": "files_app/agent_skills/summarisation.md",
    "fallback_used": false
  },
  "project_id": "uuid",
  "answer": "Municipal utilities expansion with strict technical compliance...",
  "evidence": [
    {
      "topic_name": "Scope of Work",
      "document_name": "Tender.pdf",
      "page_no": 12,
      "corpus_scope": "project_documents",
      "snippet": "..."
    }
  ],
  "filters": {
    "excluded_kb_folders": ["clause_library"]
  },
  "internet_search": {
    "enabled": true,
    "repetitions": 2,
    "rounds": []
  },
  "stats": {
    "kb_topic_count": 120,
    "project_topic_count": 240,
    "selected_topic_count": 80
  }
}
```

## Verified behavior

Final E2E test passed on 2026-06-22:

- KB selected-document indexing preserves existing manifest records.
- Project selected-document indexing writes only project-scoped artifacts.
- Both APIs return `202 Accepted` and complete successfully.
- New topics include `tenant_id`, `source_document_uid`, `corpus_scope`, and folder/type metadata.
- No hyphen-style machine tags remain in new output.
