# Scoped RAG Indexing APIs

Standalone snapshot of the tenant Knowledge Base and project-document scoped indexing API implementation.

## Included files

- `files_app/api/scoped_rag_indexing.py` - Django REST API views for tenant KB and project document indexing.
- `files_app/services_scoped_rag_indexing.py` - scoped manifest generation, locking, progress payloads, and index runner orchestration.
- `files_app/scoped_index_urls.py` - URL routes for the scoped index APIs.
- `files_app/tasks.py` - Celery task integration for scoped index execution.
- `knowledge_rag/indexer.py` - core page/topic indexing logic with scoped metadata and underscore-normalized tags.

## API endpoints

```txt
POST /api/tenants/current/knowledge-base/index
GET  /api/tenants/current/knowledge-base/index
POST /api/projects/{project_id}/documents/index
GET  /api/projects/{project_id}/documents/index
```

## Metadata conventions

Machine-readable scope fields and tags use underscore style consistently:

```txt
corpus_scope = knowledge_base | project_documents
kb_folder = risk_playbooks
project_doc_type = tender_document
tags = knowledge_base, kb:risk_playbooks, project_document, project_doc_type:tender_document
```

## Verified behavior

Final E2E test passed on 2026-06-22:

- KB selected-document indexing preserves existing manifest records.
- Project selected-document indexing writes only project-scoped artifacts.
- Both APIs return `202 Accepted` and complete successfully.
- New topics include `tenant_id`, `source_document_uid`, `corpus_scope`, and folder/type metadata.
- No hyphen-style machine tags remain in new output.
