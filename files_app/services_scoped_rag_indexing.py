from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from django.conf import settings

from files_app.models import OrganizationCollateralFile, TenantFile
from files_app.storage import resolve_stored_media_path

KNOWLEDGE_BASE_SCOPE = "knowledge_base"
PROJECT_DOCUMENTS_SCOPE = "project_documents"
INDEX_SCHEMA_VERSION = "scoped_rag_index_v1"
RAG_PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "knowledge_rag"


@dataclass(frozen=True)
class ScopedDocument:
    uid: str
    original_name: str
    stored_path: str
    content_type: str
    size_bytes: int
    corpus_scope: str
    source_tags: list[str]
    tenant_id: str
    project_id: str = ""
    kb_folder: str = ""
    project_doc_type: str = ""


class ScopedIndexAlreadyRunning(RuntimeError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def slugify(value: object, *, fallback: str = "untitled") -> str:
    text = str(value or "").strip().lower()
    cleaned = "".join(char if char.isalnum() else "-" for char in text)
    cleaned = "-".join(part for part in cleaned.split("-") if part)
    return cleaned or fallback


def machine_id(value: object, *, fallback: str = "untitled") -> str:
    text = str(value or "").strip().lower()
    cleaned = "".join(char if char.isalnum() else "_" for char in text)
    cleaned = "_".join(part for part in cleaned.split("_") if part)
    return cleaned or fallback


def read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:
        return default


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tenant_slug_from_request(request) -> str:
    tenant = getattr(request, "tenant", None)
    return slugify(getattr(tenant, "slug", None), fallback="unknown")


def tenant_id_from_request(request) -> str:
    tenant = getattr(request, "tenant", None)
    tenant_id = getattr(tenant, "id", None)
    return str(tenant_id) if tenant_id else ""


def tenant_index_root(*, tenant_slug: str) -> Path:
    return Path(settings.MEDIA_ROOT) / "tenants" / tenant_slug / "indexes" / "kb"


def project_index_root(*, tenant_slug: str, project_id: str) -> Path:
    return Path(settings.MEDIA_ROOT) / "tenants" / tenant_slug / "indexes" / "projects" / str(project_id)


def progress_path(index_root: Path) -> Path:
    return index_root / "logs" / "scoped_index_progress.json"


def manifest_path(index_root: Path) -> Path:
    return index_root / "documents" / "manifest.json"


def status_payload(index_root: Path) -> dict[str, Any]:
    progress = read_json(progress_path(index_root), {})
    pipeline = read_json(index_root / "logs" / "pipeline_progress.json", {})
    manifest = read_json(manifest_path(index_root), [])
    topics = read_json(index_root / "indexes" / "topic_index.json", [])
    relationships = read_json(index_root / "indexes" / "relationship_map.json", {})
    failed_pages = read_json(index_root / "indexes" / "failed_pages.json", [])
    placeholder_pages = read_json(index_root / "indexes" / "placeholder_pages.json", [])
    return {
        **progress,
        "pipeline_progress": pipeline,
        "documents_scanned": len(manifest),
        "topic_count": len(topics) if isinstance(topics, list) else 0,
        "relationship_status": relationships.get("status") if isinstance(relationships, dict) else "",
        "relationship_count": len((relationships or {}).get("biome_relations", [])) if isinstance(relationships, dict) else 0,
        "failed_pages": len(failed_pages) if isinstance(failed_pages, list) else 0,
        "placeholder_pages": len(placeholder_pages) if isinstance(placeholder_pages, list) else 0,
        "artifact_paths": {
            "root": str(index_root),
            "manifest": str(manifest_path(index_root)),
            "topic_index": str(index_root / "indexes" / "topic_index.json"),
            "relationship_map": str(index_root / "indexes" / "relationship_map.json"),
            "progress": str(progress_path(index_root)),
        },
    }


def write_progress(index_root: Path, **updates: Any) -> None:
    existing = read_json(progress_path(index_root), {})
    payload = {
        **existing,
        **updates,
        "updated_at": utc_now(),
    }
    write_json(progress_path(index_root), payload)


@contextmanager
def index_lock(index_root: Path):
    lock_path = index_root / "logs" / "index.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    stale_after = max(1, int(getattr(settings, "SCOPED_RAG_INDEX_LOCK_STALE_SECONDS", 12 * 60 * 60)))
    if lock_path.exists():
        try:
            age = time.time() - lock_path.stat().st_mtime
        except OSError:
            age = 0
        if age < stale_after:
            raise ScopedIndexAlreadyRunning(f"Index already running for {index_root}")
        lock_path.unlink(missing_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(fd, json.dumps({"pid": os.getpid(), "created_at": utc_now()}).encode("utf-8"))
        yield
    finally:
        os.close(fd)
        lock_path.unlink(missing_ok=True)


def path_parts(value: object) -> list[str]:
    return [part for part in str(value or "").replace("\\", "/").split("/") if part]


def clean_storage_path(value: object) -> str:
    return "/".join(path_parts(value))


def file_name_from_storage_path(value: object, *, fallback: str = "document") -> str:
    parts = path_parts(value)
    return parts[-1] if parts else fallback


def kb_folder_from_path(value: object) -> str:
    parts = path_parts(value)
    lowered = [part.lower().replace(" ", "-").replace("_", "-") for part in parts]
    if "kb" in lowered:
        index = lowered.index("kb")
        if index + 1 < len(parts):
            return machine_id(parts[index + 1], fallback="uncategorized")
    return "uncategorized"


def project_doc_type_from_path(value: object) -> str:
    lowered = [part.lower().replace(" ", "-").replace("_", "-") for part in path_parts(value)]
    if "tender-documents" in lowered or "tender_documents" in lowered or "rfp" in lowered:
        return "tender_document"
    return "supporting_document"


def is_kb_source_path(*, tenant_slug: str, value: object) -> bool:
    parts = path_parts(value)
    lowered = [part.lower().replace(" ", "-").replace("_", "-") for part in parts]
    return len(parts) >= 4 and lowered[0] == "tenants" and lowered[1] == tenant_slug and lowered[2] == "kb"


def is_project_source_path(*, tenant_slug: str, project_id: str, value: object) -> bool:
    parts = path_parts(value)
    lowered = [part.lower().replace(" ", "-").replace("_", "-") for part in parts]
    return (
        len(parts) >= 7
        and lowered[0] == "tenants"
        and lowered[1] == tenant_slug
        and lowered[2] == "projects"
        and parts[3] == str(project_id)
        and lowered[4] == "docs"
        and lowered[5] in {"tender-documents", "supporting-documents", "tender_documents", "supporting_documents"}
    )


def kb_folder_from_file(file_obj: OrganizationCollateralFile) -> str:
    metadata_folder = ""
    item = getattr(file_obj, "item", None)
    if item is not None:
        metadata_folder = machine_id(getattr(item, "name", ""), fallback="")
    path = str(file_obj.storage_path or file_obj.relative_path or "").replace("\\", "/")
    parts = [part for part in path.split("/") if part]
    lowered = [part.lower().replace(" ", "-").replace("_", "-") for part in parts]
    for marker in ("knowledge-base", "knowledge-base-index", "kb"):
        if marker in lowered:
            idx = lowered.index(marker)
            if idx + 1 < len(parts):
                return machine_id(parts[idx + 1], fallback=metadata_folder or "uncategorized")
    folder = kb_folder_from_path(path)
    return folder if folder != "uncategorized" else metadata_folder or "uncategorized"


def collect_kb_documents(*, tenant_id: str, tenant_slug: str, document_uids: set[str] | None = None) -> list[ScopedDocument]:
    queryset = OrganizationCollateralFile.objects.select_related("item").order_by("created_at", "id")
    documents: list[ScopedDocument] = []
    for file_obj in queryset:
        uid = str(file_obj.id)
        if document_uids is not None and uid not in document_uids:
            continue
        storage_path = clean_storage_path(file_obj.storage_path or file_obj.relative_path)
        if not is_kb_source_path(tenant_slug=tenant_slug, value=storage_path):
            continue
        folder = kb_folder_from_file(file_obj)
        documents.append(
            ScopedDocument(
                uid=uid,
                original_name=str(file_obj.original_name or file_name_from_storage_path(storage_path)),
                stored_path=storage_path,
                content_type=str(file_obj.content_type or ""),
                size_bytes=int(file_obj.size_bytes or 0),
                corpus_scope=KNOWLEDGE_BASE_SCOPE,
                source_tags=["knowledge_base", f"kb:{folder}"],
                tenant_id=tenant_id,
                kb_folder=folder,
            )
        )
    return documents


def collect_project_documents(*, tenant_id: str, tenant_slug: str, project_id: str, document_uids: set[str] | None = None) -> list[ScopedDocument]:
    queryset = TenantFile.objects.filter(proposal_id=str(project_id)).order_by("created_at", "id")
    documents: list[ScopedDocument] = []
    for file_obj in queryset:
        uid = str(file_obj.id)
        if document_uids is not None and uid not in document_uids:
            continue
        storage_path = clean_storage_path(file_obj.relative_path)
        if not is_project_source_path(tenant_slug=tenant_slug, project_id=str(project_id), value=storage_path):
            continue
        doc_type = project_doc_type_from_path(storage_path)
        documents.append(
            ScopedDocument(
                uid=uid,
                original_name=file_name_from_storage_path(storage_path),
                stored_path=storage_path,
                content_type=str(file_obj.content_type or ""),
                size_bytes=int(file_obj.size_bytes or 0),
                corpus_scope=PROJECT_DOCUMENTS_SCOPE,
                source_tags=["project_document", f"project_doc_type:{doc_type}"],
                tenant_id=tenant_id,
                project_id=str(project_id),
                project_doc_type=doc_type,
            )
        )
    return documents


def manifest_record(document: ScopedDocument) -> dict[str, Any] | None:
    try:
        absolute_path = resolve_stored_media_path(document.stored_path, require_file=True)
    except Exception:
        return None
    extension = absolute_path.suffix.lower()
    digest = sha256_file(absolute_path)
    return {
        "schema_version": INDEX_SCHEMA_VERSION,
        "document_id": document.uid,
        "original_name": document.original_name,
        "stored_path": str(absolute_path),
        "source_path": str(absolute_path),
        "extension": extension,
        "mime_type": document.content_type,
        "size_bytes": document.size_bytes or absolute_path.stat().st_size,
        "sha256": digest,
        "source_document_uid": document.uid,
        "tenant_id": document.tenant_id,
        "project_id": document.project_id,
        "corpus_scope": document.corpus_scope,
        "kb_folder": document.kb_folder,
        "project_doc_type": document.project_doc_type,
        "source_tags": document.source_tags,
        "indexed_signature": f"{document.uid}:{digest}:{INDEX_SCHEMA_VERSION}",
        "ingested_at": utc_now(),
        "ingest_strategy": "db_manifest",
    }


def prune_changed_documents(index_root: Path, *, changed_document_ids: set[str]) -> None:
    if not changed_document_ids:
        return
    topic_path = index_root / "indexes" / "topic_index.json"
    topics = read_json(topic_path, [])
    if isinstance(topics, list):
        remaining = [
            entry
            for entry in topics
            if str(entry.get("source_document_uid") or entry.get("document_id") or "") not in changed_document_ids
        ]
        if len(remaining) != len(topics):
            write_json(topic_path, remaining)
    for issue_name in ("failed_pages.json", "placeholder_pages.json"):
        issue_path = index_root / "indexes" / issue_name
        issues = read_json(issue_path, [])
        if isinstance(issues, list):
            remaining_issues = [
                issue for issue in issues if str(issue.get("document_id") or "") not in changed_document_ids
            ]
            if len(remaining_issues) != len(issues):
                write_json(issue_path, remaining_issues)


def write_manifest(
    index_root: Path,
    *,
    documents: list[ScopedDocument],
    preserve_unmentioned_documents: bool = False,
) -> dict[str, Any]:
    previous = read_json(manifest_path(index_root), [])
    previous_by_uid = {
        str(record.get("source_document_uid") or record.get("document_id")): record
        for record in previous
        if isinstance(record, dict)
    }
    records: list[dict[str, Any]] = []
    missing: list[dict[str, str]] = []
    changed_ids: set[str] = set()
    skipped_count = 0
    current_uids = {document.uid for document in documents}
    if preserve_unmentioned_documents:
        records.extend(
            record
            for record in previous
            if isinstance(record, dict)
            and str(record.get("source_document_uid") or record.get("document_id") or "") not in current_uids
        )
    for document in documents:
        record = manifest_record(document)
        if record is None:
            missing.append({"document_uid": document.uid, "name": document.original_name, "error": "source_file_missing"})
            continue
        previous_record = previous_by_uid.get(document.uid)
        if previous_record and previous_record.get("indexed_signature") == record.get("indexed_signature"):
            skipped_count += 1
        else:
            changed_ids.add(document.uid)
        records.append(record)
    prune_changed_documents(index_root, changed_document_ids=changed_ids)
    write_json(manifest_path(index_root), records)
    return {
        "documents_scanned": len(documents),
        "documents_available": len(records),
        "documents_skipped_same_signature": skipped_count,
        "documents_changed_or_new": len(changed_ids),
        "documents_failed": len(missing),
        "failed_documents": missing,
    }


def run_rag_script(index_root: Path, script_name: str, *, env_overrides: dict[str, str] | None = None) -> str:
    env = os.environ.copy()
    for key, value in (env_overrides or {}).items():
        if value:
            env[str(key)] = str(value)
    env["PDF_VISION_RAG_ROOT"] = str(index_root)
    env["PYTHONIOENCODING"] = "utf-8"
    result = subprocess.run(
        [sys.executable, script_name],
        cwd=RAG_PACKAGE_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=int(getattr(settings, "SCOPED_RAG_INDEX_TIMEOUT_SECONDS", 24 * 60 * 60)),
    )
    output = (result.stdout or "") + (result.stderr or "")
    log_path = index_root / "logs" / "scoped_index_pipeline.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"\n[{utc_now()}] $ {script_name}\n")
        handle.write(output)
        if result.returncode:
            handle.write(f"\nCommand failed with exit code {result.returncode}\n")
    if result.returncode:
        raise RuntimeError(output.strip() or f"{script_name} failed with exit code {result.returncode}")
    return output


def run_scoped_index(
    *,
    index_root: Path,
    scope: str,
    documents: list[ScopedDocument],
    tenant_id: str,
    tenant_slug: str,
    project_id: str = "",
    env_overrides: dict[str, str] | None = None,
    preserve_existing_manifest: bool = False,
) -> dict[str, Any]:
    index_root.mkdir(parents=True, exist_ok=True)
    with index_lock(index_root):
        run_id = uuid.uuid4().hex
        write_progress(
            index_root,
            run_id=run_id,
            schema_version=INDEX_SCHEMA_VERSION,
            scope=scope,
            tenant_id=tenant_id,
            tenant_slug=tenant_slug,
            project_id=project_id,
            status="running",
            stage="manifest",
            latest_error="",
        )
        try:
            manifest_stats = write_manifest(
                index_root,
                documents=documents,
                preserve_unmentioned_documents=preserve_existing_manifest,
            )
            write_progress(
                index_root,
                **manifest_stats,
                status="running",
                stage="indexing",
                message="Manifest prepared; running topic indexer.",
            )
            if manifest_stats["documents_available"] == 0:
                write_progress(
                    index_root,
                    status="complete",
                    stage="complete",
                    message="No available documents to index.",
                    documents_indexed=0,
                )
                return status_payload(index_root)
            run_rag_script(index_root, "indexer.py", env_overrides=env_overrides)
            topics = read_json(index_root / "indexes" / "topic_index.json", [])
            write_progress(
                index_root,
                status="running",
                stage="relationship_map",
                message="Topic index complete; building relationship map.",
                topic_count=len(topics) if isinstance(topics, list) else 0,
            )
            run_rag_script(index_root, "relationship_map.py", env_overrides=env_overrides)
            final_status = status_payload(index_root)
            write_progress(
                index_root,
                status="complete",
                stage="complete",
                message="Scoped index and relationship map are complete.",
                topic_count=final_status.get("topic_count", 0),
                relationship_count=final_status.get("relationship_count", 0),
                latest_error="",
            )
            return status_payload(index_root)
        except Exception as exc:
            write_progress(
                index_root,
                status="failed",
                stage="failed",
                message="Scoped index failed.",
                latest_error=str(exc)[:3000],
            )
            raise


def normalize_document_uid_filter(value: Any) -> set[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, Iterable):
        values = [str(item) for item in value]
    else:
        values = [str(value)]
    cleaned = {item.strip() for item in values if item and item.strip()}
    return cleaned or None
