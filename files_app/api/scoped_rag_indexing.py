from __future__ import annotations

import logging
from typing import Any

from rest_framework import status
from rest_framework.response import Response
from rest_framework.views import APIView

from audit.services import log_audit_event
from files_app.access import get_proposal_bid_with_access
from files_app.services_scoped_rag_indexing import (
    collect_kb_documents,
    collect_project_documents,
    normalize_document_uid_filter,
    project_index_root,
    status_payload,
    tenant_id_from_request,
    tenant_index_root,
    tenant_slug_from_request,
    write_progress,
)
from files_app.tasks import process_scoped_rag_index
from platform_core.permissions import CanManageHistoricalData, IsTenantUser

logger = logging.getLogger(__name__)


def _request_task_context(request) -> dict[str, Any]:
    return {
        "db_alias": getattr(request, "db_alias", "control"),
        "request_id": getattr(request, "request_id", None),
    }


def _document_uid_filter(request) -> set[str] | None:
    payload = request.data if isinstance(request.data, dict) else {}
    return normalize_document_uid_filter(
        payload.get("document_uids")
        or payload.get("document_ids")
        or payload.get("document_uid")
        or payload.get("document_id")
    )


def _dispatch_index_task_or_error(*, index_root, task_kwargs: dict[str, Any]) -> tuple[Any | None, Response | None]:
    try:
        return process_scoped_rag_index.delay(**task_kwargs), None
    except Exception as exc:
        logger.exception("Failed to dispatch scoped RAG index task.", extra=task_kwargs)
        write_progress(
            index_root,
            status="failed",
            stage="failed",
            latest_error=str(exc)[:3000],
            message="Scoped RAG index task could not be queued or completed.",
        )
        return None, Response(
            {
                "status": "failed_to_queue_or_run",
                "detail": str(exc),
                "index": status_payload(index_root),
            },
            status=status.HTTP_503_SERVICE_UNAVAILABLE,
        )


def _log_index_request_audit(*, request, action: str, entity_type: str, entity_id: str, details: dict[str, Any]) -> None:
    try:
        log_audit_event(
            request=request,
            action=action,
            entity_type=entity_type,
            entity_id=entity_id,
            details=details,
        )
    except Exception:
        logger.warning("Scoped RAG index audit logging failed.", exc_info=True)


class TenantKnowledgeBaseIndexAPIView(APIView):
    permission_classes = [IsTenantUser]

    def get(self, request):
        tenant_slug = tenant_slug_from_request(request)
        return Response(status_payload(tenant_index_root(tenant_slug=tenant_slug)))

    def post(self, request):
        if not CanManageHistoricalData().has_permission(request, self):
            return Response({"detail": CanManageHistoricalData.message}, status=status.HTTP_403_FORBIDDEN)

        tenant_slug = tenant_slug_from_request(request)
        tenant_id = tenant_id_from_request(request)
        index_root = tenant_index_root(tenant_slug=tenant_slug)
        document_uids = _document_uid_filter(request)
        documents = collect_kb_documents(tenant_id=tenant_id, tenant_slug=tenant_slug, document_uids=document_uids)
        write_progress(
            index_root,
            status="queued",
            stage="queued",
            scope="knowledge_base",
            tenant_id=tenant_id,
            tenant_slug=tenant_slug,
            documents_scanned=len(documents),
            message="Knowledge base indexing queued.",
            latest_error="",
        )
        async_result, error_response = _dispatch_index_task_or_error(
            index_root=index_root,
            task_kwargs={
                "scope": "knowledge_base",
                "tenant_slug": tenant_slug,
                "tenant_id": tenant_id,
                "project_id": "",
                "document_uids": sorted(document_uids) if document_uids else None,
                **_request_task_context(request),
            },
        )
        if error_response is not None:
            return error_response
        _log_index_request_audit(
            request=request,
            action="rag_index.knowledge_base.request",
            entity_type="rag_index",
            entity_id=tenant_slug,
            details={"document_uid_count": len(document_uids or []), "task_id": str(async_result.id)},
        )
        return Response(
            {
                "status": "queued",
                "scope": "knowledge_base",
                "task_id": str(async_result.id),
                "documents_scanned": len(documents),
                "index": status_payload(index_root),
            },
            status=status.HTTP_202_ACCEPTED,
        )


class ProjectDocumentsIndexAPIView(APIView):
    permission_classes = [IsTenantUser]

    def get(self, request, project_id):
        get_proposal_bid_with_access(request=request, bid_id=project_id)
        tenant_slug = tenant_slug_from_request(request)
        return Response(status_payload(project_index_root(tenant_slug=tenant_slug, project_id=str(project_id))))

    def post(self, request, project_id):
        if not CanManageHistoricalData().has_permission(request, self):
            return Response({"detail": CanManageHistoricalData.message}, status=status.HTTP_403_FORBIDDEN)
        bid = get_proposal_bid_with_access(request=request, bid_id=project_id)

        tenant_slug = tenant_slug_from_request(request)
        tenant_id = tenant_id_from_request(request)
        project_id_text = str(bid.id)
        index_root = project_index_root(tenant_slug=tenant_slug, project_id=project_id_text)
        document_uids = _document_uid_filter(request)
        documents = collect_project_documents(
            tenant_id=tenant_id,
            tenant_slug=tenant_slug,
            project_id=project_id_text,
            document_uids=document_uids,
        )
        write_progress(
            index_root,
            status="queued",
            stage="queued",
            scope="project_documents",
            tenant_id=tenant_id,
            tenant_slug=tenant_slug,
            project_id=project_id_text,
            documents_scanned=len(documents),
            message="Project document indexing queued.",
            latest_error="",
        )
        async_result, error_response = _dispatch_index_task_or_error(
            index_root=index_root,
            task_kwargs={
                "scope": "project_documents",
                "tenant_slug": tenant_slug,
                "tenant_id": tenant_id,
                "project_id": project_id_text,
                "document_uids": sorted(document_uids) if document_uids else None,
                **_request_task_context(request),
            },
        )
        if error_response is not None:
            return error_response
        _log_index_request_audit(
            request=request,
            action="rag_index.project_documents.request",
            entity_type="bid",
            entity_id=project_id_text,
            details={"document_uid_count": len(document_uids or []), "task_id": str(async_result.id)},
        )
        return Response(
            {
                "status": "queued",
                "scope": "project_documents",
                "project_id": project_id_text,
                "task_id": str(async_result.id),
                "documents_scanned": len(documents),
                "index": status_payload(index_root),
            },
            status=status.HTTP_202_ACCEPTED,
        )
