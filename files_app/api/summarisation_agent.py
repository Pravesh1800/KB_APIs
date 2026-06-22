from __future__ import annotations

import logging
from typing import Any

from rest_framework import status
from rest_framework.response import Response
from rest_framework.views import APIView

from audit.services import log_audit_event
from files_app.access import get_proposal_bid_with_access
from files_app.services_scoped_rag_indexing import tenant_id_from_request, tenant_slug_from_request
from files_app.services_summarisation_agent import run_summarisation_agent
from platform_core.permissions import IsTenantUser

logger = logging.getLogger(__name__)


def _log_agent_request_audit(*, request, project_id: str, details: dict[str, Any]) -> None:
    try:
        log_audit_event(
            request=request,
            action="rag_agent.summarisation.request",
            entity_type="bid",
            entity_id=project_id,
            details=details,
        )
    except Exception:
        logger.warning("Summarisation agent audit logging failed.", exc_info=True)


class ProjectSummarisationAgentAPIView(APIView):
    permission_classes = [IsTenantUser]

    def post(self, request, project_id):
        bid = get_proposal_bid_with_access(request=request, bid_id=project_id)
        payload = request.data if isinstance(request.data, dict) else {}
        tenant_slug = tenant_slug_from_request(request)
        tenant_id = tenant_id_from_request(request)
        project_id_text = str(bid.id)
        try:
            result = run_summarisation_agent(
                tenant_slug=tenant_slug,
                tenant_id=tenant_id,
                project_id=project_id_text,
                payload=payload,
            )
        except Exception as exc:
            logger.exception(
                "Summarisation agent failed.",
                extra={"project_id": project_id_text, "tenant_slug": tenant_slug},
            )
            return Response(
                {
                    "status": "failed",
                    "project_id": project_id_text,
                    "detail": str(exc)[:3000],
                },
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )
        _log_agent_request_audit(
            request=request,
            project_id=project_id_text,
            details={
                "use_case": result.get("use_case"),
                "selected_topic_count": (result.get("stats") or {}).get("selected_topic_count"),
                "internet_search_enabled": (result.get("internet_search") or {}).get("enabled"),
            },
        )
        return Response(result, status=status.HTTP_200_OK)
