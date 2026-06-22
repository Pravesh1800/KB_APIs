from django.urls import path

from files_app.api.scoped_rag_indexing import ProjectDocumentsIndexAPIView, TenantKnowledgeBaseIndexAPIView
from files_app.api.summarisation_agent import ProjectSummarisationAgentAPIView

urlpatterns = [
    path(
        "tenants/current/knowledge-base/index",
        TenantKnowledgeBaseIndexAPIView.as_view(),
        name="tenant-knowledge-base-index-root",
    ),
    path(
        "projects/<uuid:project_id>/documents/index",
        ProjectDocumentsIndexAPIView.as_view(),
        name="project-documents-index-root",
    ),
    path(
        "projects/<uuid:project_id>/agents/summarisation",
        ProjectSummarisationAgentAPIView.as_view(),
        name="project-summarisation-agent",
    ),
]
