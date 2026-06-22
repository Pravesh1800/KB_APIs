from __future__ import annotations

import logging
from pathlib import Path

from celery import shared_task
from django.conf import settings
from django.db import transaction
from django.utils import timezone

from control_plane.models import Tenant
from files_app.models import DocumentTrainingStatus, HistoricalFile, HistoricalRecordFile, OrganizationCollateralFile
from files_app.services_integrations import process_due_integration_events, process_integration_event_by_id
from files_app.services_document_training import (
    document_training_artifact_state,
    resolve_document_artifact_paths,
    sync_training_status_from_artifacts,
    train_document_file,
)
from files_app.services_historical_library import process_record_extraction
from files_app.services_org_collateral_extraction import process_collateral_file_extraction
from files_app.services_market_opportunities import refresh_market_opportunity_snapshot
from platform_core.context import clear_tenant_context, get_current_db_alias, set_tenant_context
from platform_core.tenant_db import ensure_tenant_database

logger = logging.getLogger("bidplan.worker")


def _set_task_tenant_context(*, db_alias: str, tenant_slug: str | None, tenant_id: str | None) -> None:
    resolved_alias = str(db_alias or "").strip()
    if not resolved_alias:
        resolved_alias = "control"

    # Ensure tenant DB alias exists in worker/thread contexts where middleware is not invoked.
    if resolved_alias != "control" and resolved_alias not in settings.DATABASES:
        tenant = None
        if tenant_id:
            tenant = Tenant.objects.using("control").filter(id=tenant_id).first()
        if not tenant and tenant_slug:
            tenant = Tenant.objects.using("control").filter(slug=tenant_slug).first()
        if tenant:
            resolved_alias = ensure_tenant_database(tenant)

    set_tenant_context(
        db_alias=resolved_alias,
        tenant_id=tenant_id,
        tenant_slug=tenant_slug,
        is_control_plane=False,
    )


def _training_model_for_name(model_name: str):
    mapping = {
        "historical_file": HistoricalFile,
        "historical_record_file": HistoricalRecordFile,
        "organization_collateral_file": OrganizationCollateralFile,
    }
    model = mapping.get(str(model_name or "").strip())
    if model is None:
        raise ValueError(f"Unsupported training model '{model_name}'.")
    return model


def _training_update_fields(file_obj) -> list[str]:
    concrete_fields = {field.name for field in file_obj._meta.concrete_fields}
    update_fields = [
        "training_status",
        "training_started_at",
        "trained_at",
        "training_error",
    ]
    if "updated_at" in concrete_fields:
        update_fields.append("updated_at")
    return update_fields


def _set_training_status(*, model_name: str, object_id: str, status: str, started_at=None, trained_at=None, error: str = "") -> None:
    model = _training_model_for_name(model_name)
    alias = get_current_db_alias()
    with transaction.atomic(using=alias):
        file_obj = model.objects.using(alias).select_for_update().filter(id=object_id).first()
        if not file_obj:
            raise LookupError(f"Training target not found: {model_name}:{object_id} on {alias}")
        file_obj.training_status = status
        file_obj.training_started_at = started_at
        file_obj.trained_at = trained_at
        if error is not None:
            file_obj.training_error = str(error or "")[:3000]
        file_obj.save(update_fields=_training_update_fields(file_obj))


@shared_task(bind=True)
def process_document_training(
    self,
    *,
    model_name: str,
    object_id: str,
    storage_path: str,
    original_name: str,
    db_alias: str,
    tenant_slug: str | None = None,
    tenant_id: str | None = None,
    request_id: str | None = None,
):
    _set_task_tenant_context(db_alias=db_alias, tenant_slug=tenant_slug, tenant_id=tenant_id)
    started_at = timezone.now()
    try:
        logger.info(
            "Processing document training",
            extra={
                "model_name": model_name,
                "object_id": object_id,
                "storage_path": storage_path,
                "db_alias": db_alias,
                "tenant_slug": tenant_slug,
                "request_id": request_id,
            },
        )
        _set_training_status(
            model_name=model_name,
            object_id=object_id,
            status=DocumentTrainingStatus.TRAINING,
            started_at=started_at,
            error="",
        )
        artifact_paths = resolve_document_artifact_paths(storage_path=storage_path)
        train_document_file(
            source_path=artifact_paths.source_path,
            output_root=artifact_paths.output_root,
            original_name=original_name,
        )
        artifact_state = document_training_artifact_state(storage_path=storage_path)
        if not artifact_state.get("complete"):
            missing = ", ".join(artifact_state.get("missing") or [])
            invalid = ", ".join(artifact_state.get("invalid") or [])
            detail = "; ".join(part for part in [f"missing={missing}" if missing else "", f"invalid={invalid}" if invalid else ""] if part)
            raise RuntimeError(f"Training artifacts are incomplete. {detail}".strip())
        _set_training_status(
            model_name=model_name,
            object_id=object_id,
            status=DocumentTrainingStatus.TRAINED,
            started_at=None,
            trained_at=timezone.now(),
            error="",
        )
        return {"object_id": object_id, "status": DocumentTrainingStatus.TRAINED}
    except Exception as exc:
        logger.exception(
            "Document training failed",
            extra={
                "model_name": model_name,
                "object_id": object_id,
                "storage_path": storage_path,
                "tenant_slug": tenant_slug,
            },
        )
        _set_training_status(
            model_name=model_name,
            object_id=object_id,
            status=DocumentTrainingStatus.PENDING,
            started_at=None,
            trained_at=None,
            error=str(exc),
        )
        return {"object_id": object_id, "status": DocumentTrainingStatus.PENDING, "error": str(exc)[:500]}
    finally:
        clear_tenant_context()


@shared_task(bind=True)
def reconcile_document_training_statuses(
    self,
    *,
    db_alias: str,
    tenant_slug: str | None = None,
    tenant_id: str | None = None,
    limit: int = 500,
    request_id: str | None = None,
):
    _set_task_tenant_context(db_alias=db_alias, tenant_slug=tenant_slug, tenant_id=tenant_id)
    try:
        logger.info(
            "Reconciling document training statuses",
            extra={
                "db_alias": db_alias,
                "tenant_slug": tenant_slug,
                "limit": limit,
                "request_id": request_id,
            },
        )
        alias = get_current_db_alias()
        updated: list[dict[str, str]] = []
        candidates = [
            ("historical_file", HistoricalFile.objects.using(alias).exclude(training_status=DocumentTrainingStatus.TRAINED)),
            ("historical_record_file", HistoricalRecordFile.objects.using(alias).exclude(training_status=DocumentTrainingStatus.TRAINED)),
            ("organization_collateral_file", OrganizationCollateralFile.objects.using(alias).exclude(training_status=DocumentTrainingStatus.TRAINED)),
        ]
        remaining = max(1, int(limit or 500))
        for model_name, queryset in candidates:
            if remaining <= 0:
                break
            for file_obj in queryset.order_by("-training_started_at", "-uploaded_at" if model_name == "historical_file" else "-created_at")[:remaining]:
                if sync_training_status_from_artifacts(file_obj):
                    updated.append({"model": model_name, "id": str(file_obj.id)})
                remaining -= 1
                if remaining <= 0:
                    break
        return {"updated_count": len(updated), "updated": updated}
    finally:
        clear_tenant_context()


@shared_task(bind=True)
def process_integration_outbox_event(
    self,
    *,
    event_id: str,
    db_alias: str,
    tenant_slug: str | None = None,
    tenant_id: str | None = None,
    request_id: str | None = None,
):
    _set_task_tenant_context(db_alias=db_alias, tenant_slug=tenant_slug, tenant_id=tenant_id)
    try:
        logger.info(
            "Processing integration outbox event",
            extra={
                "event_id": event_id,
                "db_alias": db_alias,
                "tenant_slug": tenant_slug,
                "request_id": request_id,
            },
        )
        event = process_integration_event_by_id(event_id=event_id)
        if not event:
            return {"event_id": event_id, "status": "missing"}
        return {"event_id": str(event.id), "status": event.status, "attempts": event.attempts}
    finally:
        clear_tenant_context()


@shared_task(bind=True)
def process_integration_outbox_batch(
    self,
    *,
    db_alias: str,
    tenant_slug: str | None = None,
    tenant_id: str | None = None,
    limit: int = 20,
    request_id: str | None = None,
):
    _set_task_tenant_context(db_alias=db_alias, tenant_slug=tenant_slug, tenant_id=tenant_id)
    try:
        logger.info(
            "Processing integration outbox batch",
            extra={
                "db_alias": db_alias,
                "tenant_slug": tenant_slug,
                "limit": limit,
                "request_id": request_id,
            },
        )
        events = process_due_integration_events(limit=limit)
        return {
            "processed_count": len(events),
            "event_ids": [str(event.id) for event in events],
        }
    finally:
        clear_tenant_context()


@shared_task(bind=True)
def process_historical_record_extraction(
    self,
    *,
    record_id: str,
    db_alias: str,
    tenant_slug: str | None = None,
    tenant_id: str | None = None,
    request_id: str | None = None,
):
    _set_task_tenant_context(db_alias=db_alias, tenant_slug=tenant_slug, tenant_id=tenant_id)
    try:
        logger.info(
            "Processing historical record extraction",
            extra={
                "record_id": record_id,
                "db_alias": db_alias,
                "tenant_slug": tenant_slug,
                "request_id": request_id,
            },
        )
        with transaction.atomic(using=get_current_db_alias()):
            return process_record_extraction(record_id=record_id)
    finally:
        clear_tenant_context()


@shared_task(bind=True)
def process_org_collateral_file_extraction(
    self,
    *,
    file_id: str,
    db_alias: str,
    tenant_slug: str | None = None,
    tenant_id: str | None = None,
    request_id: str | None = None,
):
    _set_task_tenant_context(db_alias=db_alias, tenant_slug=tenant_slug, tenant_id=tenant_id)
    try:
        logger.info(
            "Processing organization collateral file extraction",
            extra={
                "file_id": file_id,
                "db_alias": db_alias,
                "tenant_slug": tenant_slug,
                "request_id": request_id,
            },
        )
        return process_collateral_file_extraction(file_id=file_id)
    finally:
        clear_tenant_context()


@shared_task(bind=True)
def process_scoped_rag_index(
    self,
    *,
    scope: str,
    tenant_slug: str,
    tenant_id: str | None,
    project_id: str | None = "",
    document_uids: list[str] | None = None,
    db_alias: str,
    request_id: str | None = None,
):
    _set_task_tenant_context(db_alias=db_alias, tenant_slug=tenant_slug, tenant_id=tenant_id)
    try:
        from files_app.services_scoped_rag_indexing import (
            KNOWLEDGE_BASE_SCOPE,
            PROJECT_DOCUMENTS_SCOPE,
            collect_kb_documents,
            collect_project_documents,
            project_index_root,
            run_scoped_index,
            tenant_index_root,
            write_progress,
        )
        from control_plane.models import Tenant
        from control_plane.services import resolve_openrouter_api_key

        uid_filter = {str(item) for item in (document_uids or []) if str(item or "").strip()} or None
        tenant = Tenant.objects.using("control").filter(id=tenant_id).first() if tenant_id else None
        env_overrides = {
            "OPENROUTER_API_KEY": resolve_openrouter_api_key(tenant=tenant),
            "OPENROUTER_BASE_URL": str(getattr(settings, "OPENROUTER_API_BASE", "") or ""),
            "OPENROUTER_SITE_URL": str(getattr(settings, "OPENROUTER_HTTP_REFERER", "") or ""),
            "OPENROUTER_APP_NAME": str(getattr(settings, "OPENROUTER_APP_TITLE", "") or "BidPlan"),
        }
        if scope == KNOWLEDGE_BASE_SCOPE:
            index_root = tenant_index_root(tenant_slug=tenant_slug)
            documents = collect_kb_documents(
                tenant_id=str(tenant_id or ""),
                tenant_slug=tenant_slug,
                document_uids=uid_filter,
            )
            resolved_project_id = ""
        elif scope == PROJECT_DOCUMENTS_SCOPE:
            resolved_project_id = str(project_id or "")
            index_root = project_index_root(tenant_slug=tenant_slug, project_id=resolved_project_id)
            documents = collect_project_documents(
                tenant_id=str(tenant_id or ""),
                tenant_slug=tenant_slug,
                project_id=resolved_project_id,
                document_uids=uid_filter,
            )
        else:
            raise ValueError(f"Unsupported scoped RAG index scope: {scope}")

        logger.info(
            "Processing scoped RAG index",
            extra={
                "scope": scope,
                "tenant_slug": tenant_slug,
                "tenant_id": tenant_id,
                "project_id": resolved_project_id,
                "document_count": len(documents),
                "request_id": request_id,
            },
        )
        return run_scoped_index(
            index_root=index_root,
            scope=scope,
            documents=documents,
            tenant_id=str(tenant_id or ""),
            tenant_slug=tenant_slug,
            project_id=resolved_project_id,
            env_overrides=env_overrides,
            preserve_existing_manifest=uid_filter is not None,
        )
    except Exception as exc:
        logger.exception(
            "Scoped RAG index failed",
            extra={
                "scope": scope,
                "tenant_slug": tenant_slug,
                "tenant_id": tenant_id,
                "project_id": project_id,
                "request_id": request_id,
            },
        )
        try:
            from files_app.services_scoped_rag_indexing import project_index_root, tenant_index_root, write_progress

            index_root = (
                tenant_index_root(tenant_slug=tenant_slug)
                if scope == "knowledge_base"
                else project_index_root(tenant_slug=tenant_slug, project_id=str(project_id or ""))
            )
            write_progress(
                index_root,
                status="failed",
                stage="failed",
                latest_error=str(exc)[:3000],
                message="Scoped RAG index task failed.",
            )
        except Exception:
            logger.exception("Failed to record scoped RAG index task failure.")
        raise
    finally:
        clear_tenant_context()


@shared_task(bind=True)
def extract_organization_profile_task(
    self,
    *,
    profile_id: str,
    website_url: str,
    max_pages: int,
    apply_to_profile: bool,
    actor_id: str | None = None,
    db_alias: str,
    tenant_slug: str | None = None,
    tenant_id: str | None = None,
    request_id: str | None = None,
):
    _set_task_tenant_context(db_alias=db_alias, tenant_slug=tenant_slug, tenant_id=tenant_id)
    try:
        from django.contrib.auth import get_user_model
        from django.utils import timezone

        from files_app.models import OrganizationProfile
        from files_app.api.organization_profile import run_organization_profile_extraction

        alias = get_current_db_alias()
        try:
            profile = OrganizationProfile.objects.using(alias).get(id=profile_id)
        except OrganizationProfile.DoesNotExist:
            logger.warning(
                "Org profile extraction task: profile not found",
                extra={"profile_id": profile_id, "tenant_slug": tenant_slug},
            )
            return {"profile_id": profile_id, "status": "missing"}

        actor = None
        if actor_id:
            User = get_user_model()
            try:
                actor = User.objects.using(alias).filter(id=actor_id).first()
            except Exception:
                actor = None

        logger.info(
            "Running organization profile extraction",
            extra={
                "profile_id": profile_id,
                "tenant_slug": tenant_slug,
                "max_pages": max_pages,
                "request_id": request_id,
            },
        )
        try:
            run_organization_profile_extraction(
                profile=profile,
                website_url=website_url,
                max_pages=int(max_pages),
                apply_to_profile=bool(apply_to_profile),
                actor=actor,
            )
            return {"profile_id": profile_id, "status": "succeeded"}
        except Exception as exc:
            logger.exception(
                "Organization profile extraction failed",
                extra={"profile_id": profile_id, "tenant_slug": tenant_slug},
            )
            try:
                profile.refresh_from_db(using=alias)
                summary = dict(profile.extraction_summary or {})
                summary.update(
                    {
                        "status": "failed",
                        "error": str(exc)[:1000],
                        "failed_at": timezone.now().isoformat(),
                    }
                )
                profile.extraction_summary = summary
                profile.save(update_fields=["extraction_summary", "updated_at"])
            except Exception:
                logger.exception("Failed to record extraction failure on profile.")
            return {"profile_id": profile_id, "status": "failed", "error": str(exc)[:500]}
    finally:
        clear_tenant_context()


@shared_task(bind=True, max_retries=1, default_retry_delay=30)
def sync_inbound_emails_task(
    self,
    *,
    config_id: str,
    db_alias: str,
    tenant_slug: str | None = None,
    tenant_id: str | None = None,
    limit: int = 50,
):
    _set_task_tenant_context(db_alias=db_alias, tenant_slug=tenant_slug, tenant_id=tenant_id)
    try:
        from files_app.models import TenantEmailIntegrationConfig
        from files_app.security import decrypt_secret
        from files_app.services_email_integration import sync_inbound_emails

        config = TenantEmailIntegrationConfig.objects.using(get_current_db_alias()).get(id=config_id)
        password = decrypt_secret(config.password_encrypted)
        result = sync_inbound_emails(
            config=config,
            password=password,
            tenant_slug=tenant_slug or "unknown",
            limit=limit,
        )
        logger.info(
            "Email sync completed",
            extra={
                "config_id": config_id,
                "tenant_slug": tenant_slug,
                "fetched": result.fetched,
                "created": result.created,
            },
        )
        return {
            "fetched": result.fetched,
            "created": result.created,
            "skipped_existing": result.skipped_existing,
            "attachments_saved": result.attachments_saved,
        }
    except Exception as exc:
        logger.exception(
            "Email sync failed",
            extra={"config_id": config_id, "tenant_slug": tenant_slug},
        )
        raise self.retry(exc=exc) if self.request.retries < self.max_retries else exc
    finally:
        clear_tenant_context()


@shared_task(bind=True)
def refresh_market_opportunity_snapshot_task(
    self,
    *,
    refresh_reason: str,
    db_alias: str,
    tenant_slug: str | None = None,
    tenant_id: str | None = None,
    actor_id: str | None = None,
):
    _set_task_tenant_context(db_alias=db_alias, tenant_slug=tenant_slug, tenant_id=tenant_id)
    try:
        from django.contrib.auth import get_user_model

        actor = None
        if actor_id:
            actor = get_user_model().objects.using(get_current_db_alias()).filter(id=actor_id).first()

        snapshot = refresh_market_opportunity_snapshot(
            refresh_reason=refresh_reason,
            actor=actor,
            db_alias=get_current_db_alias(),
        )
        logger.info(
            "Market opportunity refresh completed",
            extra={
                "db_alias": db_alias,
                "tenant_slug": tenant_slug,
                "snapshot_id": str(snapshot.id),
                "status": snapshot.refresh_status,
            },
        )
        return {
            "snapshot_id": str(snapshot.id),
            "status": snapshot.refresh_status,
            "provider": snapshot.provider,
        }
    except Exception as exc:
        logger.exception(
            "Market opportunity refresh failed",
            extra={"db_alias": db_alias, "tenant_slug": tenant_slug},
        )
        raise
    finally:
        clear_tenant_context()
