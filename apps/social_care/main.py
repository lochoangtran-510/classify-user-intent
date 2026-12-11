from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from intent_mlops.social_care.engine import DEFAULT_CONFIG_PATH, SocialCareEngine
from intent_mlops.social_care.knowledge_base import load_business_catalog

STATIC_DIR = Path(__file__).resolve().parent / "static"
SESSION_COOKIE_NAME = "luma_sc_session"
SESSION_TTL_SECONDS = 12 * 3600


class CommentRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    post_id: str | None = None
    author_name: str = Field(default="Khách hàng", min_length=1, max_length=80)
    channel: str = Field(default="public_comment", pattern="^(public_comment|private_dm)$")
    training_consent: bool = True


class CompareRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class BurstRequest(BaseModel):
    count: int = Field(default=25, ge=1, le=100)
    post_id: str | None = None


class TicketUpdateRequest(BaseModel):
    status: str = Field(pattern="^(OPEN|IN_PROGRESS|RESOLVED)$")
    assigned_note: str | None = Field(default=None, max_length=500)


class StaffReplyRequest(BaseModel):
    reply_text: str = Field(min_length=1, max_length=2000)
    staff_name: str = Field(default="Chuyên viên CSKH", min_length=1, max_length=80)


class BookingCreateRequest(BaseModel):
    customer_name: str = Field(default="Khách hàng", min_length=1, max_length=80)
    kind: str = Field(default="service", min_length=1, max_length=40)
    title: str = Field(min_length=1, max_length=200)
    price: str = Field(default="", max_length=120)
    meta: str = Field(default="", max_length=300)


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=120)
    password: str = Field(min_length=1, max_length=120)


class OODReviewRequest(BaseModel):
    confirmed_label: str = Field(default="", max_length=120)
    review_ids: list[str] | None = None
    cluster_id: str | None = None
    review_status: str = Field(default="CONFIRMED", pattern="^(CONFIRMED|DISMISSED|PENDING)$")
    reviewer_note: str = Field(default="", max_length=500)
    reviewer_name: str | None = Field(default=None, max_length=120)
    reviewer_email: str | None = Field(default=None, max_length=120)


class SwitchModelRequest(BaseModel):
    active_alias: str = Field(pattern="^(v0|v6|v7_demo)$")
    inference_mode: str | None = Field(
        default=None, pattern="^(modal_with_fallback|local_fallback_only)$"
    )


class RunGateRequest(BaseModel):
    scenario: str = Field(pattern="^(reject_g4|promote_pass)$")
    cycle_mode: str = Field(default="manual_step", pattern="^(manual_step|auto_scheduler)$")
    snapshot_sha256: str | None = None
    step_delay_seconds: float = Field(default=0.0, ge=0.0, le=2.0)


class SchedulerRequest(BaseModel):
    enabled: bool
    interval_seconds: float | None = Field(default=None, gt=0.05, le=3600.0)


class RecordKaggleCycleRequest(BaseModel):
    candidate_version: str = Field(min_length=1, max_length=160)
    snapshot_sha256: str = Field(min_length=8, max_length=128)
    new_intents: list[str] = Field(min_length=1)
    new_sample_count: int = Field(ge=1)
    replay_sample_count: int = Field(ge=0)
    gates: dict[str, Any]
    accepted: bool
    metrics: dict[str, float] = Field(default_factory=dict)
    kaggle_training_ref: str = Field(min_length=1, max_length=200)
    kaggle_evaluation_ref: str | None = None
    evaluation_mode: str = Field(default="kaggle_validation_fast", max_length=64)
    gpu_count: int = Field(default=2, ge=1, le=16)
    gpu_name: str = Field(default="Tesla T4", max_length=120)
    world_size: int = Field(default=2, ge=1, le=16)
    training_time_sec: float = Field(default=0.0, ge=0.0)
    peak_vram_gb: float = Field(default=0.0, ge=0.0)
    cycle_mode: str = Field(default="kaggle_2x_t4", max_length=64)
    ingestion_mode: str = Field(default="live_kaggle_continual_pipeline", max_length=64)
    snapshot_dir: str | None = None
    bundle_dir: str | None = None
    decision_path: str | None = None
    modal_app: str | None = None


def _sign_session(payload: dict[str, Any], secret: bytes) -> str:
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    body = base64.urlsafe_b64encode(raw).decode("ascii")
    sig = hmac.new(secret, body.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{body}.{sig}"


def _verify_session(token: str | None, secret: bytes) -> dict[str, Any] | None:
    if not token or "." not in token:
        return None
    body, sig = token.rsplit(".", 1)
    expected = hmac.new(secret, body.encode("ascii"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        return None
    try:
        payload = json.loads(base64.urlsafe_b64decode(body.encode("ascii")).decode("utf-8"))
        if not isinstance(payload, dict):
            return None
        if float(payload.get("exp", 0)) < time.time():
            return None
        return payload
    except (ValueError, KeyError, TypeError):
        return None


def create_app(
    *,
    engine: SocialCareEngine | None = None,
    config_path: Path = DEFAULT_CONFIG_PATH,
    auto_seed_if_empty: bool = False,
    enforce_rbac: bool | None = None,
) -> FastAPI:
    def _build_default_engine() -> SocialCareEngine:
        enable_modal = os.getenv("SOCIAL_CARE_ENABLE_MODAL", "1").strip() not in {"0", "false", "no"}
        enable_online_tr = os.getenv("SOCIAL_CARE_ENABLE_ONLINE_TRANSLATION", "1").strip() not in {
            "0",
            "false",
            "no",
        }
        return SocialCareEngine(
            config_path=config_path,
            enable_modal_remote=enable_modal,
            enable_online_translation=enable_online_tr,
        )

    active_engine = engine or _build_default_engine()
    rbac_enabled = (
        enforce_rbac
        if enforce_rbac is not None
        else os.getenv("SOCIAL_CARE_ENFORCE_RBAC", "0").strip() in {"1", "true", "yes"}
    )
    secure_cookies = os.getenv("SOCIAL_CARE_SECURE_COOKIES", "0").strip() in {"1", "true", "yes"}
    session_secret = (
        os.getenv("SOCIAL_CARE_SESSION_SECRET", "").strip() or secrets.token_hex(32)
    ).encode("utf-8")
    staff_password = os.getenv("SOCIAL_CARE_STAFF_PASSWORD", "luma-staff")
    admin_password = os.getenv("SOCIAL_CARE_ADMIN_PASSWORD", "luma-admin")
    demo_users = {
        "staff@luma.vn": {
            "email": "staff@luma.vn",
            "name": "Nguyễn Minh Anh (CSKH #1)",
            "role": "staff",
            "password": staff_password,
        },
        "staff2@luma.vn": {
            "email": "staff2@luma.vn",
            "name": "Trần Quốc Bảo (CSKH #2)",
            "role": "staff",
            "password": staff_password,
        },
        "mlops@luma.vn": {
            "email": "mlops@luma.vn",
            "name": "Lê Hoàng Phúc (MLOps Admin)",
            "role": "mlops_admin",
            "password": admin_password,
        },
    }

    def _current_user(request: Request) -> dict[str, Any] | None:
        return _verify_session(request.cookies.get(SESSION_COOKIE_NAME), session_secret)

    def _require_roles(*allowed_roles: str):
        def _dep(request: Request) -> dict[str, Any] | None:
            user = _current_user(request)
            if not rbac_enabled:
                return user
            if user is None:
                raise HTTPException(status_code=401, detail="Vui lòng đăng nhập tài khoản nội bộ để truy cập.")
            if user.get("role") not in allowed_roles:
                raise HTTPException(
                    status_code=403,
                    detail=f"Tài khoản vai trò '{user.get('role')}' không có quyền thao tác mục này.",
                )
            return user

        return _dep

    require_staff = _require_roles("staff", "mlops_admin")
    require_admin = _require_roles("mlops_admin")

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if auto_seed_if_empty and active_engine.store.count_comments() == 0:
            active_engine.reset_demo()
        yield
        active_engine.stop_scheduler()

    app = FastAPI(
        title="Luma Travel & Dining — Social Care & Continual MLOps Hub",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.engine = active_engine

    @app.middleware("http")
    async def no_stale_ui_cache(request: Request, call_next):
        response = await call_next(request)
        if request.url.path in {"/", "/shop", "/staff", "/mlops"} or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store, max-age=0"
        return response

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="social-care-static")

    def _serve_spa() -> Any:
        index_file = STATIC_DIR / "index.html"
        if index_file.is_file():
            return FileResponse(index_file)
        return JSONResponse(
            {
                "service": "Luma Travel & Dining Social Care Hub",
                "status": "ok",
                "docs_url": "/docs",
                "health_url": "/api/health",
            }
        )

    @app.get("/")
    @app.get("/shop")
    @app.get("/staff")
    @app.get("/mlops")
    def index() -> Any:
        return _serve_spa()

    @app.get("/api/health")
    def api_health() -> dict[str, Any]:
        payload = active_engine.health()
        payload["rbac"] = {"enforced": rbac_enabled}
        return payload

    @app.get("/metrics")
    def prometheus_metrics() -> PlainTextResponse:
        return PlainTextResponse(
            content=active_engine.render_prometheus_metrics(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.get("/api/auth/me")
    def api_auth_me(request: Request) -> dict[str, Any]:
        user = _current_user(request)
        return {
            "rbac_enforced": rbac_enabled,
            "authenticated": user is not None,
            "user": (
                {"email": user["email"], "name": user["name"], "role": user["role"]}
                if user is not None
                else None
            ),
        }

    @app.post("/api/auth/login")
    def api_auth_login(payload: LoginRequest, response: Response) -> dict[str, Any]:
        account = demo_users.get(payload.email.strip().lower())
        if account is None or not hmac.compare_digest(payload.password, account["password"]):
            raise HTTPException(status_code=401, detail="Email hoặc mật khẩu không đúng.")
        session_payload = {
            "email": account["email"],
            "name": account["name"],
            "role": account["role"],
            "exp": time.time() + SESSION_TTL_SECONDS,
        }
        token = _sign_session(session_payload, session_secret)
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=token,
            httponly=True,
            secure=secure_cookies,
            samesite="lax",
            max_age=SESSION_TTL_SECONDS,
            path="/",
        )
        return {
            "authenticated": True,
            "user": {
                "email": account["email"],
                "name": account["name"],
                "role": account["role"],
            },
        }

    @app.post("/api/auth/logout")
    def api_auth_logout(response: Response) -> dict[str, Any]:
        response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
        return {"authenticated": False}

    @app.get("/api/catalog")
    def api_catalog() -> dict[str, Any]:
        return load_business_catalog()

    @app.get("/api/posts")
    def api_posts(
        limit_per_post: int = Query(default=50, ge=1, le=200),
        channel: str | None = Query(default=None, pattern="^(public_comment|private_dm)$"),
    ) -> dict[str, Any]:
        return {
            "posts": active_engine.list_posts(limit_per_post=limit_per_post, channel=channel),
            "serving_state": active_engine.store.get_serving_state(),
        }

    @app.get("/api/messages")
    def api_messages(
        request: Request,
        channel: str | None = Query(default=None, pattern="^(public_comment|private_dm)$"),
        author_name: str | None = Query(default=None, max_length=80),
        post_id: str | None = Query(default=None, max_length=80),
        limit: int = Query(default=150, ge=1, le=500),
    ) -> dict[str, Any]:
        # Full cross-customer omnichannel inbox requires staff/admin role when RBAC is enforced.
        if rbac_enabled and not (channel == "private_dm" and author_name):
            require_staff(request)
        return {
            "messages": active_engine.list_messages(
                channel=channel,
                author_name=author_name,
                post_id=post_id,
                limit=limit,
            ),
        }

    @app.post("/api/messages/{comment_id}/reply", dependencies=[Depends(require_staff)])
    def api_staff_reply(
        comment_id: str,
        payload: StaffReplyRequest,
        request: Request,
    ) -> dict[str, Any]:
        user = _current_user(request)
        staff_name = user["name"] if user else payload.staff_name
        updated = active_engine.reply_as_staff(
            comment_id=comment_id,
            reply_text=payload.reply_text,
            staff_name=staff_name,
        )
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Comment not found: {comment_id}")
        return {"message": updated}

    @app.get("/api/bookings")
    def api_list_bookings(
        request: Request,
        customer_name: str | None = Query(default=None, max_length=80),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> dict[str, Any]:
        if rbac_enabled and not customer_name:
            require_staff(request)
        return {"bookings": active_engine.list_bookings(customer_name=customer_name, limit=limit)}

    @app.post("/api/bookings")
    def api_create_booking(payload: BookingCreateRequest) -> dict[str, Any]:
        booking = active_engine.create_booking(
            customer_name=payload.customer_name,
            kind=payload.kind,
            title=payload.title,
            price=payload.price,
            meta=payload.meta,
        )
        return {"booking": booking}

    @app.post("/api/comments")
    def api_create_comment(payload: CommentRequest) -> dict[str, Any]:
        return active_engine.process_comment(
            text=payload.text,
            post_id=payload.post_id,
            author_name=payload.author_name,
            source_channel="web_live",
            channel=payload.channel,
            training_consent=payload.training_consent,
        )

    @app.post("/api/comments/compare", dependencies=[Depends(require_admin)])
    def api_compare_comment(payload: CompareRequest) -> dict[str, Any]:
        return active_engine.compare_v0_vs_champion(text=payload.text)

    @app.post("/api/comments/burst", dependencies=[Depends(require_admin)])
    def api_comments_burst(payload: BurstRequest) -> dict[str, Any]:
        return active_engine.run_campaign_burst(
            count=payload.count,
            post_id=payload.post_id,
        )

    @app.post("/api/comments/import-csv", dependencies=[Depends(require_admin)])
    async def api_import_csv(
        file: Annotated[UploadFile, File(...)],
        post_id: Annotated[str | None, Form()] = None,
    ) -> dict[str, Any]:
        raw = await file.read()
        try:
            return active_engine.import_csv_bytes(raw, default_post_id=post_id)
        except (UnicodeDecodeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/analytics", dependencies=[Depends(require_staff)])
    def api_analytics() -> dict[str, Any]:
        return active_engine.get_analytics()

    @app.get("/api/tickets", dependencies=[Depends(require_staff)])
    def api_list_tickets(
        department: str | None = Query(default=None),
        status: str | None = Query(default=None),
    ) -> dict[str, Any]:
        return {
            "tickets": active_engine.list_tickets(department=department, status=status),
        }

    @app.patch("/api/tickets/{ticket_id}", dependencies=[Depends(require_staff)])
    def api_update_ticket(ticket_id: str, payload: TicketUpdateRequest) -> dict[str, Any]:
        updated = active_engine.update_ticket(
            ticket_id=ticket_id,
            status=payload.status,
            assigned_note=payload.assigned_note,
        )
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Ticket not found: {ticket_id}")
        return {"ticket": updated}

    @app.get("/api/ood/clusters", dependencies=[Depends(require_staff)])
    def api_ood_clusters() -> dict[str, Any]:
        return active_engine.get_ood_clusters()

    @app.post("/api/ood/review", dependencies=[Depends(require_staff)])
    def api_ood_review(payload: OODReviewRequest, request: Request) -> dict[str, Any]:
        if not payload.review_ids and not payload.cluster_id:
            raise HTTPException(
                status_code=400, detail="Provide either review_ids or cluster_id"
            )
        if payload.review_status == "CONFIRMED" and not payload.confirmed_label.strip():
            raise HTTPException(
                status_code=400, detail="Provide confirmed_label when confirming review items"
            )
        user = _current_user(request)
        if user is not None:
            reviewed_by = str(user.get("name") or user.get("email") or "Chuyên viên CSKH")
            reviewed_by_email = str(user.get("email") or "")
        else:
            reviewed_by = (payload.reviewer_name or "").strip() or "Chuyên viên CSKH"
            reviewed_by_email = (payload.reviewer_email or "").strip()
        return active_engine.review_ood(
            confirmed_label=payload.confirmed_label,
            review_ids=payload.review_ids,
            cluster_id=payload.cluster_id,
            review_status=payload.review_status,
            reviewer_note=payload.reviewer_note,
            reviewed_by=reviewed_by,
            reviewed_by_email=reviewed_by_email,
        )

    @app.get("/api/mlops/history-6000", dependencies=[Depends(require_admin)])
    def api_mlops_history_6000() -> dict[str, Any]:
        return active_engine.get_history_6000()

    @app.get("/api/mlops/versions", dependencies=[Depends(require_admin)])
    def api_mlops_versions() -> dict[str, Any]:
        return active_engine.list_mlflow_versions()

    @app.get("/api/mlops/versions/{version_ref}/training-data", dependencies=[Depends(require_admin)])
    def api_mlops_version_training_data(version_ref: str) -> dict[str, Any]:
        return active_engine.get_version_training_data(version_ref)

    @app.get("/api/mlops/notifications", dependencies=[Depends(require_staff)])
    def api_mlops_notifications(limit: int = Query(default=30, ge=1, le=100)) -> dict[str, Any]:
        return active_engine.get_mlops_notifications(limit=limit)

    @app.get("/api/mlops/observability", dependencies=[Depends(require_staff)])
    def api_mlops_observability() -> dict[str, Any]:
        return active_engine.get_observability()

    @app.get("/api/mlops/trigger-status", dependencies=[Depends(require_staff)])
    def api_mlops_trigger_status() -> dict[str, Any]:
        return active_engine.get_trigger_status()

    @app.post("/api/mlops/run-trigger-pack", dependencies=[Depends(require_admin)])
    def api_mlops_run_trigger_pack() -> dict[str, Any]:
        return active_engine.run_trigger_test_pack()

    @app.post("/api/mlops/switch-model", dependencies=[Depends(require_admin)])
    def api_switch_model(payload: SwitchModelRequest) -> dict[str, Any]:
        state = active_engine.switch_model(
            active_alias=payload.active_alias,
            inference_mode=payload.inference_mode,
        )
        return {"serving_state": state}

    @app.post("/api/mlops/cycle/snapshot", dependencies=[Depends(require_admin)])
    def api_cycle_snapshot() -> dict[str, Any]:
        try:
            return active_engine.create_snapshot()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/mlops/cycle/run-gate", dependencies=[Depends(require_admin)])
    def api_cycle_run_gate(payload: RunGateRequest) -> dict[str, Any]:
        try:
            return active_engine.run_live_gate(
                scenario=payload.scenario,
                cycle_mode=payload.cycle_mode,
                snapshot_sha256=payload.snapshot_sha256,
                step_delay_seconds=payload.step_delay_seconds,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/mlops/retrain-progress", dependencies=[Depends(require_staff)])
    def api_get_retrain_progress() -> dict[str, Any]:
        return active_engine.get_retrain_progress()

    @app.post("/api/mlops/retrain-progress", dependencies=[Depends(require_admin)])
    def api_update_retrain_progress(payload: dict[str, Any]) -> dict[str, Any]:
        return active_engine.update_retrain_progress(payload)

    @app.post("/api/mlops/cycle/record-kaggle", dependencies=[Depends(require_admin)])
    def api_cycle_record_kaggle(payload: RecordKaggleCycleRequest) -> dict[str, Any]:
        try:
            return active_engine.record_kaggle_cycle(
                candidate_version=payload.candidate_version,
                snapshot_sha256=payload.snapshot_sha256,
                new_intents=payload.new_intents,
                new_sample_count=payload.new_sample_count,
                replay_sample_count=payload.replay_sample_count,
                gates=payload.gates,
                accepted=payload.accepted,
                metrics=payload.metrics,
                kaggle_training_ref=payload.kaggle_training_ref,
                kaggle_evaluation_ref=payload.kaggle_evaluation_ref,
                evaluation_mode=payload.evaluation_mode,
                gpu_count=payload.gpu_count,
                gpu_name=payload.gpu_name,
                world_size=payload.world_size,
                training_time_sec=payload.training_time_sec,
                peak_vram_gb=payload.peak_vram_gb,
                cycle_mode=payload.cycle_mode,
                ingestion_mode=payload.ingestion_mode,
                snapshot_dir=payload.snapshot_dir,
                bundle_dir=payload.bundle_dir,
                decision_path=payload.decision_path,
                modal_app=payload.modal_app,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/mlops/rollback", dependencies=[Depends(require_admin)])
    def api_rollback() -> dict[str, Any]:
        return active_engine.rollback_to_v6()

    @app.post("/api/mlops/scheduler", dependencies=[Depends(require_admin)])
    def api_scheduler(payload: SchedulerRequest) -> dict[str, Any]:
        return active_engine.set_scheduler(
            enabled=payload.enabled,
            interval_seconds=payload.interval_seconds,
        )

    @app.post("/api/demo/reset", dependencies=[Depends(require_admin)])
    def api_demo_reset() -> dict[str, Any]:
        return active_engine.reset_demo()

    return app


app = create_app(auto_seed_if_empty=True)
