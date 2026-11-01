import asyncio
import hmac
import logging
import os
import sqlite3
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from intent_mlops.assistant.access import scope
from intent_mlops.assistant.activities import ActivityStore
from intent_mlops.assistant.catalog import (
    CAPABILITIES,
    CATALOG,
    catalog,
    route_request,
    route_selection,
)
from intent_mlops.assistant.http import error_response, install_http
from intent_mlops.assistant.operations import compatibility, readiness
from intent_mlops.assistant.security import LOCAL_ENVIRONMENTS, IdentityGateway
from intent_mlops.assistant.telemetry import operational_report
from intent_mlops.bootstrap import build_container
from intent_mlops.config import PROJECT_ROOT
from intent_mlops.idempotency import (
    validate_idempotency_key,
)
from intent_mlops.inference.gateway import RemoteInferenceError
from intent_mlops.support.routing import FLOWS, SupportDemoGateway
from intent_mlops.support.store import TRANSITIONS, SupportStore, fingerprint

STATIC = Path(__file__).with_name("static")
Key = Annotated[str, Header(alias="Idempotency-Key", min_length=1, max_length=128, pattern=r"^[!-~]+$")]
Note = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Login(Payload):
    profile_id: str = Field(min_length=1, max_length=100)


class Intake(Payload):
    text: str = Field(min_length=1, max_length=4096)
    selected_flow: str | None = Field(default=None, min_length=1, max_length=100)

    @field_validator("selected_flow")
    @classmethod
    def available_flow(cls, value):
        if value is not None:
            route_selection(value)
        return value

    @field_validator("text")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("Vui lòng nhập nội dung yêu cầu")
        return value


class NewTicket(Payload):
    selection_source: Literal["MODEL_SUGGESTION", "USER_SELECTION"] | None = None
    request_id: str = Field(min_length=1, max_length=64)
    flow: Literal["lost_card", "damaged_card", "declined_card", "manual"]
    card_id: str | None = Field(default=None, max_length=100)
    transaction_id: str | None = Field(default=None, max_length=100)
    note: str = Field(default="", max_length=1000)
    confirmed: Literal[True]


class Version(Payload):
    version: int = Field(ge=1)


class StatusChange(Version):
    status: Literal["IN_PROGRESS", "WAITING_CUSTOMER", "RESOLVED", "CLOSED"]
    note: Note


class ClassificationChange(Version):
    intent: Literal["report_lost_card", "damaged_card", "card_declined", "oos"]
    reason: Note


class NewActivity(Payload):
    selection_source: Literal["MODEL_SUGGESTION", "USER_SELECTION"] | None = None
    request_id: str = Field(min_length=1, max_length=64)
    kind: str = Field(min_length=1, max_length=100)
    parameters: dict = Field(default_factory=dict)
    confirmed: bool = False


class ActivityFeedback(Payload):
    intent: str = Field(min_length=1, max_length=100)
    reason: Note


class Cancellation(Version):
    confirmed: Literal[True]


def create_assistant_app(config_path=None, *, demo_login: bool | None = None):
    config_path = config_path or os.environ.get("INTENT_MLOPS_CONFIG") or PROJECT_ROOT / "configs/support_mock.yaml"
    container = build_container(config_path, allow_unavailable=True)
    if container.settings.model.backend == "mock":
        container.prediction_service.gateway = SupportDemoGateway(
            container.settings.model.version, container.settings.model.schema_version,
        )
    store = SupportStore(container.repository)
    activities = ActivityStore(store)
    oidc = None
    if os.environ.get("LUMA_OIDC_CONFIG"):
        if os.environ.get("LUMA_GATEWAY_CONFIG"):
            raise ValueError("Choose either browser OIDC or bearer introspection, not both")
        from intent_mlops.assistant.oidc import BrowserIdentity
        oidc = BrowserIdentity(os.environ["LUMA_OIDC_CONFIG"], store)
    gateway = None if oidc else IdentityGateway.from_environment(container.settings.environment)
    if gateway:
        gateway.provision(store)
    local = container.settings.environment in LOCAL_ENVIRONMENTS
    enabled = os.environ.get("SUPPORT_DEMO_LOGIN") == "1" if demo_login is None else demo_login
    enabled = enabled and local and gateway is None and oidc is None
    if enabled:
        store.seed_demo()
        activities.seed_demo()
    app = FastAPI(title="Luma · Trợ lý đa dịch vụ demo", version="0.1.0")
    app.state.container, app.state.support_store = container, store
    app.state.activity_store = activities

    app.state.identity_gateway = gateway
    app.state.browser_identity = oidc
    if oidc:
        oidc.install(app)
    app.state.inference_failure = False
    per_minute = int(os.environ.get("LUMA_INTAKES_PER_MINUTE", "20"))
    concurrent = int(os.environ.get("LUMA_CONCURRENT_INFERENCE", "2"))
    if min(per_minute, concurrent) < 1:
        raise ValueError("Intake limits must be positive")

    @app.middleware("http")
    async def browser_boundary(request, call_next):
        origin = request.headers.get("origin")
        if request.method not in {"GET", "HEAD", "OPTIONS"} and origin:
            parsed = urlsplit(origin)
            expected = (oidc or gateway).config.get("public_origin") if oidc or gateway else None
            if ((expected and origin != expected) or (not expected and parsed.netloc != request.headers.get("host"))
                    or parsed.scheme not in {"http", "https"}):
                return error_response(request.state.request_id, 403, "Nguồn yêu cầu không hợp lệ")
        response = await call_next(request)
        response.headers.update({
            "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "same-origin", "X-Frame-Options": "DENY",
            "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'",
        })
        return response

    async def identity(request: Request):
        authorization = request.headers.get("authorization", "")
        if oidc:
            return oidc.authenticate(request)
        if gateway:
            return await gateway.authenticate(authorization[7:] if authorization.startswith("Bearer ") else "")
        bearer = authorization.startswith("Bearer ")
        token = authorization[7:] if bearer else request.cookies.get("support_session", "")
        if not token:
            raise HTTPException(401, "Vui lòng đăng nhập")
        actor = store.session(token)
        if (not bearer and request.method not in {"GET", "HEAD"}
                and not hmac.compare_digest(request.headers.get("x-csrf-token", ""), actor["csrf_token"])):
            raise HTTPException(403, "Phiên thao tác không hợp lệ. Vui lòng tải lại trang")
        return actor

    async def customer(actor: Annotated[dict, Depends(identity)]):
        if actor["role"] != "CUSTOMER":
            raise HTTPException(403, "Chức năng dành cho khách hàng")
        return actor

    async def agent(actor: Annotated[dict, Depends(identity)]):
        if actor["role"] != "AGENT":
            raise HTTPException(403, "Chức năng dành cho nhân viên hỗ trợ")
        return actor

    @app.get("/health")
    async def health():
        if not local:
            return {"status": "ok"}
        return {"status": "ok", "demo": True, "model_backend": container.settings.model.backend,
                "model_version": container.settings.model.version, "routing_version": CATALOG["version"]}

    @app.get("/ready")
    async def ready():
        result = await asyncio.to_thread(readiness, container, inference_failure=app.state.inference_failure)
        if not local:
            result = {"status": result["status"], "manual": result["manual"],
                      "inference": {"status": result["inference"]["status"]}}
        return JSONResponse(result, status_code=200 if result["status"] == "ready" else 503)

    @app.get("/assistant/api/operations")
    async def operations(actor: Annotated[dict, Depends(identity)]):
        if actor["role"] != "OPERATOR" or not scope(actor, "operations:read"):
            raise HTTPException(403, "Không có quyền vận hành")
        return {"readiness": readiness(container, inference_failure=app.state.inference_failure),
                "metrics": {**app.state.http_metrics.report(),
                            **await asyncio.to_thread(operational_report, container.repository)}}

    @app.get("/assistant/api/meta")
    @app.get("/support/api/meta")
    async def meta():
        return {"demo": True, "demo_login": enabled, "auth_mode": "oidc" if oidc else "gateway" if gateway else "demo",
                "login_url": "/auth/login" if oidc else None,
                "model_backend": container.settings.model.backend if local else ("mock" if container.settings.model.backend == "mock" else "real"),
                "flows": FLOWS, "routing_version": CATALOG["version"], "catalog": catalog(),
                "agent_url": os.environ.get("SUPPORT_AGENT_URL", "http://127.0.0.1:8502")}

    @app.get("/assistant/api/demo/profiles")
    @app.get("/support/api/demo/profiles")
    async def profiles():
        if not enabled:
            raise HTTPException(404 if not local else 503, "Đăng nhập demo chưa được bật")
        return store.profiles()

    @app.post("/assistant/api/demo/login")
    @app.post("/support/api/demo/login")
    async def login(payload: Login, response: Response):
        if not enabled:
            raise HTTPException(404 if not local else 503, "Đăng nhập demo chưa được bật")
        result = store.login(payload.profile_id)
        response.set_cookie("support_session", result["access_token"], httponly=True,
                            secure=os.environ.get("SUPPORT_SECURE_COOKIE") == "1", samesite="strict", max_age=8 * 3600)
        return result

    @app.get("/assistant/api/me")
    @app.get("/support/api/me")
    async def me(actor: Annotated[dict, Depends(identity)]):
        return {"user": {key: actor[key] for key in ("id", "display_name", "role")}, "csrf_token": actor["csrf_token"]}

    @app.post("/assistant/api/logout")
    @app.post("/support/api/logout")
    async def logout(request: Request, response: Response, actor: Annotated[dict, Depends(identity)]):
        if oidc:
            oidc.logout(request, response)
            return {"status": "logged_out"}
        if gateway:
            raise HTTPException(409, "Vui lòng đăng xuất tại gateway xác thực")
        token = request.headers.get("authorization", "")[7:] or request.cookies.get("support_session", "")
        store.logout(token)
        response.delete_cookie("support_session")
        return {"status": "logged_out"}

    @app.get("/support/api/cards")
    async def cards(actor: Annotated[dict, Depends(customer)]):
        return store.cards(actor["id"])

    @app.get("/support/api/transactions")
    async def transactions(actor: Annotated[dict, Depends(customer)]):
        return store.transactions(actor["id"])

    @app.post("/assistant/api/requests")
    @app.post("/support/api/requests")
    async def intake(payload: Intake, key: Key, request: Request, actor: Annotated[dict, Depends(customer)]):
        validate_idempotency_key(key)
        selection = {"selected_flow": payload.selected_flow}
        existing = store.existing_request(actor["id"], key, payload.text, **selection)
        if existing:
            return existing
        claim = store.claim_intake(actor["id"], key, payload.text, per_minute=per_minute,
                                   concurrent=None if payload.selected_flow else concurrent,
                                   lease_seconds=max(180, container.settings.model.timeout_seconds + 60),
                                   **selection)
        try:
            # A different worker may have completed between the fast lookup and claim.
            existing = store.existing_request(actor["id"], key, payload.text, **selection)
            if existing:
                return existing
            if payload.selected_flow:
                return store.save_request(actor["id"], key, payload.text,
                                          route_selection(payload.selected_flow),
                                          correlation_id=request.state.request_id, **selection)
            event = None
            try:
                if compatibility(container)["status"] != "ready":
                    raise RemoteInferenceError("Catalog incompatible")
                event = await asyncio.to_thread(container.prediction_service.predict, payload.text,
                    idempotency_key="support:" + fingerprint([actor["id"], key]))
                routing = route_request(event)
                app.state.inference_failure = False
            except RemoteInferenceError:
                app.state.inference_failure = True
                logging.getLogger(__name__).warning("Inference unavailable; accepting manual intake")
                routing = {"version": CATALOG["version"], "kind": "UNAVAILABLE", "flow": "manual", **FLOWS["manual"]}
            return store.save_request(actor["id"], key, payload.text, routing, event,
                                      correlation_id=request.state.request_id, **selection)
        finally:
            try:
                store.release_intake(actor["id"], key, claim)
            except sqlite3.Error:
                logging.getLogger(__name__).warning("Intake lease release failed; lease will expire")

    @app.get("/assistant/api/requests/{request_id}")
    @app.get("/support/api/requests/{request_id}")
    async def intake_detail(request_id: str, actor: Annotated[dict, Depends(customer)]):
        return store.request(actor["id"], request_id)

    @app.post("/support/api/tickets")
    async def create_ticket(payload: NewTicket, key: Key, actor: Annotated[dict, Depends(customer)]):
        validate_idempotency_key(key)
        return store.create_ticket(actor, key, payload.model_dump())

    @app.get("/support/api/tickets")
    async def tickets(actor: Annotated[dict, Depends(identity)], status: str | None = None,
                      limit: int | None = Query(default=None, ge=1, le=100),
                      cursor: str | None = Query(default=None, max_length=2048),
                      q: str = Query(default="", max_length=180)):
        if status is not None and status not in TRANSITIONS:
            raise HTTPException(422, "Trạng thái không hợp lệ")
        return store.tickets(actor, status, limit=limit if limit is not None else (50 if q else None), cursor=cursor, query=q)

    @app.get("/support/api/tickets/{ticket_id}")
    async def ticket(ticket_id: str, actor: Annotated[dict, Depends(identity)]):
        return store.ticket(actor, ticket_id)

    @app.post("/support/api/tickets/{ticket_id}/claim")
    async def claim(ticket_id: str, payload: Version, actor: Annotated[dict, Depends(agent)]):
        return store.change_ticket(actor, ticket_id, "claim", payload.model_dump())

    @app.post("/support/api/tickets/{ticket_id}/status")
    async def status(ticket_id: str, payload: StatusChange, actor: Annotated[dict, Depends(agent)]):
        return store.change_ticket(actor, ticket_id, "status", payload.model_dump())

    @app.post("/support/api/tickets/{ticket_id}/classification")
    async def classification(ticket_id: str, payload: ClassificationChange, actor: Annotated[dict, Depends(agent)],
                             key: str | None = Header(default=None, alias="Idempotency-Key", pattern=r"^[!-~]{1,128}$")):
        if not scope(actor, "labels:propose"):
            raise HTTPException(403, "Không có quyền đề xuất nhãn")
        return store.change_ticket(actor, ticket_id, "classification", payload.model_dump(), key=key)

    @app.get("/assistant/api/resources")
    async def resources(actor: Annotated[dict, Depends(customer)]):
        return activities.resources(actor)

    @app.get("/assistant/api/activities")
    async def activity_list(actor: Annotated[dict, Depends(identity)],
                            limit: int | None = Query(default=None, ge=1, le=100),
                            cursor: str | None = Query(default=None, max_length=2048),
                            status: Literal["DONE", "ACTIVE", "CONFIRMED", "PENDING", "CANCELLED"] | None = None,
                            q: str = Query(default="", max_length=180)):
        return activities.list(actor, limit=limit if limit is not None else (50 if q else None), cursor=cursor, status=status, query=q)

    @app.get("/assistant/api/activities/{activity_id}")
    async def activity_detail(activity_id: str, actor: Annotated[dict, Depends(identity)]):
        return activities.view(actor, activity_id)

    @app.post("/assistant/api/activities")
    async def execute(payload: NewActivity, key: Key, actor: Annotated[dict, Depends(customer)]):
        validate_idempotency_key(key)
        return activities.execute(actor, key, payload.model_dump())

    @app.post("/assistant/api/activities/{activity_id}/cancel")
    async def cancel(activity_id: str, payload: Cancellation, actor: Annotated[dict, Depends(customer)]):
        return activities.cancel(actor, activity_id, payload.version)

    @app.post("/assistant/api/activities/{activity_id}/feedback")
    async def feedback(activity_id: str, payload: ActivityFeedback, actor: Annotated[dict, Depends(agent)],
                       key: str | None = Header(default=None, alias="Idempotency-Key", pattern=r"^[!-~]{1,128}$")):
        if payload.intent not in CAPABILITIES:
            raise HTTPException(422, "Chọn nhãn thuộc chức năng đã cung cấp")
        return activities.propose(actor, activity_id, payload.model_dump(), key=key)

    app.mount("/assets", StaticFiles(directory=STATIC), name="assistant-assets")

    @app.get("/", include_in_schema=False)
    async def portal():
        return FileResponse(STATIC / "index.html")

    install_http(app, secure=not local, max_body=int(os.environ.get("LUMA_MAX_BODY_BYTES", "65536")))
    return app


app = create_assistant_app()
