"""Streamlit operations workspace for the multi-domain Luma assistant pilot."""
from __future__ import annotations

import html
import json
import os
from urllib.parse import urlencode

import streamlit as st

from apps.assistant.staff_client import AssistantClient, WorkspaceError
from apps.dashboard.lineage_view import render_lineage
from intent_mlops.assistant.catalog import CAPABILITIES, DOMAINS

STATUS = {
    "OPEN": "Đã tiếp nhận",
    "IN_PROGRESS": "Đang xử lý",
    "WAITING_CUSTOMER": "Cần bổ sung",
    "RESOLVED": "Đã giải quyết",
    "CLOSED": "Đã đóng",
    "DONE": "Hoàn tất",
    "ACTIVE": "Đang hiệu lực",
    "CONFIRMED": "Đã xác nhận",
    "PENDING": "Chờ duyệt",
    "CANCELLED": "Đã hủy",
}

STATUS_TONE = {
    "DONE": "done",
    "RESOLVED": "done",
    "CONFIRMED": "done",
    "ACTIVE": "done",
    "IN_PROGRESS": "progress",
    "PENDING": "progress",
    "WAITING_CUSTOMER": "waiting",
    "OPEN": "open",
    "CLOSED": "muted",
    "CANCELLED": "muted",
}

TICKET_INTENT_LABELS = {
    "report_lost_card": "Báo mất thẻ / khóa thẻ",
    "damaged_card": "Thẻ hỏng / yêu cầu đổi thẻ",
    "card_declined": "Giao dịch bị từ chối",
    "oos": "Ngoài phạm vi hỗ trợ (OOD)",
}

ACTION_LABELS = {
    "CREATED": "Tạo hồ sơ",
    "EXECUTED": "Thực thi tự động",
    "COMPLETED": "Hoàn tất",
    "CANCELLED": "Đã hủy",
    "CLAIMED": "Nhân viên tiếp nhận",
    "STATUS_UPDATED": "Cập nhật trạng thái",
    "FEEDBACK_PROPOSED": "Đề xuất điều chỉnh nhãn",
    "CLASSIFICATION_CORRECTED": "Đề xuất điều chỉnh phân loại",
}

FIELD_LABELS = {
    "message": "Phản hồi trợ lý",
    "expression": "Biểu thức",
    "result": "Kết quả",
    "value": "Giá trị",
    "title": "Nội dung",
    "note": "Ghi chú",
    "when": "Thời gian",
    "time": "Thời điểm",
    "date": "Ngày",
    "origin": "Điểm đi",
    "destination": "Điểm đến",
    "distance": "Khoảng cách",
    "unit": "Đơn vị",
    "from_unit": "Đơn vị gốc",
    "to_unit": "Đơn vị đích",
    "amount": "Số tiền",
    "currency": "Tiền tệ",
    "balance": "Số dư",
    "flight_number": "Chuyến bay",
    "party_size": "Số khách",
    "restaurant": "Nhà hàng",
    "items": "Danh sách",
    "summary": "Tóm tắt",
    "status": "Trạng thái",
}

ROUTING_META = {
    "SUPPORTED": ("Hỗ trợ tự động", "done"),
    "REJECTED": ("Từ chối (OOD)", "waiting"),
    "UNSUPPORTED": ("Ngoài danh mục", "progress"),
    "USER_SELECTION": ("Tự chọn luồng", "open"),
}

OP_SECTION_LABELS = {
    "inference": "Suy luận mô hình (Inference)",
    "database": "Cơ sở dữ liệu (Database)",
    "review": "Hàng đợi duyệt nhãn (Review)",
    "http": "Lưu lượng & trạng thái HTTP",
    "latency_ms": "Phân vị độ trễ xử lý (ms)",
    "definitions": "Định nghĩa chỉ số vận hành",
}

STYLE_CSS = """
<style>
:root {
  --luma-paper: #f7f8f4;
  --luma-white: #ffffff;
  --luma-ink: #243b34;
  --luma-muted: #6c7b72;
  --luma-line: #e4e9df;
  --luma-green: #286d57;
  --luma-green-dark: #1f5846;
  --luma-mint: #ecf3e9;
  --luma-lime: #e4f2c7;
}
[data-testid="stAppViewContainer"] {
  background-color: var(--luma-paper);
  color: var(--luma-ink);
}
[data-testid="stHeader"] {
  background: transparent;
}
[data-testid="stAppDeployButton"],
[data-testid="stDecoration"] { display: none !important; }
footer { visibility: hidden; }
.block-container {
  padding-top: 2.4rem !important;
  padding-bottom: 2.5rem !important;
  max-width: 1380px !important;
}
[data-testid="stSidebar"] {
  background-color: var(--luma-white);
  border-right: 1px solid var(--luma-line);
}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
  padding-top: 1.25rem;
}
[data-testid="stSidebar"] .stRadio > label {
  font-size: 11px !important;
  text-transform: uppercase;
  letter-spacing: 1.4px;
  color: var(--luma-muted) !important;
  font-weight: 700 !important;
  margin-bottom: 6px;
}
[data-testid="stSidebar"] .stRadio [role="radiogroup"] {
  gap: 6px;
}
[data-testid="stSidebar"] .stRadio [role="radiogroup"] label {
  padding: 9px 12px;
  border-radius: 10px;
  border: 1px solid transparent;
  transition: background 0.15s ease, border-color 0.15s ease;
}
[data-testid="stSidebar"] .stRadio [role="radiogroup"] label:hover {
  background: #f4f7f1;
}
[data-testid="stSidebar"] .stRadio [role="radiogroup"] label:has(input:checked) {
  background: var(--luma-mint);
  border-color: #cfe1cf;
}
[data-testid="stForm"] {
  background: var(--luma-white);
  border: 1px solid var(--luma-line);
  border-radius: 16px;
  padding: 1.2rem 1.3rem;
  box-shadow: 0 1px 3px rgba(24, 56, 53, 0.04);
}
[data-testid="stExpander"] {
  background: var(--luma-white);
  border: 1px solid var(--luma-line) !important;
  border-radius: 14px !important;
  box-shadow: 0 1px 2px rgba(24, 56, 53, 0.03);
  overflow: hidden;
}
[data-testid="stMetric"] {
  background: var(--luma-white);
  border: 1px solid var(--luma-line);
  border-radius: 14px;
  padding: 14px 18px;
  box-shadow: 0 1px 2px rgba(24, 56, 53, 0.03);
}
[data-testid="stBaseButton-primary"],
[data-testid="stBaseButton-primaryFormSubmit"],
[data-testid="stFormSubmitButton"] button[kind="primary"],
[data-testid="stFormSubmitButton"] button[kind="primaryFormSubmit"] {
  background-color: var(--luma-green) !important;
  border-color: var(--luma-green) !important;
  color: #ffffff !important;
  border-radius: 10px !important;
  font-weight: 600 !important;
}
[data-testid="stBaseButton-primary"]:hover,
[data-testid="stBaseButton-primaryFormSubmit"]:hover,
[data-testid="stFormSubmitButton"] button[kind="primary"]:hover,
[data-testid="stFormSubmitButton"] button[kind="primaryFormSubmit"]:hover {
  background-color: var(--luma-green-dark) !important;
  border-color: var(--luma-green-dark) !important;
}
[data-testid="stBaseButton-secondary"],
[data-testid="stLinkButton"] a {
  border-radius: 10px !important;
  border-color: #d6dfd2 !important;
}
[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea,
[data-testid="stSelectbox"] > div > div,
[data-testid="stMultiSelect"] > div > div {
  border-radius: 10px !important;
  background-color: var(--luma-white) !important;
}

.luma-brand {
  display: flex;
  align-items: center;
  gap: 10px;
  margin-bottom: 16px;
}
.luma-brand-mark {
  width: 34px;
  height: 34px;
  border-radius: 11px;
  background: var(--luma-green);
  color: var(--luma-lime);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-size: 17px;
  font-weight: 700;
  flex-shrink: 0;
}
.luma-brand-title {
  font-size: 21px;
  font-weight: 750;
  letter-spacing: -0.6px;
  color: var(--luma-ink);
  line-height: 1.1;
}
.luma-brand-sub {
  font-size: 11px;
  color: var(--luma-muted);
  font-weight: 600;
}
.luma-user-card {
  display: flex;
  align-items: center;
  gap: 11px;
  background: #f5f8f2;
  border: 1px solid var(--luma-line);
  border-radius: 13px;
  padding: 11px 12px;
  margin-bottom: 18px;
}
.luma-avatar {
  width: 36px;
  height: 36px;
  border-radius: 50%;
  background: #e5dec9;
  color: #2c433a;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-size: 13px;
  font-weight: 750;
  flex-shrink: 0;
}
.luma-user-name {
  font-size: 13.5px;
  font-weight: 700;
  color: var(--luma-ink);
  line-height: 1.25;
}
.luma-user-role {
  display: inline-block;
  margin-top: 3px;
  font-size: 10.5px;
  font-weight: 650;
  color: var(--luma-green);
  background: var(--luma-mint);
  border: 1px solid #cce0cf;
  border-radius: 999px;
  padding: 1px 8px;
}
.luma-side-note {
  margin-top: 10px;
  padding: 10px 12px;
  border-radius: 11px;
  background: #f6f8f3;
  border: 1px dashed #d7e0d2;
  font-size: 11.5px;
  color: var(--luma-muted);
  line-height: 1.45;
}
.luma-topbar {
  display: flex;
  justify-content: space-between;
  align-items: flex-end;
  gap: 16px;
  padding-bottom: 14px;
  margin-bottom: 16px;
  border-bottom: 1px solid var(--luma-line);
  flex-wrap: wrap;
}
.luma-eyebrow {
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 1.6px;
  color: var(--luma-muted);
  font-weight: 700;
  margin-bottom: 4px;
}
.luma-page-title {
  font-size: 27px;
  font-weight: 750;
  letter-spacing: -0.7px;
  color: var(--luma-ink);
  margin: 0;
  line-height: 1.2;
}
.luma-page-sub {
  font-size: 13px;
  color: var(--luma-muted);
  margin-top: 4px;
}
.luma-context-pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  background: var(--luma-white);
  border: 1px solid var(--luma-line);
  border-radius: 999px;
  padding: 6px 14px;
  font-size: 12px;
  font-weight: 600;
  color: var(--luma-ink);
  white-space: nowrap;
}
.luma-kpi-strip {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 12px;
  margin: 8px 0 14px;
}
.luma-kpi {
  background: var(--luma-white);
  border: 1px solid var(--luma-line);
  border-radius: 14px;
  padding: 12px 15px;
  box-shadow: 0 1px 2px rgba(24, 56, 53, 0.03);
}
.luma-kpi-label {
  font-size: 11px;
  font-weight: 650;
  color: var(--luma-muted);
  text-transform: uppercase;
  letter-spacing: 0.7px;
}
.luma-kpi-value {
  font-size: 22px;
  font-weight: 750;
  color: var(--luma-ink);
  line-height: 1.25;
  margin-top: 4px;
}
.luma-kpi-sub {
  font-size: 11.5px;
  color: var(--luma-muted);
  margin-top: 2px;
}
.luma-card {
  background: var(--luma-white);
  border: 1px solid var(--luma-line);
  border-radius: 16px;
  padding: 20px 22px;
  margin-bottom: 14px;
  box-shadow: 0 1px 3px rgba(24, 56, 53, 0.04);
}
.luma-card-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 10px;
}
.luma-badges {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 7px;
}
.luma-code {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 12px;
  font-weight: 650;
  background: #f1f5ee;
  color: #2c4a3e;
  border: 1px solid #dbe4d6;
  border-radius: 8px;
  padding: 2px 9px;
}
.luma-domain-tag {
  font-size: 11.5px;
  font-weight: 600;
  background: #f6f8f4;
  color: #55665c;
  border: 1px solid var(--luma-line);
  border-radius: 999px;
  padding: 2px 10px;
}
.luma-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 11.5px;
  font-weight: 650;
  border-radius: 999px;
  padding: 3px 10px;
}
.luma-pill::before {
  content: "";
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: currentColor;
}
.luma-pill.done { background: #e8f5ee; color: #1f6a4b; border: 1px solid #c3e2d1; }
.luma-pill.progress { background: #fdf4e3; color: #9c6216; border: 1px solid #f0dbb1; }
.luma-pill.waiting { background: #fdf0ea; color: #a74e2a; border: 1px solid #efc9b8; }
.luma-pill.open { background: #eaf3f8; color: #205c7a; border: 1px solid #c4deec; }
.luma-pill.muted { background: #f1f3f1; color: #5b6660; border: 1px solid #dcdfd9; }
.luma-time {
  font-size: 12px;
  color: var(--luma-muted);
}
.luma-record-title {
  font-size: 22px;
  font-weight: 750;
  letter-spacing: -0.4px;
  color: var(--luma-ink);
  margin: 4px 0 6px;
}
.luma-meta-row {
  display: flex;
  flex-wrap: wrap;
  gap: 14px;
  font-size: 12.5px;
  color: var(--luma-muted);
  margin-bottom: 14px;
}
.luma-meta-row strong { color: var(--luma-ink); }
.luma-quote {
  background: #f7f9f4;
  border: 1px solid var(--luma-line);
  border-left: 3.5px solid var(--luma-green);
  border-radius: 10px;
  padding: 12px 14px;
  margin-bottom: 14px;
}
.luma-quote-label {
  font-size: 10.5px;
  text-transform: uppercase;
  letter-spacing: 1px;
  color: var(--luma-muted);
  font-weight: 700;
  margin-bottom: 4px;
}
.luma-quote-text {
  font-size: 14.5px;
  color: var(--luma-ink);
  line-height: 1.5;
  font-weight: 500;
}
.luma-result-box {
  background: #eef6ef;
  border: 1px solid #cfe3d2;
  border-radius: 12px;
  padding: 12px 15px;
  margin-bottom: 12px;
}
.luma-result-label {
  font-size: 10.5px;
  text-transform: uppercase;
  letter-spacing: 1px;
  color: var(--luma-green);
  font-weight: 750;
  margin-bottom: 4px;
}
.luma-result-msg {
  font-size: 14px;
  color: #1c3a2f;
  line-height: 1.5;
}
.luma-section-label {
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 1px;
  color: var(--luma-muted);
  font-weight: 700;
  margin: 10px 0 8px;
}
.luma-kv-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 9px;
}
.luma-kv-item {
  background: #fafbf8;
  border: 1px solid var(--luma-line);
  border-radius: 10px;
  padding: 9px 12px;
}
.luma-kv-k {
  font-size: 11px;
  color: var(--luma-muted);
  font-weight: 600;
}
.luma-kv-v {
  font-size: 13px;
  color: var(--luma-ink);
  font-weight: 600;
  margin-top: 2px;
  word-break: break-word;
}
.luma-pred-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 10px;
  margin-bottom: 14px;
}
.luma-pred-tile {
  background: var(--luma-white);
  border: 1px solid var(--luma-line);
  border-radius: 13px;
  padding: 11px 13px;
  box-shadow: 0 1px 2px rgba(24, 56, 53, 0.03);
}
.luma-pred-k {
  font-size: 10.5px;
  text-transform: uppercase;
  letter-spacing: 0.7px;
  color: var(--luma-muted);
  font-weight: 700;
}
.luma-pred-v {
  font-size: 13.5px;
  font-weight: 700;
  color: var(--luma-ink);
  margin-top: 4px;
  word-break: break-word;
}
.luma-pred-sub {
  font-size: 11px;
  color: var(--luma-muted);
  margin-top: 2px;
}
.luma-timeline {
  position: relative;
  padding-left: 18px;
  border-left: 2px solid #dce6d8;
  margin: 6px 0 4px 6px;
}
.luma-tl-item {
  position: relative;
  padding: 0 0 13px 6px;
}
.luma-tl-item:last-child { padding-bottom: 2px; }
.luma-tl-item::before {
  content: "";
  position: absolute;
  left: -25px;
  top: 4px;
  width: 12px;
  height: 12px;
  box-sizing: border-box;
  border-radius: 50%;
  background: var(--luma-green);
  border: 2.5px solid #ffffff;
  box-shadow: 0 0 0 1px #b9d2c2;
}
.luma-tl-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 10px;
  flex-wrap: wrap;
}
.luma-tl-action {
  font-size: 13px;
  font-weight: 650;
  color: var(--luma-ink);
}
.luma-tl-time {
  font-size: 11.5px;
  color: var(--luma-muted);
}
.luma-tl-note {
  font-size: 12.5px;
  color: #53635a;
  margin-top: 3px;
}
.luma-form-head {
  margin-bottom: 10px;
}
.luma-form-title {
  font-size: 16px;
  font-weight: 750;
  color: var(--luma-ink);
  margin: 0;
}
.luma-form-sub {
  font-size: 12px;
  color: var(--luma-muted);
  margin-top: 3px;
  line-height: 1.45;
}
.luma-current-intent {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  background: #f3f7f1;
  border: 1px solid #d7e3d4;
  border-radius: 8px;
  padding: 5px 10px;
  font-size: 12px;
  color: var(--luma-ink);
  margin: 8px 0 4px;
}
.luma-fb-item {
  background: #fafbf8;
  border: 1px solid var(--luma-line);
  border-radius: 11px;
  padding: 10px 12px;
  margin-top: 8px;
}
.luma-fb-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  font-size: 12px;
}
.luma-fb-reason {
  font-size: 12.5px;
  color: #4c5d54;
  margin-top: 4px;
}
.luma-auth-wrap {
  max-width: 480px;
  margin: 3.5rem auto 1rem;
  background: var(--luma-white);
  border: 1px solid var(--luma-line);
  border-radius: 20px;
  padding: 28px 30px;
  box-shadow: 0 6px 24px rgba(24, 56, 53, 0.05);
}
@media (max-width: 960px) {
  .luma-kpi-strip, .luma-pred-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .luma-kv-grid { grid-template-columns: 1fr; }
}
</style>
"""

st.set_page_config(page_title="Luma · Vận hành", page_icon="✦", layout="wide")
st.markdown(STYLE_CSS, unsafe_allow_html=True)

browser_session = st.context.cookies.get("__Host-luma_session") if os.environ.get("LUMA_STAFF_OIDC") == "1" else None
client = AssistantClient(
    os.environ.get("ASSISTANT_API_URL", "http://127.0.0.1:8002"),
    st.session_state.get("assistant_token"),
    session_cookie=browser_session,
    public_origin=os.environ.get("LUMA_PUBLIC_ORIGIN"),
)


def esc(value) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def fmt_time(value: str | None) -> str:
    if not value:
        return "—"
    cleaned = str(value).replace("T", " ")
    if "." in cleaned:
        head, tail = cleaned.split(".", 1)
        suffix = " UTC" if ("+00:00" in tail or tail.endswith("Z")) else ""
        return head + suffix
    if cleaned.endswith("+00:00"):
        return cleaned[:-6] + " UTC"
    if cleaned.endswith("Z"):
        return cleaned[:-1] + " UTC"
    return cleaned


def initials(name: str) -> str:
    parts = [part[0].upper() for part in str(name).split() if part]
    return "".join(parts[:2]) or "NV"


def status_pill(code: str) -> str:
    label = STATUS.get(code, code)
    tone = STATUS_TONE.get(code, "muted")
    return f"<span class='luma-pill {tone}'>{esc(label)}</span>"


def intent_display(intent_key: str) -> str:
    if intent_key in CAPABILITIES:
        return f"{intent_key} — {CAPABILITIES[intent_key][1]}"
    if intent_key in TICKET_INTENT_LABELS:
        return f"{intent_key} — {TICKET_INTENT_LABELS[intent_key]}"
    return intent_key


def format_kv_value(val) -> str:
    if val is None or val == "":
        return "—"
    if isinstance(val, bool):
        return "Có" if val else "Không"
    if isinstance(val, list):
        if not val:
            return "Trống"
        if all(not isinstance(x, (dict, list)) for x in val):
            return ", ".join(str(x) for x in val)
        return json.dumps(val, ensure_ascii=False)
    if isinstance(val, dict):
        return json.dumps(val, ensure_ascii=False)
    return str(val)


def field_label(key: str) -> str:
    return FIELD_LABELS.get(key, key.replace("_", " ").capitalize())


def render_kv_section(title: str, data: dict) -> str:
    if not isinstance(data, dict) or not data:
        return ""
    items = []
    for key, val in data.items():
        items.append(
            f"<div class='luma-kv-item'>"
            f"<div class='luma-kv-k'>{esc(field_label(key))}</div>"
            f"<div class='luma-kv-v'>{esc(format_kv_value(val))}</div>"
            f"</div>"
        )
    return (
        f"<div class='luma-section-label'>{esc(title)}</div>"
        f"<div class='luma-kv-grid'>{''.join(items)}</div>"
    )


def render_detail_card(item: dict, *, tickets: bool) -> None:
    domain_key = item.get("domain") or ("credit_cards" if tickets else None)
    domain_title = DOMAINS.get(domain_key, domain_key or "Đa dịch vụ")
    owner = item.get("owner_name") or item.get("customer_name") or "Khách hàng"
    meta_parts = [f"<span>Khách hàng: <strong>{esc(owner)}</strong></span>"]
    if tickets:
        assignee = item.get("assignee_name") or "Chưa phân công"
        meta_parts.append(f"<span>Phụ trách: <strong>{esc(assignee)}</strong></span>")
        if item.get("department"):
            meta_parts.append(f"<span>Bộ phận: <strong>{esc(item['department'])}</strong></span>")
        if item.get("card"):
            card = item["card"]
            card_str = f"{card.get('nickname', '')} •••• {card.get('last4', '')}".strip()
            meta_parts.append(f"<span>Thẻ: <strong>{esc(card_str)}</strong></span>")
    else:
        meta_parts.append(f"<span>Chức năng: <strong>{esc(item.get('kind', '—'))}</strong></span>")
        meta_parts.append(f"<span>Phiên bản: <strong>v{esc(item.get('version', 1))}</strong></span>")

    body_blocks = [
        (
            "<div class='luma-quote'>"
            "<div class='luma-quote-label'>Yêu cầu gốc từ khách hàng</div>"
            f"<div class='luma-quote-text'>{esc(item.get('text') or '—')}</div>"
            "</div>"
        )
    ]
    if tickets:
        note_text = item.get("note") or "Không có ghi chú bổ sung từ khách hàng."
        body_blocks.append(
            f"<div class='luma-section-label'>Ghi chú hỗ trợ</div>"
            f"<div class='luma-kv-item'><div class='luma-kv-v' style='font-weight:500;'>{esc(note_text)}</div></div>"
        )
    else:
        res = item.get("result") or {}
        params = item.get("parameters") or {}
        if isinstance(res, dict) and res.get("message"):
            body_blocks.append(
                f"<div class='luma-result-box'>"
                f"<div class='luma-result-label'>Phản hồi trả về cho người dùng</div>"
                f"<div class='luma-result-msg'>{esc(res['message'])}</div>"
                f"</div>"
            )
            extra_res = {k: v for k, v in res.items() if k != "message"}
        elif isinstance(res, dict):
            extra_res = res
        else:
            extra_res = {"result": res}
        if extra_res:
            body_blocks.append(render_kv_section("Dữ liệu kết quả", extra_res))
        if params:
            body_blocks.append(render_kv_section("Tham số đầu vào", params))
        else:
            body_blocks.append(
                "<div style='font-size:12px;color:#7a877f;margin-top:6px;'>Không có tham số bổ sung.</div>"
            )

    card_html = (
        f"<div class='luma-card'>"
        f"<div class='luma-card-top'>"
        f"<div class='luma-badges'>"
        f"<span class='luma-code'>{esc(item['id'])}</span>"
        f"<span class='luma-domain-tag'>{esc(domain_title)}</span>"
        f"{status_pill(item['status'])}"
        f"</div>"
        f"<span class='luma-time'>{esc(fmt_time(item.get('created_at')))}</span>"
        f"</div>"
        f"<div class='luma-record-title'>{esc(item['title'])}</div>"
        f"<div class='luma-meta-row'>{''.join(meta_parts)}</div>"
        f"{''.join(body_blocks)}"
        f"</div>"
    )
    st.markdown(card_html, unsafe_allow_html=True)


def render_prediction_strip(item: dict) -> None:
    pred_event = item.get("prediction") or {}
    pred = pred_event.get("prediction") if isinstance(pred_event, dict) else None
    routing = item.get("routing") or {}
    routing_kind = routing.get("kind") or "—"
    route_label, _ = ROUTING_META.get(routing_kind, (routing_kind, "muted"))

    if isinstance(pred, dict) and pred.get("predicted_intent"):
        intent_key = pred["predicted_intent"]
        intent_sub = CAPABILITIES[intent_key][1] if intent_key in CAPABILITIES else TICKET_INTENT_LABELS.get(intent_key, "Nhãn 117-intent")
        conf = pred.get("confidence")
        conf_str = f"{float(conf) * 100:.1f}%" if isinstance(conf, (int, float)) else "—"
        is_ood = bool(pred_event.get("is_ood"))
        ood_sub = "Cảnh báo ngoài phạm vi (OOD)" if is_ood else "Trong phạm vi (ID)"
        model_ver = str(pred.get("model_version") or "—")
        short_ver = model_ver if len(model_ver) <= 22 else model_ver[:19] + "…"
        latency = pred.get("latency_ms")
        model_sub = f"Độ trễ: {float(latency):.0f} ms" if isinstance(latency, (int, float)) and latency > 0 else "Model tham chiếu"
    else:
        intent_key = "Chọn thủ công"
        intent_sub = "Không qua suy luận"
        conf_str = "—"
        ood_sub = "Người dùng chọn trực tiếp"
        model_ver = "Không áp dụng"
        short_ver = "Không áp dụng"
        model_sub = "Luồng tự chọn"

    strip_html = (
        f"<div class='luma-pred-grid'>"
        f"<div class='luma-pred-tile'>"
        f"<div class='luma-pred-k'>Intent dự đoán</div>"
        f"<div class='luma-pred-v'>{esc(intent_key)}</div>"
        f"<div class='luma-pred-sub'>{esc(intent_sub)}</div>"
        f"</div>"
        f"<div class='luma-pred-tile'>"
        f"<div class='luma-pred-k'>Độ tin cậy</div>"
        f"<div class='luma-pred-v'>{esc(conf_str)}</div>"
        f"<div class='luma-pred-sub'>{esc(ood_sub)}</div>"
        f"</div>"
        f"<div class='luma-pred-tile'>"
        f"<div class='luma-pred-k'>Định tuyến</div>"
        f"<div class='luma-pred-v'>{esc(route_label)}</div>"
        f"<div class='luma-pred-sub'>{esc(routing_kind)}</div>"
        f"</div>"
        f"<div class='luma-pred-tile' title='{esc(model_ver)}'>"
        f"<div class='luma-pred-k'>Phiên bản model</div>"
        f"<div class='luma-pred-v'>{esc(short_ver)}</div>"
        f"<div class='luma-pred-sub'>{esc(model_sub)}</div>"
        f"</div>"
        f"</div>"
    )
    st.markdown(strip_html, unsafe_allow_html=True)


def timeline(item: dict) -> None:
    history = item.get("history") or []
    with st.expander(f"Lịch sử xử lý ({len(history)})", expanded=True):
        if not history:
            st.caption("Chưa có sự kiện xử lý nào được ghi nhận.")
            return
        rows = []
        for event in history:
            action_code = event.get("action", "")
            action_label = ACTION_LABELS.get(action_code, action_code)
            actor_name = event.get("actor_name")
            who = f" · {actor_name}" if actor_name else ""
            note_html = f"<div class='luma-tl-note'>{esc(event['note'])}</div>" if event.get("note") else ""
            rows.append(
                f"<div class='luma-tl-item'>"
                f"<div class='luma-tl-head'>"
                f"<span class='luma-tl-action'>{esc(action_label)}{esc(who)}</span>"
                f"<span class='luma-tl-time'>{esc(fmt_time(event.get('created_at')))}</span>"
                f"</div>"
                f"{note_html}"
                f"</div>"
            )
        st.markdown(f"<div class='luma-timeline'>{''.join(rows)}</div>", unsafe_allow_html=True)


def model_trace(item: dict) -> None:
    with st.expander("Đề xuất → duyệt → snapshot → candidate → triển khai"):
        st.caption("Kết quả ban đầu được giữ nguyên. Đề xuất nhãn không tự hoàn tất review hoặc huấn luyện model.")
        lineage = item.get("lineage", {})
        st.caption("Chỉ hiển thị snapshot đã được ghi nhận; duyệt nhãn chưa có nghĩa mẫu đã được dùng để train.")
        render_lineage(lineage)
        if st.toggle("Xem dữ liệu JSON kỹ thuật (prediction, routing, feedback)", value=False, key=f"raw_json_{item['id']}"):
            st.json({
                "prediction": item.get("prediction"),
                "routing": item.get("routing"),
                "feedback": item.get("feedback", []),
            })


def render_sidebar(actor: dict) -> str:
    role_text = "Vận hành hệ thống · OPERATOR" if actor["role"] == "OPERATOR" else "Nhân viên hỗ trợ · AGENT"
    st.sidebar.markdown(
        "<div class='luma-brand'>"
        "<div class='luma-brand-mark'>✦</div>"
        "<div><div class='luma-brand-title'>Luma</div>"
        "<div class='luma-brand-sub'>Không gian vận hành</div></div>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.sidebar.markdown(
        f"<div class='luma-user-card'>"
        f"<div class='luma-avatar'>{esc(initials(actor['display_name']))}</div>"
        f"<div><div class='luma-user-name'>{esc(actor['display_name'])}</div>"
        f"<span class='luma-user-role'>{esc(role_text)}</span></div>"
        f"</div>",
        unsafe_allow_html=True,
    )
    options = (
        ["Chỉ số vận hành"]
        if actor["role"] == "OPERATOR"
        else ["Hoạt động đa dịch vụ", "Hồ sơ hỗ trợ", "Danh mục chức năng"]
    )
    page = st.sidebar.radio("Khu vực", options)
    st.sidebar.divider()
    if st.sidebar.button("Làm mới dữ liệu", width="stretch"):
        st.rerun()
    if client.session_cookie:
        st.sidebar.link_button("Đăng xuất", "/auth/logout", width="stretch")
    elif st.sidebar.button("Đăng xuất", width="stretch"):
        client.request("POST", "/assistant/api/logout", {})
        del st.session_state.assistant_token
        st.rerun()

    dashboard_url = os.environ.get("INTENT_MLOPS_DASHBOARD_URL", "http://127.0.0.1:8501")
    public_origin = (os.environ.get("LUMA_PUBLIC_ORIGIN") or "").rstrip("/")
    blocked_public_dashboard = bool(
        public_origin and dashboard_url.rstrip("/").startswith(public_origin + "/dashboard")
    )
    if blocked_public_dashboard:
        st.sidebar.markdown(
            "<div class='luma-side-note'>"
            "<strong>Dashboard model &amp; review</strong> chạy tách biệt ở mạng nội bộ và không công bố trên tên miền công khai."
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        st.sidebar.link_button("Dashboard model & review", dashboard_url, width="stretch")
    return page


def render_page_header(title: str, subtitle: str, badge: str, container=None) -> None:
    target = container if container is not None else st
    target.markdown(
        f"<div class='luma-topbar'>"
        f"<div>"
        f"<div class='luma-eyebrow'>Luma · Không gian vận hành</div>"
        f"<div class='luma-page-title'>{esc(title)}</div>"
        f"<div class='luma-page-sub'>{esc(subtitle)}</div>"
        f"</div>"
        f"<div class='luma-context-pill'>{esc(badge)}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_login() -> None:
    meta = client.request("GET", "/assistant/api/meta")
    st.markdown(
        "<div class='luma-auth-wrap'>"
        "<div class='luma-brand'>"
        "<div class='luma-brand-mark'>✦</div>"
        "<div><div class='luma-brand-title'>Luma · Vận hành</div>"
        "<div class='luma-brand-sub'>Theo dõi công việc, hỗ trợ và đề xuất nhãn review</div></div>"
        "</div>",
        unsafe_allow_html=True,
    )
    if meta.get("auth_mode") == "oidc":
        st.info("Đăng nhập bằng tài khoản đã được cấp quyền nhân viên (AGENT / OPERATOR) sử dụng Luma.")
        st.link_button("Đăng nhập", "/auth/login", type="primary", width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)
        return
    if meta.get("auth_mode") == "gateway":
        st.info("Đăng nhập qua gateway đã được cấu hình. Workspace dùng token do gateway cấp.")
        token = st.text_input("Access token", type="password")
        if st.button("Kết nối", type="primary", width="stretch") and token:
            st.session_state.assistant_token = token
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)
        return
    profiles = client.request("GET", "/assistant/api/demo/profiles")
    agents = {
        p["id"]: p["display_name"]
        for p in sorted(profiles, key=lambda p: p["role"] != "AGENT")
        if p["role"] in {"AGENT", "OPERATOR"}
    }
    st.info("Chọn tài khoản nhân viên thử nghiệm (chỉ dùng trong môi trường local).")
    profile = st.selectbox("Nhân viên", list(agents), format_func=agents.get)
    if st.button("Vào không gian vận hành", type="primary", width="stretch"):
        login = client.request("POST", "/assistant/api/demo/login", {"profile_id": profile})
        st.session_state.assistant_token = login["access_token"]
        st.session_state.assistant_actor = login["user"]
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)


def render_operations_page() -> None:
    report = client.request("GET", "/assistant/api/operations")
    metrics = report["metrics"]
    readiness = report.get("readiness") or {}
    ready_ok = readiness.get("status") == "ready"
    inf_status = (readiness.get("inference") or {}).get("status", "unknown")
    badge_text = "Hệ thống sẵn sàng" if ready_ok else "Cần kiểm tra readiness"
    render_page_header(
        "Chỉ số vận hành",
        "Nghiệp vụ và review tính từ DB; chỉ số HTTP và SQL đo từ lúc tiến trình khởi động.",
        badge_text,
    )
    pill_cls = "done" if ready_ok else "waiting"
    pill_lbl = "READY" if ready_ok else str(readiness.get("status", "UNKNOWN")).upper()
    st.markdown(
        f"<div class='luma-card' style='padding:16px 20px;'>"
        f"<div class='luma-card-top' style='margin-bottom:0;'>"
        f"<div class='luma-badges'>"
        f"<span class='luma-pill {pill_cls}'>{esc(pill_lbl)}</span>"
        f"<span class='luma-domain-tag'>Inference: {esc(inf_status)}</span>"
        f"<span class='luma-domain-tag'>Chế độ thủ công: {esc('Bật' if readiness.get('manual') else 'Tắt')}</span>"
        f"</div>"
        f"<span class='luma-time'>Tổng hợp quyền OPERATOR (không hiển thị danh sách khách hàng)</span>"
        f"</div></div>",
        unsafe_allow_html=True,
    )
    left, right = st.columns(2)
    left.metric("Review đang chờ", metrics["review"]["pending"])
    right.metric("Review trong 24 giờ", metrics["review"]["reviewed_last_24h"])
    st.markdown("<div class='luma-section-label'>Tổng hợp nghiệp vụ theo luồng</div>", unsafe_allow_html=True)
    st.dataframe(metrics["business"], hide_index=True, width="stretch")
    with st.expander("Chi tiết kiểm tra sẵn sàng (Readiness)"):
        st.json(readiness)
    for key in ("inference", "database", "review", "http", "latency_ms", "definitions"):
        with st.expander(OP_SECTION_LABELS.get(key, key)):
            st.json(metrics[key])


def render_catalog_page() -> None:
    meta = client.request("GET", "/assistant/api/meta")
    domains = meta["catalog"]["domains"]
    enabled_total = sum(len(domain["capabilities"]) for domain in domains)
    ref_count = meta["catalog"].get("model_reference_label_count", 117)
    render_page_header(
        "Danh mục chức năng",
        f"Backend: {meta['model_backend']} · Phiên bản ánh xạ: {meta['routing_version']} · Champion tham chiếu: {ref_count} intent",
        f"{enabled_total} chức năng đang bật / {len(domains)} lĩnh vực",
    )
    for domain in domains:
        caps = domain["capabilities"]
        with st.expander(f"{domain['title']} · {len(caps)} chức năng"):
            if caps:
                rows = [
                    {
                        "Intent": c["intent"],
                        "Chức năng": c["title"],
                        "Xác nhận trước khi ghi": "Có" if c.get("requires_confirmation") else "Không",
                    }
                    for c in caps
                ]
                st.dataframe(rows, hide_index=True, width="stretch")
            else:
                st.info("Chức năng sản phẩm trong lĩnh vực này chưa được kích hoạt.")


def render_feedback_history(item: dict) -> None:
    feedbacks = item.get("feedback") or []
    if not feedbacks:
        return
    blocks = []
    for fb in feedbacks:
        to_label = fb.get("proposed_intent") or fb.get("to_label") or fb.get("intent") or "—"
        reason = fb.get("reason") or "—"
        created = fmt_time(fb.get("created_at"))
        blocks.append(
            f"<div class='luma-fb-item'>"
            f"<div class='luma-fb-top'>"
            f"<span class='luma-code'>{esc(to_label)}</span>"
            f"<span class='luma-time'>{esc(created)}</span>"
            f"</div>"
            f"<div class='luma-fb-reason'>{esc(reason)}</div>"
            f"</div>"
        )
    st.markdown(
        f"<div class='luma-card' style='padding:16px 18px;margin-top:12px;'>"
        f"<div class='luma-form-title' style='font-size:14.5px;'>Đề xuất nhãn đã gửi ({len(feedbacks)})</div>"
        f"{''.join(blocks)}"
        f"</div>",
        unsafe_allow_html=True,
    )


def run() -> None:
    if not client.token and not client.session_cookie:
        render_login()
        return

    session = client.request("GET", "/assistant/api/me")
    actor = session["user"]
    client.csrf = session["csrf_token"]
    if actor["role"] not in {"AGENT", "OPERATOR"}:
        st.error("Tài khoản này không có quyền vận hành.")
        return

    page = render_sidebar(actor)

    if "assistant_notice" in st.session_state:
        st.success(st.session_state.pop("assistant_notice"))

    if page == "Chỉ số vận hành":
        render_operations_page()
        return

    if page == "Danh mục chức năng":
        render_catalog_page()
        return

    tickets = page == "Hồ sơ hỗ trợ"
    base = "/support/api/tickets" if tickets else "/assistant/api/activities"
    subtitle = (
        "Tiếp nhận, cập nhật trạng thái xử lý và gửi đề xuất điều chỉnh nhãn cho hồ sơ thẻ & hỗ trợ."
        if tickets
        else "Theo dõi các yêu cầu đa dịch vụ, kiểm tra định tuyến mô hình và gửi đề xuất nhãn để review."
    )
    header_slot = st.empty()

    c_search, c_state, c_prev, c_next = st.columns([3.2, 2.3, 1.0, 1.0], vertical_alignment="bottom")
    search = c_search.text_input(
        "Tìm theo mã hoặc nội dung",
        key=f"search_{tickets}",
        placeholder="Nhập mã hồ sơ hoặc từ khóa yêu cầu...",
    ).strip()
    states = c_state.multiselect(
        "Lọc trạng thái",
        list(STATUS)[:5] if tickets else list(STATUS)[5:],
        format_func=STATUS.get,
        key=f"states_{tickets}",
        max_selections=1,
        placeholder="Tất cả trạng thái",
    )

    filters = (base, search, tuple(states))
    if st.session_state.get("assistant_page_filters") != filters:
        st.session_state.assistant_page_filters = filters
        st.session_state.assistant_cursors = [None]
    cursors = st.session_state.assistant_cursors
    query = {"limit": 50, "q": search}
    if states:
        query["status"] = states[0]
    if cursors[-1]:
        query["cursor"] = cursors[-1]

    page_result = client.request("GET", base + "?" + urlencode(query))
    items = page_result["items"]

    if c_prev.button("Trang trước", disabled=len(cursors) == 1, width="stretch"):
        cursors.pop()
        st.rerun()
    if c_next.button("Trang tiếp theo", disabled=not page_result["next_cursor"], width="stretch"):
        cursors.append(page_result["next_cursor"])
        st.rerun()

    render_page_header(page, subtitle, f"{page_result['total']} hồ sơ · Trang {len(cursors)}", container=header_slot)

    done_count = sum(i["status"] in {"DONE", "RESOLVED", "CONFIRMED", "ACTIVE"} for i in items)
    open_count = sum(i["status"] in {"OPEN", "IN_PROGRESS", "WAITING_CUSTOMER", "PENDING"} for i in items)
    feedback_count = sum(bool(i.get("feedback")) for i in items)
    st.markdown(
        f"<div class='luma-kpi-strip'>"
        f"<div class='luma-kpi'><div class='luma-kpi-label'>Tổng hồ sơ phù hợp</div>"
        f"<div class='luma-kpi-value'>{page_result['total']}</div>"
        f"<div class='luma-kpi-sub'>Theo quyền &amp; bộ lọc hiện tại</div></div>"
        f"<div class='luma-kpi'><div class='luma-kpi-label'>Đang hiển thị</div>"
        f"<div class='luma-kpi-value'>{len(items)}</div>"
        f"<div class='luma-kpi-sub'>Trang {len(cursors)}</div></div>"
        f"<div class='luma-kpi'><div class='luma-kpi-label'>{'Đang mở / xử lý' if tickets else 'Hoàn tất / hiệu lực'}</div>"
        f"<div class='luma-kpi-value'>{open_count if tickets else done_count}</div>"
        f"<div class='luma-kpi-sub'>Trong trang hiện tại</div></div>"
        f"<div class='luma-kpi'><div class='luma-kpi-label'>Đã có đề xuất nhãn</div>"
        f"<div class='luma-kpi-value'>{feedback_count}</div>"
        f"<div class='luma-kpi-sub'>Đang nối luồng review MLOps</div></div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    if not items:
        st.info("Chưa có hồ sơ phù hợp với bộ lọc hiện tại. Người dùng có thể tạo yêu cầu mới từ giao diện khách hàng Luma.")
        return

    by_id = {i["id"]: i for i in items}
    selected = st.selectbox(
        "Chọn hồ sơ cần xem chi tiết",
        list(by_id),
        key=f"selected_{tickets}",
        format_func=lambda value: f"{value}  ·  {by_id[value]['title']}  ·  {STATUS[by_id[value]['status']]}",
    )
    item = client.request("GET", f"{base}/{selected}")

    left, right = st.columns([3.1, 1.9], gap="large")
    with left:
        render_detail_card(item, tickets=tickets)
        render_prediction_strip(item)
        timeline(item)
        model_trace(item)

    with right:
        if tickets and not item["assignee_id"]:
            st.markdown(
                "<div class='luma-card' style='padding:16px 18px;'>"
                "<div class='luma-form-title'>Hồ sơ chưa có người phụ trách</div>"
                "<div class='luma-form-sub'>Nhận xử lý để cập nhật trạng thái và gửi đề xuất điều chỉnh phân loại cho hồ sơ này.</div>"
                "</div>",
                unsafe_allow_html=True,
            )
            if st.button("Nhận xử lý", type="primary", width="stretch"):
                client.request("POST", f"{base}/{selected}/claim", {"version": item["version"]})
                st.session_state.assistant_notice = "Đã nhận hồ sơ."
                st.rerun()

        assigned = tickets and item["assignee_id"] == actor["id"]
        if assigned and item["allowed_transitions"]:
            with st.form(f"status_{selected}_{item['version']}"):
                st.markdown(
                    "<div class='luma-form-head'>"
                    "<div class='luma-form-title'>Cập nhật trạng thái xử lý</div>"
                    "<div class='luma-form-sub'>Mọi thay đổi trạng thái đều được ghi vết vào lịch sử hồ sơ.</div>"
                    "</div>",
                    unsafe_allow_html=True,
                )
                target = st.selectbox("Trạng thái tiếp theo", item["allowed_transitions"], format_func=STATUS.get)
                note = st.text_area("Ghi chú xử lý", max_chars=1000, placeholder="Nhập tóm tắt bước xử lý...")
                if st.form_submit_button("Cập nhật trạng thái", type="primary", width="stretch"):
                    if not note.strip():
                        st.error("Vui lòng nhập ghi chú xử lý.")
                    else:
                        client.request(
                            "POST",
                            f"{base}/{selected}/status",
                            {"version": item["version"], "status": target, "note": note},
                        )
                        st.session_state.assistant_notice = "Đã cập nhật trạng thái."
                        st.rerun()
        elif tickets and item["assignee_id"] and not assigned:
            st.info("Chỉ nhân viên đang phụ trách có thể thay đổi trạng thái và phân loại hồ sơ này.")

        if not tickets or assigned:
            pred = (item.get("prediction") or {}).get("prediction") if isinstance(item.get("prediction"), dict) else None
            current_intent = pred.get("predicted_intent") if isinstance(pred, dict) else None
            with st.form(f"feedback_{selected}_{item['version']}"):
                current_badge = (
                    f"<div class='luma-current-intent'>Dự đoán hiện tại: <strong>{esc(current_intent)}</strong></div>"
                    if current_intent
                    else ""
                )
                st.markdown(
                    "<div class='luma-form-head'>"
                    "<div class='luma-form-title'>Đề xuất điều chỉnh phân loại</div>"
                    "<div class='luma-form-sub'>Đề xuất sẽ đi vào hàng đợi review (không tự thay đổi kết quả đã trả cho khách hàng).</div>"
                    f"{current_badge}"
                    "</div>",
                    unsafe_allow_html=True,
                )
                options = ["report_lost_card", "damaged_card", "card_declined", "oos"] if tickets else list(CAPABILITIES)
                label = st.selectbox("Intent đề xuất", options, format_func=intent_display)
                reason = st.text_area(
                    "Lý do đề xuất",
                    max_chars=1000,
                    placeholder="Giải thích ngắn vì sao nên điều chỉnh nhãn phân loại này...",
                )
                if st.form_submit_button("Gửi để review", type="primary", width="stretch"):
                    if not reason.strip():
                        st.error("Vui lòng ghi lý do đề xuất.")
                    else:
                        payload = {"intent": label, "reason": reason}
                        if tickets:
                            payload["version"] = item["version"]
                        client.request(
                            "POST",
                            f"{base}/{selected}/{'classification' if tickets else 'feedback'}",
                            payload,
                        )
                        st.session_state.assistant_notice = (
                            "Đã ghi nhận phản hồi. Nhãn đang chờ review; hoạt động đã tạo không được chạy lại."
                        )
                        st.rerun()

        render_feedback_history(item)


try:
    run()
except WorkspaceError as error:
    st.error(str(error))
    st.caption("Dữ liệu đã nhập vẫn được giữ. Nếu hồ sơ vừa thay đổi, hãy làm mới trước khi thử lại.")
    if os.environ.get("LUMA_STAFF_OIDC") == "1":
        st.link_button("Đăng nhập lại", "/auth/login")
