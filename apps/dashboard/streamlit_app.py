"""Run with: python -m streamlit run apps/dashboard/streamlit_app.py."""
from __future__ import annotations

import hmac
import json
import os
from datetime import datetime
from urllib.parse import quote, urlencode
from uuid import uuid4
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from apps.dashboard.client import DashboardAPIError, api_url, request_api
from apps.dashboard.lineage_view import render_lineage

st.set_page_config(page_title="Intent MLOps", page_icon="◈", layout="wide")

# Hosted demos refresh on demand so an unattended tab does not poll the API.
AUTO_REFRESH = None if os.getenv("INTENT_DEMO_AUTH_REQUIRED") == "1" else 2
REFRESH_NOTICE = "làm mới thủ công" if AUTO_REFRESH is None else "tự cập nhật mỗi 2 giây"


def require_login() -> None:
    if os.getenv("INTENT_DEMO_AUTH_REQUIRED") != "1":
        return
    password = os.getenv("INTENT_DEMO_PASSWORD", "")
    if not password:
        st.error("Chưa cấu hình quyền truy cập demo.")
        st.stop()
    if st.session_state.get("demo_authenticated"):
        if st.sidebar.button("Đăng xuất"):
            st.session_state.clear()
            st.rerun()
        return
    st.title("Đăng nhập demo luận văn")
    with st.form("demo_login"):
        entered = st.text_input("Mật khẩu truy cập", type="password")
        submitted = st.form_submit_button("Đăng nhập")
    if submitted:
        if hmac.compare_digest(entered.encode(), password.encode()):
            st.session_state["demo_authenticated"] = True
            st.rerun()
        st.error("Mật khẩu không đúng.")
    st.stop()


def fetch(path: str):
    try:
        return request_api("GET", path)
    except DashboardAPIError as exc:
        st.error(str(exc))
        st.caption("Chưa có dữ liệu mới để hiển thị. Không thay bằng dữ liệu demo.")
        st.stop()


def send(path: str, payload: dict) -> bool:
    options = {}
    if path == "/predict":
        pending = st.session_state.get("pending_prediction")
        if pending is None or pending["payload"] != payload:
            pending = {"payload": payload, "key": uuid4().hex}
            st.session_state["pending_prediction"] = pending
        options["idempotency_key"] = pending["key"]
    try:
        result = request_api("POST", path, payload, **options)
    except DashboardAPIError as exc:
        st.error(str(exc))
        if path == "/predict":
            st.caption("Bấm Gửi request lại với cùng nội dung để nhận kết quả của lượt gửi này.")
        return False
    if path == "/predict":
        st.session_state.pop("pending_prediction", None)
    st.session_state["last_action"] = result
    return True


def mode_notice(state: dict) -> bool:
    mode = state["mode"]
    batch = mode["model_backend"] == "batch_replay" or mode.get("stream_source") == "batch"
    if batch:
        st.info("BATCH REPLAY · Prediction mô hình thật trên dữ liệu CLINC phát lại. "
                "Chế độ này chưa phục vụ inference trực tuyến; review trễ do pipeline quản lý.")
    elif mode["model_backend"] == "mock":
        st.warning("DEMO · Backend mock, không phải kết quả suy luận của Qwen.")
    elif mode["model_backend"] == "modal_prototype":
        st.info(f"LIVE GPU · {mode['model_version']} + prototype detector suy luận từng câu trên Modal. "
                "Confidence là xác suất thuộc phạm vi known. Request đầu có thể cần nạp model.")
    else:
        st.info(f"INFERENCE API · {mode['model_version']} · {mode['model_backend']}")
    if mode.get("managed_stream"):
        st.caption("Phiên CLINC: review theo discovery + random audit, oracle chỉ trả nhãn khi đến hạn.")
    return batch or mode.get("managed_stream", False)


def model_name(model: dict | None) -> str:
    if not model:
        return "Chưa có"
    return model.get("metadata", {}).get("source_model_version") or model.get("version", "—")


@st.fragment(run_every=AUTO_REFRESH)
def overview() -> None:
    state = fetch("/dashboard/state")
    mode_notice(state)
    summary = state.get("experiment") or {}
    windows = state["monitoring"]
    columns = st.columns(4)
    columns[0].metric("Request đã lưu", f"{state['counts']['prediction_events']:,}")
    columns[1].metric("Mẫu trong review queue", f"{state['counts']['review_queue']:,}")
    columns[2].metric("OOD · cửa sổ gần nhất", f"{windows[0]['ood_rate']:.1%}" if windows else "—")
    columns[3].metric("Review đã trả nhãn", summary.get("review_samples_resolved", "—"))
    left, right = st.columns([2, 1])
    with left:
        st.subheader("Monitoring theo cửa sổ")
        if windows:
            chart = pd.DataFrame(reversed(windows)).set_index("window_id")
            chart = chart[["ood_rate", "mean_confidence"]].rename(
                columns={"ood_rate": "Tỷ lệ OOD", "mean_confidence": "Confidence trung bình"})
            st.line_chart(chart, color=["#dc6949", "#168b82"])
            st.caption("Giá trị từ 0 đến 1 · tối đa 10 cửa sổ gần nhất. "
                       "Confidence batch là xác suất thuộc phạm vi known, không phải xác suất đúng intent.")
        else:
            st.info("Chưa có cửa sổ monitoring.")
    with right:
        st.subheader("Trạng thái model")
        registry = state["registry"]
        if not registry.get("available"):
            st.warning("Registry chưa kết nối. Dữ liệu request vẫn hiển thị độc lập.")
        else:
            st.caption(f"{registry['backend']} · {registry['model_name']}")
            st.write("**Champion:**", model_name(registry.get("champion")))
            st.write("**Candidate:**", model_name(registry.get("candidate")))
            candidate = registry.get("candidate") or {}
            status = candidate.get("metadata", {}).get("evaluation_status")
            if status:
                st.write("Kết quả đánh giá:", status)
        st.caption("Champion trong registry được quản lý riêng với model đang phục vụ request.")
        first = summary.get("first_retrain_request")
        if first:
            st.metric("Yêu cầu retrain đầu tiên", f"Sự kiện {first['at_sequence']:,}")
            facts = first["decision"].get("facts", {})
            st.write(f"{facts.get('ready_new_intents', '—')} intent sẵn sàng · "
                     f"{facts.get('ready_new_samples', '—')} mẫu mới")
    if state["retrain_jobs"]:
        st.subheader("Tác vụ retrain gần đây")
        st.dataframe(pd.DataFrame(state["retrain_jobs"]), hide_index=True, use_container_width=True)
    st.caption(f"Đọc API lúc {datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')):%H:%M:%S} (GMT+7) · "
               f"{REFRESH_NOTICE}.")


@st.fragment(run_every=AUTO_REFRESH)
def recent_requests() -> None:
    events = fetch("/events?limit=300")
    query = st.text_input("Tìm nội dung hoặc intent", key="request_search")
    kind = st.selectbox("Kết quả", ["Tất cả", "OOD", "Known"], key="request_kind")
    rows = [{"Thời điểm": event["timestamp"], "Nội dung": event["text"],
             "Intent": event["prediction"]["predicted_intent"],
             "Confidence": event["prediction"]["confidence"], "OOD score": event["ood_score"],
             "Kết quả": "OOD" if event["is_ood"] else "Known",
             "API → GPU → API (ms)": event["prediction"].get("latency_ms"),
             "Suy luận GPU (ms)": event["prediction"].get("server_latency_ms"),
             "Đầu container": event["prediction"].get("cold_start"),
             "Model": event["prediction"]["model_version"]} for event in reversed(events)]
    if rows:
        frame = pd.DataFrame(rows)
        if query:
            frame = frame[frame["Nội dung"].str.contains(query, case=False, regex=False)
                          | frame["Intent"].str.contains(query, case=False, regex=False)]
        if kind != "Tất cả":
            frame = frame[frame["Kết quả"] == kind]
        st.dataframe(frame, hide_index=True, use_container_width=True)
        st.caption(f"{len(frame)} mẫu khớp trong {len(rows)} request gần nhất · {REFRESH_NOTICE}.")
    else:
        st.info("Chưa có request.")


def requests_page() -> None:
    state = fetch("/dashboard/state")
    batch = mode_notice(state)
    if (state.get("stream") or {}).get("enabled"):
        st.session_state["_stream_view_id"] = state["stream"].get("session_id")
        stream_controls()
    with st.form("predict_form"):
        text = st.text_area("Nội dung request tiếng Anh", max_chars=4096, disabled=batch)
        submitted = st.form_submit_button("Gửi request", disabled=batch)
    if submitted:
        if not text.strip():
            st.warning("Nhập nội dung trước khi gửi.")
        elif send("/predict", {"text": text.strip()}):
            result = st.session_state["last_action"]
            st.success(f"Intent: {result['intent']} · OOD: {result['ood']} · "
                       f"Độ trễ: {result['latency_ms']:.1f} ms")
            if result.get("cold_start"):
                st.caption("Request đầu của container; tổng thời gian có thể gồm khởi động và nạp model.")
    if st.button("Chạy monitoring", disabled=batch) and send("/monitoring/run", {}):
        st.success("Đã cập nhật cửa sổ monitoring.")
    st.subheader("Luồng request gần đây")
    st.caption("Độ trễ được lưu cho request mới. Bản ghi cũ hoặc prediction batch có thể để trống.")
    recent_requests()


@st.fragment(run_every=AUTO_REFRESH)
def stream_controls():
    info = fetch("/stream/status")
    if st.session_state.get("_stream_view_id") != info.get("session_id"):
        st.rerun()
    active = info.get("status") in {"RUNNING", "STOPPING", "FINALIZING"}
    st.subheader("Phát dữ liệu CLINC")
    if info.get("session_id"):
        st.write("Nguồn của phiên:", "**GPU Modal từng câu**" if info.get("mode") == "live"
                 else "**Batch Kaggle có sẵn**")
        st.caption("Review: Cluster, ngân sách 20%" if info.get("review_strategy", "ood").startswith("cluster")
                   else "Review: OOD, ngân sách 40%")
    st.write(f"Trạng thái: **{info.get('status', 'IDLE')}** · "
             f"{info.get('events_processed', 0)} request · "
             f"{info.get('review_samples_resolved', 0)} review đã trả nhãn")
    st.caption("Từng câu được xử lý tuần tự. Tốc độ đặt là mức tối đa; nếu GPU chậm, luồng sẽ chờ. "
               "Mỗi phiên lưu riêng. Dừng sau request đang xử lý; không tự gửi job train.")
    with st.form("start_stream"):
        mode = st.selectbox("Nguồn prediction cho phiên mới", ["Batch Kaggle có sẵn", "GPU Modal từng câu"],
                            disabled=active)
        review = st.selectbox("Cách chọn câu review", ["OOD — ngân sách 40%", "Cluster — ngân sách 20%"],
                              disabled=active)
        rate = st.number_input("Tốc độ tối đa (request/giây)", min_value=.1, max_value=100., value=1.)
        limit = st.number_input("Số câu tối đa (Stage 1)", min_value=1, max_value=2000, value=300)
        start = st.form_submit_button("Bắt đầu phiên mới", disabled=active or info.get("continuation_only", False))
    if start and send("/stream/start", {"mode": "live" if mode.startswith("GPU") else "batch",
                                       "rate": rate, "limit": limit,
                                       "review_strategy": "cluster20" if review.startswith("Cluster") else "ood"}):
        st.rerun()
    with st.expander("Tiếp tục stream với champion và policy đã khóa"):
        st.caption("Tiếp tục từ checkpoint đã kiểm tra, giữ các intent chưa được học. "
                   "Champion hiện tại suy luận trên Modal; cluster review 20%, giữ review ngẫu nhiên. "
                   "Tự dừng khi cần retrain hoặc đạt mốc 4.000; chưa tự gửi job train.")
        with st.form("continue_stream"):
            continuation_rate = st.number_input("Tốc độ phiên tiếp diễn", min_value=.1,
                                                max_value=100., value=1.)
            continuation_limit = st.number_input("Số request mới tối đa", min_value=1,
                                                 max_value=2200, value=2200)
            continue_start = st.form_submit_button("Chạy phiên tiếp diễn", disabled=active)
        if continue_start and send("/stream/start", {
            "mode": "live", "review_strategy": "cluster20", "continuation": True,
            "rate": continuation_rate, "limit": continuation_limit,
        }):
            st.rerun()
    if st.button("Dừng stream", disabled=not active) and send("/stream/stop", {}):
        st.rerun()
    if active:
        with st.form("stream_rate"):
            new_rate = st.number_input("Đổi tốc độ (request/giây)", min_value=.1, max_value=100.,
                                       value=float(info["rate"]))
            change = st.form_submit_button("Áp dụng tốc độ")
        if change and send("/stream/rate", {"rate": new_rate}):
            st.rerun()
    if not active and info.get("session_id"):
        st.download_button("Tải báo cáo JSON", json.dumps(info, ensure_ascii=False, indent=2),
                           file_name=f"stream-{info['session_id']}.json", mime="application/json")
        if st.button("Quay về request nhập tay") and send("/stream/close", {}):
            st.rerun()
    if info.get("error") or info.get("inference_error"):
        st.error(info.get("error") or info["inference_error"])
    if info.get("snapshot"):
        st.success("Đã tạo snapshot và yêu cầu retrain. Chưa khởi chạy huấn luyện.")


def review_page() -> None:
    state = fetch("/dashboard/state")
    batch = mode_notice(state)
    st.button("Làm mới review")
    with st.form("review_search_form"):
        search = st.text_input("Tìm nội dung hoặc intent", max_chars=200, key="review_search_text")
        if st.form_submit_button("Tìm kiếm"):
            st.session_state["review_search"] = search.strip()
            st.session_state["review_offset"] = 0
            st.session_state.pop("review_selected", None)
            st.session_state.pop("review_next_index", None)
    page_size = 25
    offset = st.session_state.get("review_offset", 0)
    query = urlencode({"limit": page_size, "offset": offset,
                       "search": st.session_state.get("review_search", "")})
    page = fetch("/reviews/queue?" + query)
    total = page["total"]
    if offset and offset >= total:
        st.session_state["review_offset"] = max(0, (total - 1) // page_size * page_size)
        st.rerun()
    rows = page["items"]
    st.metric("Mẫu chờ review", page["pending_total"])
    st.caption("Ưu tiên mẫu chờ lâu nhất. Không tự làm mới form trong lúc gán nhãn.")
    previous, position, following = st.columns([1, 2, 1])
    if previous.button("Trang trước", disabled=offset == 0):
        st.session_state["review_offset"] = offset - page_size
        st.session_state.pop("review_selected", None)
        st.rerun()
    position.caption(f"Mẫu {offset + 1}–{offset + len(rows)} / {total} kết quả"
                     if total else "Không có mẫu phù hợp")
    if following.button("Trang sau", disabled=offset + len(rows) >= total):
        st.session_state["review_offset"] = offset + page_size
        st.session_state.pop("review_selected", None)
        st.rerun()
    if saved := st.session_state.pop("review_saved", None):
        st.success(f"Đã lưu nhãn cho {saved}.")
    if rows:
        by_id = {row["event_id"]: row for row in rows}
        ids = list(by_id)
        next_index = st.session_state.pop("review_next_index", None)
        if next_index is not None:
            st.session_state["review_selected"] = ids[next_index] if next_index < len(ids) else ids[0]
        if st.session_state.get("review_selected") not in by_id:
            st.session_state["review_selected"] = ids[0]

        def display_sample(event_id):
            text = " ".join(by_id[event_id].get("text", "").split())
            excerpt = text[:110] + ("…" if len(text) > 110 else "")
            return f"{excerpt} · {event_id[:8]}"

        selected = st.selectbox("Mẫu cần review", ids, format_func=display_sample, key="review_selected")
        row = by_id[selected]
        st.subheader("Nội dung cần review")
        with st.expander("Truy vết review → snapshot → candidate → triển khai"):
            st.caption("Chỉ các snapshot đã ghi nhận; validation không phải dữ liệu train.")
            render_lineage(fetch(f"/reviews/{quote(selected, safe='')}/lineage"))
        st.write(row.get("text", "Nội dung chưa có"))
        st.caption(f"Prediction: {row.get('predicted_intent', '—')} · "
                   f"Model: {row.get('model_version', '—')} · "
                   f"Nhánh chọn: {row.get('selection_stratum', '—')}")
        with st.expander("Thông tin mẫu"):
            st.write({"Event ID": selected, "Thời điểm vào queue": row.get("created_at"),
                      "Schema": row.get("schema_version")})
        if not batch:
            with st.form(f"review_form_{selected}"):
                label = st.text_input("Nhãn intent được xác nhận", max_chars=256,
                                      key=f"review_label_{selected}")
                result = st.selectbox("Loại nhãn", ["EXISTING_INTENT", "NEW_INTENT", "TRUE_OOS"],
                                      key=f"review_result_{selected}")
                st.caption("Chọn TRUE_OOS để xác nhận ngoài phạm vi; không cần nhập nhãn.")
                submitted = st.form_submit_button("Lưu và sang mẫu tiếp theo")
            if submitted:
                resolved = "oos" if result == "TRUE_OOS" else label.strip()
                if not resolved:
                    st.warning("Nhập nhãn intent trước khi lưu.")
                elif send(f"/reviews/{quote(selected, safe='')}/complete",
                          {"label": resolved, "result": result}):
                    st.session_state["review_saved"] = selected
                    st.session_state["review_next_index"] = ids.index(selected)
                    st.rerun()
    elif page["pending_total"]:
        st.info("Không có mẫu khớp tìm kiếm. Xóa nội dung tìm kiếm để xem toàn bộ hàng đợi.")
    else:
        st.success("Đã hết mẫu chờ review.")

    with st.expander("Review gần đây (50 mẫu)"):
        recent = fetch("/reviews?limit=50")
        columns = {"text": "Nội dung", "selection_stratum": "Nhánh review", "status": "Trạng thái",
                   "human_label": "Nhãn xác nhận", "review_result": "Loại nhãn", "reviewed_at": "Thời điểm review"}
        if recent:
            frame = pd.DataFrame(recent)
            st.dataframe(frame[[key for key in columns if key in frame]].rename(columns=columns),
                         hide_index=True, use_container_width=True)
        else:
            st.info("Chưa có mẫu review.")
        if recent:
            trace_id = st.selectbox("Truy vết mẫu đã review", [r["event_id"] for r in recent])
            render_lineage(fetch(f"/reviews/{quote(trace_id, safe='')}/lineage"))


def experiments_page() -> None:
    state = fetch("/dashboard/state")
    mode_notice(state)
    registry = state["registry"]
    st.write("**Champion hiện tại:**", model_name(registry.get("champion")))
    if not registry.get("available"):
        st.warning("Chưa đọc được registry; bằng chứng thực nghiệm vẫn được đọc qua API.")
    result = fetch("/dashboard/experiments")
    for error in result.get("errors", []):
        st.warning(error)
    comparisons = result["comparisons"]
    if not comparisons:
        st.info("Chưa có quyết định đánh giá hoàn tất trong runtime này.")
    else:
        st.caption("Đánh giá development · policy chưa freeze. Điểm dưới đây là paired evaluation, "
                   "khác với validation dùng để chọn checkpoint.")
        baseline = comparisons[0]["decision"]["estimates"]
        table = [{"Model": "V0 · baseline", "Old F1 (%)": 100 * baseline["old"]["champion_macro_f1"],
                  "New F1 (%)": None, "OOD F1 (%)": 100 * baseline["ood"]["champion_f1"],
                  "Quyết định": "Champion"}]
        for item in comparisons:
            d = item["decision"]
            e = d["estimates"]
            table.append({"Model": item["variant"], "Old F1 (%)": 100 * e["old"]["candidate_macro_f1"],
                          "New F1 (%)": 100 * e["new"]["candidate_macro_f1"]["point"],
                          "OOD F1 (%)": 100 * e["ood"]["candidate_f1"],
                          "Quyết định": "Đạt development" if d["accepted"] else "Reject"})
            with st.expander(f"{item['variant']} · {'Đạt development' if d['accepted'] else 'Reject'}"):
                st.dataframe(pd.DataFrame([{"Tiêu chí": name, "Đạt": gate["accepted"],
                                            "Lý do": ", ".join(gate["reasons"])}
                                           for name, gate in d["gates"].items()]), hide_index=True)
                delta = e["ood"]["delta_f1"]
                st.write(f"Chênh lệch OOD F1: {100 * delta['point']:.3f} điểm %. "
                         f"Khoảng tin cậy 95%: [{100 * delta['lower']:.3f}; {100 * delta['upper']:.3f}].")
                st.caption(f"P95: {e['serving']['candidate_p95_latency_ms']:.2f} ms · "
                           "đo FastAPI trong process Kaggle, không phải endpoint realtime đã triển khai.")
                mlflow_url = os.environ.get("INTENT_MLFLOW_UI_URL", "http://127.0.0.1:5000").rstrip("/")
                if registry.get("experiment_id") is not None:
                    mlflow_url += (f"/#/experiments/{registry['experiment_id']}/runs/"
                                   f"{quote(item['run_id'], safe='')}")
                st.link_button("Xem run trên MLflow", mlflow_url)
        table_frame = pd.DataFrame(table)
        for column in ("Old F1 (%)", "New F1 (%)", "OOD F1 (%)"):
            table_frame[column] = table_frame[column].map(
                lambda value: "—" if pd.isna(value) else f"{value:.2f}")
        st.dataframe(table_frame, hide_index=True, use_container_width=True)
    versions = registry.get("versions", [])
    if versions:
        st.subheader("Phiên bản trong registry")
        versions = [{**row, "source_model_version": row.get("source_model_version")
                     or row.get("metadata", {}).get("source_model_version"),
                     "evaluation_status": row.get("evaluation_status")
                     or row.get("metadata", {}).get("evaluation_status")} for row in versions]
        st.dataframe(pd.DataFrame(versions).reindex(
            columns=["version", "source_model_version", "status", "evaluation_status"]).rename(
                columns={"version": "Phiên bản", "source_model_version": "Tên model",
                         "status": "Vai trò", "evaluation_status": "Kết quả đánh giá"}),
                     hide_index=True, use_container_width=True)


def main() -> None:
    require_login()
    with st.sidebar:
        st.title("◈ Intent MLOps")
        st.caption("Theo dõi · Review · Thực nghiệm")
        page = st.radio("Điều hướng", ["Tổng quan", "Luồng request", "Review", "Thực nghiệm & model"])
        st.divider()
        st.caption("Nguồn dữ liệu: FastAPI")
        st.code(api_url(), language=None)
        st.caption("Giao diện không tự khởi chạy huấn luyện hoặc thay champion.")
        if AUTO_REFRESH is None:
            st.caption("Demo lưu dữ liệu riêng. Đóng tab khi dùng xong để tiết kiệm tài nguyên.")
            st.button("Làm mới dữ liệu")
    st.title(page)
    st.caption("Hệ thống học thêm intent · CLINC150 · Qwen3 / QLoRA")
    {"Tổng quan": overview, "Luồng request": requests_page,
     "Review": review_page, "Thực nghiệm & model": experiments_page}[page]()


main()
