"""Run with: python -m streamlit run apps/dashboard/streamlit_app.py."""
from __future__ import annotations

import os
from datetime import datetime
from urllib.parse import quote
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from apps.dashboard.client import DashboardAPIError, api_url, request_api

st.set_page_config(page_title="Intent MLOps", page_icon="◈", layout="wide")


def fetch(path: str):
    try:
        return request_api("GET", path)
    except DashboardAPIError as exc:
        st.error(str(exc))
        st.caption("Chưa có dữ liệu mới để hiển thị. Không thay bằng dữ liệu demo.")
        st.stop()


def send(path: str, payload: dict) -> bool:
    try:
        result = request_api("POST", path, payload)
    except DashboardAPIError as exc:
        st.error(str(exc))
        return False
    st.session_state["last_action"] = result
    return True


def mode_notice(state: dict) -> bool:
    mode = state["mode"]
    batch = mode["model_backend"] == "batch_replay"
    if batch:
        st.info("BATCH REPLAY · Prediction mô hình thật trên dữ liệu CLINC phát lại. "
                "Chế độ này chưa phục vụ inference trực tuyến; review trễ do pipeline quản lý.")
    elif mode["model_backend"] == "mock":
        st.warning("DEMO · Backend mock, không phải kết quả suy luận của Qwen.")
    else:
        st.info(f"INFERENCE API · {mode['model_version']} · {mode['model_backend']}")
    return batch


def model_name(model: dict | None) -> str:
    if not model:
        return "Chưa có"
    return model.get("metadata", {}).get("source_model_version") or model.get("version", "—")


@st.fragment(run_every=2)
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
               "tự cập nhật mỗi 2 giây khi trang mở.")


@st.fragment(run_every=2)
def recent_requests() -> None:
    events = fetch("/events?limit=300")
    query = st.text_input("Tìm nội dung hoặc intent", key="request_search")
    kind = st.selectbox("Kết quả", ["Tất cả", "OOD", "Known"], key="request_kind")
    rows = [{"Thời điểm": event["timestamp"], "Nội dung": event["text"],
             "Intent": event["prediction"]["predicted_intent"],
             "Confidence": event["prediction"]["confidence"], "OOD score": event["ood_score"],
             "Kết quả": "OOD" if event["is_ood"] else "Known",
             "Model": event["prediction"]["model_version"]} for event in reversed(events)]
    if rows:
        frame = pd.DataFrame(rows)
        if query:
            frame = frame[frame["Nội dung"].str.contains(query, case=False, regex=False)
                          | frame["Intent"].str.contains(query, case=False, regex=False)]
        if kind != "Tất cả":
            frame = frame[frame["Kết quả"] == kind]
        st.dataframe(frame, hide_index=True, use_container_width=True)
        st.caption(f"{len(frame)} mẫu khớp trong {len(rows)} request gần nhất · tự cập nhật mỗi 2 giây.")
    else:
        st.info("Chưa có request.")


def requests_page() -> None:
    state = fetch("/dashboard/state")
    batch = mode_notice(state)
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
    if st.button("Chạy monitoring", disabled=batch) and send("/monitoring/run", {}):
        st.success("Đã cập nhật cửa sổ monitoring.")
    st.subheader("Luồng request gần đây")
    st.caption("Bản ghi lịch sử chưa lưu độ trễ; thời gian suy luận hiển thị khi gửi request mới.")
    recent_requests()


def review_page() -> None:
    state = fetch("/dashboard/state")
    batch = mode_notice(state)
    st.button("Làm mới review")
    rows = fetch("/reviews?limit=1000")
    pending = [row for row in rows if row["status"] == "PENDING"]
    st.caption(f"{len(pending)} mẫu chờ trong {len(rows)} mẫu gần nhất; "
               f"toàn bộ queue có {state['counts']['review_queue']} mẫu. "
               "Không tự làm mới form trong lúc gán nhãn.")
    if pending and not batch:
        by_id = {row["event_id"]: row for row in pending}
        selected = st.selectbox("Mẫu cần review", list(by_id))
        st.write(by_id[selected].get("text", "Nội dung chưa có"))
        st.caption(f"Prediction: {by_id[selected].get('predicted_intent', '—')} · "
                   f"Nhánh chọn: {by_id[selected].get('selection_stratum', '—')}")
        with st.form("review_form"):
            label = st.text_input("Nhãn intent được xác nhận")
            result = st.selectbox("Loại nhãn", ["EXISTING_INTENT", "NEW_INTENT", "TRUE_OOS"])
            submitted = st.form_submit_button("Lưu nhãn review")
        if submitted:
            resolved = "oos" if result == "TRUE_OOS" else label.strip()
            if not resolved:
                st.warning("Nhập nhãn intent trước khi lưu.")
            elif send(f"/reviews/{quote(selected, safe='')}/complete", {"label": resolved, "result": result}):
                st.session_state["review_saved"] = selected
                st.rerun()
    if saved := st.session_state.pop("review_saved", None):
        st.success(f"Đã lưu nhãn cho {saved}.")
    if rows:
        columns = {"text": "Nội dung", "selection_stratum": "Nhánh review", "status": "Trạng thái",
                   "human_label": "Nhãn xác nhận", "review_result": "Loại nhãn", "reviewed_at": "Thời điểm review"}
        frame = pd.DataFrame(rows)
        st.dataframe(frame[[key for key in columns if key in frame]].rename(columns=columns),
                     hide_index=True, use_container_width=True)
    else:
        st.info("Chưa có mẫu review.")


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
    with st.sidebar:
        st.title("◈ Intent MLOps")
        st.caption("Theo dõi · Review · Thực nghiệm")
        page = st.radio("Điều hướng", ["Tổng quan", "Luồng request", "Review", "Thực nghiệm & model"])
        st.divider()
        st.caption("Nguồn dữ liệu: FastAPI")
        st.code(api_url(), language=None)
        st.caption("Giao diện không tự khởi chạy huấn luyện hoặc thay champion.")
    st.title(page)
    st.caption("Hệ thống học thêm intent · CLINC150 · Qwen3 / QLoRA")
    {"Tổng quan": overview, "Luồng request": requests_page,
     "Review": review_page, "Thực nghiệm & model": experiments_page}[page]()


main()
