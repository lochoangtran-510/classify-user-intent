"""Streamlit operations workspace for the local multi-domain assistant pilot."""
import os
from urllib.parse import urlencode

import streamlit as st

from apps.assistant.staff_client import AssistantClient, WorkspaceError
from apps.dashboard.lineage_view import render_lineage
from intent_mlops.assistant.catalog import CAPABILITIES

STATUS = {"OPEN": "Đã tiếp nhận", "IN_PROGRESS": "Đang xử lý", "WAITING_CUSTOMER": "Cần bổ sung",
          "RESOLVED": "Đã giải quyết", "CLOSED": "Đã đóng", "DONE": "Hoàn tất",
          "ACTIVE": "Đang hiệu lực", "CONFIRMED": "Đã xác nhận", "PENDING": "Chờ duyệt", "CANCELLED": "Đã hủy"}
st.set_page_config(page_title="Luma · Vận hành", page_icon="✦", layout="wide")
st.title("Luma · Không gian vận hành")
st.caption("Dữ liệu demo · Theo dõi công việc, tiếp nhận hỗ trợ và đề xuất nhãn để review.")
browser_session = st.context.cookies.get("__Host-luma_session") if os.environ.get("LUMA_STAFF_OIDC") == "1" else None
client = AssistantClient(os.environ.get("ASSISTANT_API_URL", "http://127.0.0.1:8002"),
                         st.session_state.get("assistant_token"), session_cookie=browser_session,
                         public_origin=os.environ.get("LUMA_PUBLIC_ORIGIN"))


def timeline(item):
    with st.expander("Lịch sử xử lý", expanded=True):
        for event in item["history"]:
            st.write(f"**{event['action']}** · {event['created_at']}")
            if event.get("note"):
                st.caption(event["note"])


def model_trace(item):
    with st.expander("Đề xuất → duyệt → snapshot → candidate → triển khai"):
        st.caption("Kết quả ban đầu được giữ nguyên. Đề xuất nhãn không tự hoàn tất review hoặc huấn luyện model.")
        st.json({"prediction": item.get("prediction"), "routing": item.get("routing"),
                 "feedback": item.get("feedback", [])})
        lineage = item.get("lineage", {})
        st.caption("Chỉ hiển thị snapshot đã được ghi nhận; duyệt nhãn chưa có nghĩa mẫu đã được dùng để train.")
        render_lineage(lineage)


def run():
    if not client.token and not client.session_cookie:
        meta = client.request("GET", "/assistant/api/meta")
        if meta.get("auth_mode") == "oidc":
            st.info("Đăng nhập bằng tài khoản đã được cấp quyền sử dụng Luma.")
            st.link_button("Đăng nhập", "/auth/login", type="primary")
            return
        if meta.get("auth_mode") == "gateway":
            st.info("Đăng nhập qua gateway đã được cấu hình. Workspace dùng token do gateway cấp.")
            token = st.text_input("Access token", type="password")
            if st.button("Kết nối", type="primary") and token:
                st.session_state.assistant_token = token
                st.rerun()
            return
        profiles = client.request("GET", "/assistant/api/demo/profiles")
        agents = {p["id"]: p["display_name"] for p in sorted(profiles, key=lambda p: p["role"] != "AGENT") if p["role"] in {"AGENT", "OPERATOR"}}
        st.info("Chọn nhân viên demo. Cơ chế này chỉ dùng trong bản thử nghiệm local.")
        profile = st.selectbox("Nhân viên", list(agents), format_func=agents.get)
        if st.button("Vào không gian vận hành", type="primary"):
            login = client.request("POST", "/assistant/api/demo/login", {"profile_id": profile})
            st.session_state.assistant_token = login["access_token"]
            st.session_state.assistant_actor = login["user"]
            st.rerun()
        return
    session = client.request("GET", "/assistant/api/me")
    actor = session["user"]
    client.csrf = session["csrf_token"]
    if actor["role"] not in {"AGENT", "OPERATOR"}:
        st.error("Tài khoản này không có quyền vận hành.")
        return
    st.sidebar.write(f"Đang đăng nhập: **{actor['display_name']}**")
    page = st.sidebar.radio("Khu vực", ["Chỉ số vận hành"] if actor["role"] == "OPERATOR" else ["Hoạt động đa dịch vụ", "Hồ sơ hỗ trợ", "Danh mục chức năng"])
    st.sidebar.link_button("Dashboard model & review", os.environ.get("INTENT_MLOPS_DASHBOARD_URL", "http://127.0.0.1:8501"))
    if client.session_cookie:
        st.sidebar.link_button("Đăng xuất", "/auth/logout")
    elif st.sidebar.button("Đăng xuất"):
        client.request("POST", "/assistant/api/logout", {})
        del st.session_state.assistant_token
        st.rerun()
    if st.sidebar.button("Làm mới"):
        st.rerun()
    if "assistant_notice" in st.session_state:
        st.success(st.session_state.pop("assistant_notice"))
    if page == "Chỉ số vận hành":
        report = client.request("GET", "/assistant/api/operations")
        metrics = report["metrics"]
        st.subheader("Chỉ số vận hành")
        st.caption("Nghiệp vụ và review tính từ DB; HTTP và đo SQL tính từ lúc tiến trình khởi động. Thời gian xử lý gồm cả thời gian người dùng chờ/nhập form.")
        st.json(report["readiness"], expanded=False)
        st.dataframe(metrics["business"], hide_index=True, use_container_width=True)
        left, right = st.columns(2)
        left.metric("Review đang chờ", metrics["review"]["pending"])
        right.metric("Review trong 24 giờ", metrics["review"]["reviewed_last_24h"])
        for key in ("inference", "database", "review", "http", "latency_ms", "definitions"):
            with st.expander(key):
                st.json(metrics[key])
        return
    if page == "Danh mục chức năng":
        meta = client.request("GET", "/assistant/api/meta")
        st.caption(f"Backend: {meta['model_backend']} · Ánh xạ: {meta['routing_version']} · Champion tham chiếu: 117 intent")
        for domain in meta["catalog"]["domains"]:
            with st.expander(domain["title"]):
                if domain["capabilities"]:
                    st.dataframe(domain["capabilities"], hide_index=True, use_container_width=True)
                else:
                    st.info("Chức năng sản phẩm chưa được cung cấp.")
        return
    tickets = page == "Hồ sơ hỗ trợ"
    base = "/support/api/tickets" if tickets else "/assistant/api/activities"
    st.subheader(page)
    search = st.text_input("Tìm theo mã hoặc nội dung", key=f"search_{tickets}").strip()
    states = st.multiselect("Lọc trạng thái", list(STATUS)[:5] if tickets else list(STATUS)[5:],
                            format_func=STATUS.get, key=f"states_{tickets}", max_selections=1)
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
    st.caption(f"{page_result['total']} hồ sơ theo quyền và bộ lọc · Trang {len(cursors)}")
    previous, following = st.columns(2)
    if previous.button("Trang trước", disabled=len(cursors) == 1):
        cursors.pop()
        st.rerun()
    if following.button("Trang tiếp theo", disabled=not page_result["next_cursor"]):
        cursors.append(page_result["next_cursor"])
        st.rerun()
    if not items:
        st.info("Chưa có hồ sơ phù hợp. Người dùng có thể tạo yêu cầu từ website.")
        return
    by_id = {i["id"]: i for i in items}
    selected = st.selectbox("Chọn hồ sơ", list(by_id), key=f"selected_{tickets}",
                            format_func=lambda value: f"{value} · {by_id[value]['title']} · {STATUS[by_id[value]['status']]}")
    item = client.request("GET", f"{base}/{selected}")
    left, right = st.columns([3, 2])
    with left:
        st.write(f"### {item['title']}")
        st.write(f"**{item.get('owner_name', item.get('customer_name'))}** · {STATUS[item['status']]}")
        st.write(item["text"])
        if tickets:
            st.write("Phụ trách:", item.get("assignee_name") or "Chưa phân công")
            if item.get("card"):
                st.write("Thẻ:", item["card"]["nickname"], "••••", item["card"]["last4"])
            st.write(item["note"] or "Không có ghi chú bổ sung")
        else:
            st.json({"parameters": item["parameters"], "result": item["result"]})
        timeline(item)
        model_trace(item)
    with right:
        if tickets and not item["assignee_id"] and st.button("Nhận xử lý", type="primary"):
            client.request("POST", f"{base}/{selected}/claim", {"version": item["version"]})
            st.session_state.assistant_notice = "Đã nhận hồ sơ."
            st.rerun()
        assigned = tickets and item["assignee_id"] == actor["id"]
        if assigned and item["allowed_transitions"]:
            with st.form(f"status_{selected}_{item['version']}"):
                target = st.selectbox("Trạng thái tiếp theo", item["allowed_transitions"], format_func=STATUS.get)
                note = st.text_area("Ghi chú xử lý", max_chars=1000)
                if st.form_submit_button("Cập nhật trạng thái"):
                    if not note.strip():
                        st.error("Vui lòng nhập ghi chú xử lý.")
                    else:
                        client.request("POST", f"{base}/{selected}/status", {"version": item["version"], "status": target, "note": note})
                        st.session_state.assistant_notice = "Đã cập nhật trạng thái."
                        st.rerun()
        elif tickets and item["assignee_id"]:
            st.info("Chỉ nhân viên đang phụ trách có thể thay đổi trạng thái và phân loại hồ sơ này.")
        if not tickets or assigned:
            with st.form(f"feedback_{selected}_{item['version']}"):
                st.write("**Đề xuất điều chỉnh phân loại**")
                options = ["report_lost_card", "damaged_card", "card_declined", "oos"] if tickets else list(CAPABILITIES)
                label = st.selectbox("Intent đề xuất", options)
                reason = st.text_area("Lý do đề xuất", max_chars=1000)
                if st.form_submit_button("Gửi để review"):
                    if not reason.strip():
                        st.error("Vui lòng ghi lý do đề xuất.")
                    else:
                        payload = {"intent": label, "reason": reason}
                        if tickets:
                            payload["version"] = item["version"]
                        client.request("POST", f"{base}/{selected}/{'classification' if tickets else 'feedback'}", payload)
                        st.session_state.assistant_notice = "Đã ghi nhận phản hồi. Nhãn đang chờ review; hoạt động đã tạo không được chạy lại."
                        st.rerun()


try:
    run()
except WorkspaceError as error:
    st.error(str(error))
    st.caption("Dữ liệu đã nhập vẫn được giữ. Nếu hồ sơ vừa thay đổi, hãy làm mới trước khi thử lại.")
    if os.environ.get("LUMA_STAFF_OIDC") == "1":
        st.link_button("Đăng nhập lại", "/auth/login")
