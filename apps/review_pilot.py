"""Offline timed review pilot for cached discovery examples."""

from __future__ import annotations

import os
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import streamlit as st

from intent_mlops.retraining.review_pilot import append_review, load_tasks

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = Path(
    os.environ.get(
        "INTENT_REVIEW_PILOT_DIR", ROOT / "outputs/review-replay-trial-20261023/review-pilot"
    )
)
LOG_DIRECTORY = Path(os.environ.get("INTENT_REVIEW_PILOT_LOG_DIR", DIRECTORY / "sessions"))

st.set_page_config(page_title="Đo công review intent", page_icon="📝")
st.title("Đo công review intent")
st.caption("Bộ câu lịch sử dùng thử quy trình. Kết quả được lưu riêng để đo công review.")
tasks, labels, task_hash = load_tasks(DIRECTORY)

if "pilot_session" not in st.session_state:
    reviewer = st.text_input("Mã người review", placeholder="Ví dụ: reviewer-01")
    st.write(
        "Bạn sẽ review 40 câu. Một số câu có gợi ý từ mô hình. "
        "Chọn “Chưa đủ rõ” nếu câu thiếu ngữ cảnh; bấm tạm dừng khi rời công việc."
    )
    if st.button("Bắt đầu", disabled=not reviewer.strip()):
        st.session_state.update(
            pilot_session=uuid4().hex,
            reviewer_id=reviewer.strip(),
            task_index=0,
            active_seconds=0.0,
            started=time.monotonic(),
        )
        st.rerun()
    st.stop()

index = st.session_state.task_index
if index >= len(tasks):
    st.success("Đã hoàn tất 40 câu. Các quyết định và thời gian đã được lưu.")
    st.write("Mã phiên:", st.session_state.pilot_session)
    st.stop()

task = tasks[index]
st.progress(index / len(tasks), text=f"Câu {index + 1} / {len(tasks)}")
st.subheader(task["text"])
if task["condition"] == "assisted":
    st.info("Nhãn gợi ý: " + task["suggested_label"])
    with st.expander("Ví dụ đã xác nhận của nhãn gợi ý", expanded=True):
        for example in task["examples"]:
            st.write("• " + example["text"])

paused = st.session_state.started is None
if st.button("Tiếp tục" if paused else "Tạm dừng"):
    if paused:
        st.session_state.started = time.monotonic()
    else:
        st.session_state.active_seconds += time.monotonic() - st.session_state.started
        st.session_state.started = None
    st.rerun()
if paused:
    st.warning("Đồng hồ đang tạm dừng.")

options = ["__choose__", "__ambiguous__", "oos", *labels]
display = {
    "__choose__": "Chọn nhãn",
    "__ambiguous__": "Chưa đủ rõ — cần thêm ngữ cảnh",
    "oos": "Ngoài các intent đang hỗ trợ",
}
choice = st.selectbox(
    "Nhãn bạn xác nhận",
    options,
    format_func=lambda x: display.get(x, x),
    key="choice_" + task["task_id"],
)
note = st.text_input("Ghi chú nếu cần", key="note_" + task["task_id"])
if st.button("Lưu và chuyển câu", disabled=paused or choice == "__choose__"):
    duration = st.session_state.active_seconds + time.monotonic() - st.session_state.started
    append_review(
        LOG_DIRECTORY / (st.session_state.pilot_session + ".jsonl"),
        tasks=tasks,
        tasks_sha256=task_hash,
        record={
            "task_id": task["task_id"],
            "condition": task["condition"],
            "reviewer_id": st.session_state.reviewer_id,
            "selected_label": choice,
            "note": note,
            "active_seconds": duration,
            "completed_at_utc": datetime.now(UTC).isoformat(),
        },
    )
    st.session_state.task_index += 1
    st.session_state.active_seconds = 0.0
    st.session_state.started = time.monotonic()
    st.rerun()
