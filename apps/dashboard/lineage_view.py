"""Shared, read-only review timeline for both staff and model workspaces."""
import html

import streamlit as st


def render_lineage(lineage):
    if not isinstance(lineage, dict):
        st.info("Chưa có dữ liệu truy vết.")
        return
    proposals = lineage.get("proposals", [])
    reviews, snapshots = lineage.get("reviews", []), lineage.get("snapshots", [])
    reviewed_count = sum(r.get("status") == "REVIEWED" for r in reviews)
    candidates = {c["candidate_id"]: c for s in snapshots for c in s.get("candidates", [])}
    deployments = [d for c in candidates.values() for d in c.get("deployments", [])]
    steps = [
        ("1", "Đề xuất", f"{len(proposals)} đề xuất", len(proposals) > 0),
        ("2", "Duyệt", f"{reviewed_count} quyết định", reviewed_count > 0),
        ("3", "Snapshot", f"{len(snapshots)} membership" if snapshots else "Chưa ghi nhận", len(snapshots) > 0),
        ("4", "Candidate", f"{len(candidates)} candidate", len(candidates) > 0),
        ("5", "Triển khai", f"{len(deployments)} pointer", len(deployments) > 0),
    ]
    cards = []
    for num, label, detail, active in steps:
        bg = "#ecf3e9" if active else "#f7f8f4"
        border = "#9fc5b2" if active else "#e4e9df"
        badge_bg = "#286d57" if active else "#d9e1d8"
        badge_fg = "#ffffff" if active else "#5f6e66"
        text_fg = "#1d3d33" if active else "#6b7971"
        cards.append(
            f"<div style='flex:1;min-width:110px;background:{bg};border:1px solid {border};"
            f"border-radius:12px;padding:10px 12px;'>"
            f"<div style='display:flex;align-items:center;gap:6px;margin-bottom:4px;'>"
            f"<span style='display:inline-flex;align-items:center;justify-content:center;"
            f"width:18px;height:18px;border-radius:999px;background:{badge_bg};color:{badge_fg};"
            f"font-size:11px;font-weight:700;'>{num}</span>"
            f"<span style='font-size:12px;font-weight:650;color:#243b34;'>{html.escape(label)}</span>"
            f"</div>"
            f"<div style='font-size:11.5px;color:{text_fg};'>{html.escape(detail)}</div>"
            f"</div>"
        )
    st.markdown(
        "<div style='display:flex;flex-wrap:wrap;gap:8px;margin:6px 0 10px;'>" + "".join(cards) + "</div>",
        unsafe_allow_html=True,
    )
    st.caption("Phạm vi: snapshot đã được ghi nhận. Validation không phải dữ liệu train. Lịch sử pointer không xác nhận nghiệm thu staging.")
    if reviews:
        st.dataframe(reviews, hide_index=True, width="stretch")
    if lineage.get("decisions"):
        st.dataframe(lineage["decisions"], hide_index=True, width="stretch")
    if snapshots:
        st.dataframe([{"Snapshot SHA256": s["snapshot_id"], "Tập": s["split"],
                       "Dùng train": s["training_member"], "Nhãn đã khóa": s["label"],
                       "Candidate dự kiến": s["candidate_name"]} for s in snapshots],
                     hide_index=True, width="stretch")
    if candidates:
        st.dataframe([{"Candidate": key, "Model": c["model_version"], "Đăng ký": c["created_at"]}
                      for key, c in candidates.items()], hide_index=True, width="stretch")
    if deployments:
        st.dataframe(deployments, hide_index=True, width="stretch")
