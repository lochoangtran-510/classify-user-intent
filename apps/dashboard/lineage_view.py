"""Shared, read-only review timeline for both staff and model workspaces."""
import streamlit as st


def render_lineage(lineage):
    if not isinstance(lineage, dict):
        st.info("Chưa có dữ liệu truy vết.")
        return
    reviews, snapshots = lineage.get("reviews", []), lineage.get("snapshots", [])
    candidates = {c["candidate_id"]: c for s in snapshots for c in s["candidates"]}
    deployments = [d for c in candidates.values() for d in c["deployments"]]
    st.table([
        {"Bước": "Đề xuất", "Bằng chứng": f"{len(lineage.get('proposals', []))} đề xuất đã lưu"},
        {"Bước": "Duyệt", "Bằng chứng": f"{sum(r['status'] == 'REVIEWED' for r in reviews)} quyết định đã lưu"},
        {"Bước": "Snapshot", "Bằng chứng": f"{len(snapshots)} membership đã xác minh" if snapshots else "Chưa ghi nhận membership"},
        {"Bước": "Candidate", "Bằng chứng": f"{len(candidates)} candidate đã đăng ký"},
        {"Bước": "Triển khai", "Bằng chứng": f"{len(deployments)} lần cập nhật pointer (gồm rollback)"},
    ])
    st.caption("Phạm vi: snapshot đã được ghi nhận. Validation không phải dữ liệu train. Lịch sử pointer không xác nhận nghiệm thu staging.")
    if reviews:
        st.dataframe(reviews, hide_index=True, use_container_width=True)
    if lineage.get("decisions"):
        st.dataframe(lineage["decisions"], hide_index=True, use_container_width=True)
    if snapshots:
        st.dataframe([{"Snapshot SHA256": s["snapshot_id"], "Tập": s["split"],
                       "Dùng train": s["training_member"], "Nhãn đã khóa": s["label"],
                       "Candidate dự kiến": s["candidate_name"]} for s in snapshots],
                     hide_index=True, use_container_width=True)
    if candidates:
        st.dataframe([{"Candidate": key, "Model": c["model_version"], "Đăng ký": c["created_at"]}
                      for key, c in candidates.items()], hide_index=True, use_container_width=True)
    if deployments:
        st.dataframe(deployments, hide_index=True, use_container_width=True)
