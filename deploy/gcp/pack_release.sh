#!/usr/bin/env bash
# Đóng gói bản gọn nhẹ nhất từ máy cá nhân để upload lên GCP e2-medium VM.
# Tự loại trừ .venv, .git, dữ liệu raw lớn và checkpoint cũ.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_FILE="${1:-/tmp/social-care-gcp-bundle.tar.gz}"

cd "$ROOT_DIR"

echo "=== Đóng gói Social Care Hub + MLflow sạch (v1..v10) cho GCP e2-medium ==="

# Dùng bản MLflow gốc sạch nếu có, đồng thời đảm bảo demo.db sạch tồn tại
MLFLOW_SRC="runtime/mlflow.db.clean-v10"
if [ ! -f "$MLFLOW_SRC" ]; then
  MLFLOW_SRC="runtime/mlflow.db"
fi

STAGING_DIR="$(mktemp -d /tmp/sc-gcp-stage.XXXXXX)"
trap 'rm -rf "$STAGING_DIR"' EXIT

mkdir -p "$STAGING_DIR/runtime/social_care" \
         "$STAGING_DIR/data/processed/clinc_cgid_90_20_20_20_v1"

# Copy mã nguồn & cấu hình cần thiết
cp pyproject.toml README.md Dockerfile compose.gcp.yaml "$STAGING_DIR/"
cp -a src requirements configs .streamlit "$STAGING_DIR/"
mkdir -p "$STAGING_DIR/apps" "$STAGING_DIR/pipelines" "$STAGING_DIR/deploy"
cp -a apps/__init__.py apps/social_care "$STAGING_DIR/apps/"
cp -a pipelines/__init__.py \
      pipelines/seed_social_care_demo.py \
      pipelines/build_trigger_test_pack.py \
      pipelines/smoke_social_care.py \
      pipelines/backup_social_care.py \
      pipelines/reset_demo_clean.py \
      pipelines/sync_mlflow_full_stream.py \
      pipelines/backfill_mlflow_training_data.py \
      "$STAGING_DIR/pipelines/"
cp -a deploy/gcp "$STAGING_DIR/deploy/"

# Copy dữ liệu tối thiểu cần cho suy luận, gom cụm OOD, trigger 250 câu và bằng chứng 6.000 req
cp -a data/demo "$STAGING_DIR/data/"
cp data/processed/clinc_cgid_90_20_20_20_v1/test_pool.jsonl \
   data/processed/clinc_cgid_90_20_20_20_v1/validation_pool.jsonl \
   data/processed/clinc_cgid_90_20_20_20_v1/label_registry.json \
   "$STAGING_DIR/data/processed/clinc_cgid_90_20_20_20_v1/"

mkdir -p "$STAGING_DIR/runtime/modal" "$STAGING_DIR/runtime/promotion"
cp -a runtime/modal/full-stream-20260928 "$STAGING_DIR/runtime/modal/"
for early_dir in cluster20-development stage2-backlog-development; do
  if [ -f "runtime/promotion/$early_dir/decision.json" ]; then
    mkdir -p "$STAGING_DIR/runtime/promotion/$early_dir"
    cp "runtime/promotion/$early_dir/decision.json" "$STAGING_DIR/runtime/promotion/$early_dir/decision.json"
  fi
done
cp "$MLFLOW_SRC" "$STAGING_DIR/runtime/mlflow.db"
cp "$MLFLOW_SRC" "$STAGING_DIR/runtime/mlflow.db.clean-v10"
cp -a runtime/mlartifacts "$STAGING_DIR/runtime/"

if [ -f runtime/social_care/demo.db ]; then
  cp runtime/social_care/demo.db "$STAGING_DIR/runtime/social_care/demo.db"
fi
if [ -d runtime/review-embeddings ]; then
  cp -a runtime/review-embeddings "$STAGING_DIR/runtime/"
fi

# Dọn __pycache__ để gói gọn nhất
find "$STAGING_DIR" -type d -name "__pycache__" -exec rm -rf {} +

tar -czf "$OUT_FILE" -C "$STAGING_DIR" .
SIZE="$(du -h "$OUT_FILE" | cut -f1)"
echo "✓ Đã tạo gói triển khai GCP tại: $OUT_FILE ($SIZE)"
