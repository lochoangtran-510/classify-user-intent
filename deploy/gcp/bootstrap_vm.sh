#!/usr/bin/env bash
# Chuẩn bị 1 lần duy nhất trên máy ảo GCP Ubuntu 24.04 LTS (e2-medium: 2 vCPU, 4 GB RAM, 20 GB disk).
set -euo pipefail

echo "=== [1/4] Cài đặt Docker Engine & Docker Compose v2 ==="
sudo apt-get update -y
sudo apt-get install -y ca-certificates curl gnupg lsb-release
if ! command -v docker >/dev/null 2>&1; then
  curl -fsSL https://get.docker.com | sudo sh
fi
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER" || true

echo "=== [2/4] Tạo 2 GB swapfile (chống thiếu RAM lúc build Docker image) ==="
if [ ! -f /swapfile ]; then
  sudo fallocate -l 2G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  if ! grep -q '^/swapfile ' /etc/fstab; then
    echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
  fi
fi

echo "=== [3/4] Tạo thư mục dự án /opt/social-care ==="
sudo mkdir -p /opt/social-care
sudo chown -R "$USER:$USER" /opt/social-care

echo "=== [4/4] Kiểm tra phiên bản ==="
sudo docker --version
sudo docker compose version
free -h

echo ""
echo "✓ Bootstrap VM hoàn tất! Nếu vừa thêm group docker, hãy thoát SSH và đăng nhập lại (hoặc chạy: newgrp docker)."
