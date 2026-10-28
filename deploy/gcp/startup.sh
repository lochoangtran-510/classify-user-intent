#!/bin/bash
# Dedicated, newly provisioned pilot VM with an independently retained data disk.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

device=/dev/disk/by-id/google-luma-data
test -b "$device"
filesystem=$(blkid -s TYPE -o value "$device" || true)
if [[ -z "$filesystem" ]]; then
  # This device is the new data disk explicitly attached for this deployment.
  mkfs.ext4 -L luma-data "$device"
elif [[ "$filesystem" != ext4 ]]; then
  echo 'Unexpected filesystem on Luma data disk; refusing to change it.' >&2
  exit 1
fi
install -d -m 0755 /srv/luma
disk_uuid=$(blkid -s UUID -o value "$device")
if ! grep -q "UUID=$disk_uuid " /etc/fstab; then
  printf 'UUID=%s /srv/luma ext4 defaults 0 2\n' "$disk_uuid" >> /etc/fstab
fi
mountpoint -q /srv/luma || mount /srv/luma
install -d -m 0700 -o 1000 -g 1000 /srv/luma/app /srv/luma/config /srv/luma/secrets
install -d -m 0700 /srv/luma/https/data /srv/luma/https/config

apt-get update
apt-get install -y docker.io docker-compose-v2
install -d /etc/systemd/system/docker.service.d
cat > /etc/systemd/system/docker.service.d/luma-data.conf <<'EOF'
[Unit]
RequiresMountsFor=/srv/luma
EOF
systemctl daemon-reload
systemctl enable --now docker
docker compose version
touch /var/lib/luma-bootstrap-complete
