#!/usr/bin/env bash
# Install and configure ClickHouse on the EC2 r7i.xlarge (Ubuntu 24.04).
#
# Pins the same 24.8 LTS used in the local Docker validation and applies the same
# server config (user_files_path=/staging, 0.9 RAM ratio, loopback-only listen)
# so the cloud run reproduces the rehearsed setup. Idempotent.
set -euo pipefail

CH_VERSION="${CH_VERSION:-24.8.*}"
STAGING="${STAGING:-/staging}"
STAGING_OWNER="${STAGING_OWNER:-ubuntu:ubuntu}"

echo "[install] apt prerequisites"
export DEBIAN_FRONTEND=noninteractive
sudo apt-get update -y
sudo apt-get install -y apt-transport-https ca-certificates curl gnupg python3

if [[ ! -f /usr/share/keyrings/clickhouse-keyring.gpg ]]; then
  echo "[install] add ClickHouse apt repo"
  curl -fsSL 'https://packages.clickhouse.com/rpm/lts/repodata/repomd.xml.key' \
    | sudo gpg --dearmor -o /usr/share/keyrings/clickhouse-keyring.gpg
  ARCH=$(dpkg --print-architecture)
  echo "deb [signed-by=/usr/share/keyrings/clickhouse-keyring.gpg arch=${ARCH}] https://packages.clickhouse.com/deb stable main" \
    | sudo tee /etc/apt/sources.list.d/clickhouse.list >/dev/null
  sudo apt-get update -y
fi

echo "[install] install clickhouse-server/client ${CH_VERSION}"
# Empty default password (server listens on loopback only; locked down by SG).
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y \
  "clickhouse-common-static=${CH_VERSION}" \
  "clickhouse-server=${CH_VERSION}" \
  "clickhouse-client=${CH_VERSION}"

echo "[install] staging dir ${STAGING}"
sudo mkdir -p "${STAGING}/icp" "${STAGING}/scd2"
# The runbook stages parquet over SSH as the ubuntu operator user. ClickHouse
# only needs read/traverse access through user_files_path.
sudo chown -R "${STAGING_OWNER}" "${STAGING}"
sudo chmod -R a+rX "${STAGING}"

echo "[install] server config override"
sudo tee /etc/clickhouse-server/config.d/zz-vivace.xml >/dev/null <<XML
<clickhouse>
    <listen_host>127.0.0.1</listen_host>
    <user_files_path>${STAGING}/</user_files_path>
    <max_server_memory_usage_to_ram_ratio>0.9</max_server_memory_usage_to_ram_ratio>
    <logger><level>warning</level></logger>
</clickhouse>
XML

echo "[install] enable + start"
sudo systemctl enable clickhouse-server
sudo systemctl restart clickhouse-server

for i in $(seq 1 30); do
  if clickhouse-client --query "SELECT 1" >/dev/null 2>&1; then break; fi
  sleep 1
done
echo "[install] version: $(clickhouse-client --query 'SELECT version()')"
echo "[install] RAM ClickHouse sees: $(clickhouse-client --query "SELECT formatReadableSize(getSetting('max_memory_usage'))")"
