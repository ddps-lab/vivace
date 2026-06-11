#!/usr/bin/env bash
# Native MobilityDB install on Ubuntu 24.04 (no Docker), matching the Docker
# rehearsal stack closely: PostgreSQL 16 + PostGIS 3.x + MobilityDB 1.3.
set -euo pipefail

MOBDB_TAG="${MOBDB_TAG:-v1.3.0}"

echo "[install] base packages"
export DEBIAN_FRONTEND=noninteractive
sudo apt-get update -y
sudo apt-get install -y \
  curl ca-certificates gnupg lsb-release build-essential cmake git unzip \
  libgeos-dev libgeos++-dev libproj-dev libjson-c-dev libgsl-dev libxml2-dev \
  python3 python3-venv python3-psycopg2

if ! command -v aws >/dev/null 2>&1; then
  echo "[install] AWS CLI v2"
  cd /tmp
  rm -rf aws awscliv2.zip
  curl -fsSL "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o awscliv2.zip
  unzip -q awscliv2.zip
  sudo ./aws/install --update
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "[install] uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi

echo "[install] PGDG apt repo"
sudo install -d /usr/share/postgresql-common/pgdg
sudo curl -fsSL -o /usr/share/postgresql-common/pgdg/apt.postgresql.org.asc \
  https://www.postgresql.org/media/keys/ACCC4CF8.asc
echo "deb [signed-by=/usr/share/postgresql-common/pgdg/apt.postgresql.org.asc] https://apt.postgresql.org/pub/repos/apt $(lsb_release -cs)-pgdg main" \
  | sudo tee /etc/apt/sources.list.d/pgdg.list >/dev/null
sudo apt-get update -y
sudo apt-get install -y postgresql-16 postgresql-client-16 postgresql-server-dev-16 postgresql-16-postgis-3

echo "[install] build MobilityDB ${MOBDB_TAG}"
cd /tmp
sudo rm -rf MobilityDB
git clone --depth 1 --branch "${MOBDB_TAG}" https://github.com/MobilityDB/MobilityDB.git
cd MobilityDB
mkdir -p build
cd build
cmake .. >/tmp/mobdb_cmake.log 2>&1
make -j"$(nproc)" >/tmp/mobdb_make.log 2>&1
sudo make install >/tmp/mobdb_install.log 2>&1

echo "[install] tune PostgreSQL"
PGCONF_D=/etc/postgresql/16/main/conf.d
sudo install -d "$PGCONF_D"
sudo tee "$PGCONF_D/zz-vivace-mobdb.conf" >/dev/null <<'CONF'
shared_preload_libraries = 'postgis-3'
listen_addresses = 'localhost'
shared_buffers = 8GB
work_mem = 256MB
maintenance_work_mem = 2GB
max_parallel_workers_per_gather = 4
max_parallel_workers = 4
checkpoint_timeout = 30min
max_wal_size = 16GB
CONF

sudo systemctl restart postgresql
sudo systemctl enable postgresql

echo "[install] enable extension"
sudo -u postgres psql -v ON_ERROR_STOP=1 -d postgres -c "CREATE EXTENSION IF NOT EXISTS mobilitydb CASCADE;"
sudo -u postgres psql -v ON_ERROR_STOP=1 -d postgres -c "ALTER USER postgres PASSWORD 'postgres';"

echo "[install] versions"
sudo -u postgres psql -d postgres -tA -c \
  "SELECT 'PostgreSQL '||current_setting('server_version'); \
   SELECT extname||' '||extversion FROM pg_extension WHERE extname IN ('postgis','mobilitydb') ORDER BY extname;"
echo "[install] DONE"
