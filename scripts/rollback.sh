#!/usr/bin/env bash
set -euo pipefail

APP_DIR="${1:-/www/app/django/erp/staging/erp-langgraph}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/deploy_common.sh"

cd "${APP_DIR}"
if [ ! -f .previous_sha ] || ! read -r previous_sha < .previous_sha ||
   ! [[ "${previous_sha}" =~ ^[0-9a-f]{40}$ ]]; then
  echo "ERROR: No valid previous release recorded in .previous_sha." >&2
  exit 1
fi

echo ">>> Restoring release ${previous_sha}..."
if use_docker_compose; then
  docker image inspect "${PREVIOUS_IMAGE}" > /dev/null
  previous_image_sha="$(image_revision "${PREVIOUS_IMAGE}")"
  if [ -n "${previous_image_sha}" ] && [ "${previous_image_sha}" != "${previous_sha}" ]; then
    echo "ERROR: The rollback image does not match .previous_sha." >&2
    exit 1
  fi
  rollback_config="$(mktemp -d)"
  trap 'rm -r -- "${rollback_config}"' EXIT
  git show "${previous_sha}:docker-compose.yml" > "${rollback_config}/docker-compose.yml"
  cat > "${rollback_config}/rollback.yml" <<EOF
services:
  ${CONTAINER_NAME}:
    image: ${CURRENT_IMAGE}
EOF
  docker image tag "${PREVIOUS_IMAGE}" "${CURRENT_IMAGE}"
  "${COMPOSE[@]}" --project-directory "${PWD}" \
    -f "${rollback_config}/docker-compose.yml" -f "${rollback_config}/rollback.yml" \
    up -d --no-build --force-recreate --remove-orphans
  wait_until_ready "${previous_image_sha}"
elif [ -f /etc/systemd/system/erp-langgraph.service ]; then
  git checkout --detach "${previous_sha}"
  if [ -d .venv ]; then
    ./.venv/bin/pip install --no-cache-dir -r requirements.txt
    ./.venv/bin/pip check
  fi
  sudo systemctl restart erp-langgraph.service
  wait_until_ready
else
  echo "ERROR: Neither Docker Compose nor erp-langgraph.service found." >&2
  exit 1
fi

record_revision .deployed_sha "${previous_sha}"
echo ">>> Rollback completed."
