#!/usr/bin/env bash
set -euo pipefail

APP_DIR="${1:-/www/app/django/erp/staging/erp-langgraph}"
BRANCH="${2:-master}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/deploy_common.sh"

cd "${APP_DIR}"
if [ ! -f .deployed_sha ]; then
  record_revision .deployed_sha "$(git rev-parse HEAD)"
fi
read -r previous_sha < .deployed_sha
if [ "${SKIP_GIT_SYNC:-0}" != "1" ]; then
  if [ -n "${APP_GIT_SHA:-}" ]; then
    git fetch origin "${APP_GIT_SHA}" || git fetch origin "${BRANCH}"
    git checkout --detach "${APP_GIT_SHA}"
  else
    git fetch origin "${BRANCH}"
    git checkout --detach FETCH_HEAD
  fi
fi

checkout_sha="$(git rev-parse HEAD)"
if [ "${APP_GIT_SHA:-${checkout_sha}}" != "${checkout_sha}" ]; then
  echo "ERROR: Checked-out commit does not match the requested release." >&2
  exit 1
fi
export APP_GIT_SHA="${checkout_sha}"
echo ">>> Deploying FastPrint ERP AI Orchestrator at ${APP_GIT_SHA}..."

if [ ! -f .env ]; then
  echo "WARNING: .env file not found in ${APP_DIR}. Creating from .env.example..."
  cp .env.example .env
  echo "Please configure ${APP_DIR}/.env before starting the service."
fi

if use_docker_compose; then
  active_image="$(docker inspect --format '{{.Image}}' "${CONTAINER_NAME}" 2>/dev/null || true)"
  if [ -n "${active_image}" ] && ! health_is_ready; then
    echo ">>> Active container is not ready. Preserving the previous rollback image."
    active_image=""
  fi

  echo ">>> Building the new image before restarting..."
  "${COMPOSE[@]}" build --pull
  new_image="$(docker image inspect --format '{{.Id}}' "${CURRENT_IMAGE}")"
  if [ -n "${active_image}" ] && [ "${active_image}" != "${new_image}" ]; then
    docker image tag "${active_image}" "${PREVIOUS_IMAGE}"
    active_sha="$(image_revision "${active_image}")"
    record_revision .previous_sha "${active_sha:-${previous_sha}}"
  fi

  "${COMPOSE[@]}" up -d --no-build --remove-orphans
  "${COMPOSE[@]}" ps
  if ! wait_until_ready "${APP_GIT_SHA}"; then
    echo "Run scripts/rollback.sh to restore the previous image." >&2
    exit 1
  fi
elif [ -f /etc/systemd/system/erp-langgraph.service ]; then
  echo ">>> Native systemd detected. Updating dependencies and restarting..."
  if [ -d .venv ]; then
    ./.venv/bin/pip install --no-cache-dir --no-deps -r requirements.txt
    ./.venv/bin/pip check
  fi
  if [ "${previous_sha}" != "${APP_GIT_SHA}" ]; then
    record_revision .previous_sha "${previous_sha}"
  fi
  sudo systemctl restart erp-langgraph.service
  sudo systemctl status erp-langgraph.service --no-pager
  wait_until_ready
else
  echo "ERROR: Neither Docker Compose nor erp-langgraph.service found." >&2
  exit 1
fi

record_revision .deployed_sha "${APP_GIT_SHA}"
echo ">>> Deployment completed."
