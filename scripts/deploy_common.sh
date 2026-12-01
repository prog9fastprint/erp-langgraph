#!/usr/bin/env bash
# Shared deploy and rollback commands. Source after changing to the app directory.

CONTAINER_NAME=erp-ai-orchestrator
CURRENT_IMAGE=erp-ai-orchestrator:current
PREVIOUS_IMAGE=erp-ai-orchestrator:previous
HEALTH_BASE_URL="${HEALTH_BASE_URL:-http://127.0.0.1:8002}"

use_docker_compose() {
  command -v docker > /dev/null 2>&1 || return 1
  if docker compose version > /dev/null 2>&1; then
    COMPOSE=(docker compose)
  elif command -v docker-compose > /dev/null 2>&1; then
    COMPOSE=(docker-compose)
  else
    return 1
  fi
}

health_is_ready() {
  local expected_revision="${1:-}"
  local health_response
  health_response="$(curl -fsS --max-time 5 "${HEALTH_BASE_URL}/health" 2>/dev/null)" || return 1
  if [ -n "${expected_revision}" ]; then
    grep -Eq "\"revision\"[[:space:]]*:[[:space:]]*\"${expected_revision}\"" <<< "${health_response}" || return 1
  fi
  curl -fsS --max-time 5 "${HEALTH_BASE_URL}/health/ready" > /dev/null 2>&1
}

wait_until_ready() {
  local expected_revision="${1:-}"
  local attempt
  for attempt in {1..15}; do
    if health_is_ready "${expected_revision}"; then
      echo ">>> /health and /health/ready passed."
      return 0
    fi
    echo "Waiting for service readiness (${attempt}/15)..."
    sleep 2
  done
  echo "ERROR: Service did not pass liveness, readiness, or revision checks." >&2
  return 1
}

image_revision() {
  local env_lines
  env_lines="$(docker image inspect --format '{{range .Config.Env}}{{println .}}{{end}}' "$1")"
  awk -F= '$1 == "APP_GIT_SHA" && $2 ~ /^[0-9a-f]{40}$/ { rev = $2 } END { if (rev != "") print rev }' <<< "${env_lines}"
}

record_revision() {
  local file="$1"
  local revision="$2"
  local temporary
  [[ "${revision}" =~ ^[0-9a-f]{40}$ ]] || return 1
  temporary="$(mktemp "${file}.XXXXXX")"
  printf '%s\n' "${revision}" > "${temporary}"
  mv "${temporary}" "${file}"
}
