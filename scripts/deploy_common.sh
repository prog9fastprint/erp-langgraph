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

_http_get() {
  local url="$1"
  local body=""
  if command -v curl > /dev/null 2>&1; then
    body="$(curl -fsS --max-time 5 "${url}" 2>/dev/null || true)"
    if [ -n "${body}" ]; then
      printf '%s\n' "${body}"
      return 0
    fi
  fi
  if command -v python3 > /dev/null 2>&1; then
    body="$(python3 -c 'import sys, urllib.request; print(urllib.request.urlopen(sys.argv[1], timeout=5).read().decode("utf-8"))' "${url}" 2>/dev/null || true)"
    if [ -n "${body}" ]; then
      printf '%s\n' "${body}"
      return 0
    fi
  fi
  return 1
}

health_is_ready() {
  local expected_revision="${1:-}"
  local health_response
  health_response="$(_http_get "${HEALTH_BASE_URL}/health")" || return 1
  if [ -n "${expected_revision}" ]; then
    grep -Eq "\"revision\"[[:space:]]*:[[:space:]]*\"${expected_revision}\"" <<< "${health_response}" || return 1
  fi
  _http_get "${HEALTH_BASE_URL}/health/ready" > /dev/null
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
  echo "Diagnostics: /health=$(_http_get "${HEALTH_BASE_URL}/health" || echo 'unreachable')" >&2
  echo "Diagnostics: /health/ready=$(_http_get "${HEALTH_BASE_URL}/health/ready" || echo 'unreachable')" >&2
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
