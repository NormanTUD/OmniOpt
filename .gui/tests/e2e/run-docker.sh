#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="${E2E_OUT_DIR:-$ROOT/e2e-artifacts}"
HEADED=0
CI_MODE=0
PLAY_ARGS=()
BUILD_ARGS=()

for arg in "$@"; do
	case "$arg" in
		--headed) HEADED=1; PLAY_ARGS+=("$arg") ;;
		--ci) CI_MODE=1 ;;
		--no-cache) BUILD_ARGS+=("--no-cache") ;;
		*) PLAY_ARGS+=("$arg") ;;
	esac
done

mkdir -p "$OUT"
if [ "${E2E_SKIP_BUILD:-0}" != "1" ]; then
	docker build "${BUILD_ARGS[@]}" -t omniopt-e2e -f "$ROOT/tests/e2e/Dockerfile" "$ROOT"
fi

RUN_ARGS=(--rm -v "$OUT:/out")
if [ "$CI_MODE" = "1" ]; then
	RUN_ARGS+=(-e CI=1)
fi
if [ "$HEADED" = "1" ]; then
	VNC_PORT="${E2E_VNC_PORT:-6080}"
	RUN_ARGS+=(-e E2E_HEADED=1 -e "E2E_HOST_VNC_PORT=${VNC_PORT}" -p "${VNC_PORT}:6080")
	echo "Headed browser view: http://localhost:${VNC_PORT}/vnc.html?autoconnect=1&resize=scale"
fi

docker run "${RUN_ARGS[@]}" omniopt-e2e "${PLAY_ARGS[@]}"
