#!/usr/bin/env bash
# All checks of this project as one command, so every session, agent and CI checks the same way.
#   tools/verify.sh         unit tests, run whenever work counts as done
#   tools/verify.sh full    also rebuilds the image and checks the Compose files, before a pull request
# On Windows, run it in Git Bash. Docker must be running. No database or .env is needed.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-fast}

if [ "$mode" = full ]; then
    docker compose --profile tools config --quiet
    COMPOSE_PATH_SEPARATOR=: COMPOSE_FILE=docker-compose.yml:docker-compose.gpu.yml \
        docker compose --profile tools config --quiet
    docker compose build --quiet tests
fi

docker compose run --rm -T tests
echo "All checks passed ($mode)."
