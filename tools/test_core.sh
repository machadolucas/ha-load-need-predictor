#!/usr/bin/env bash
# Run the tests on another Home Assistant release: tools/test_core.sh 2026.11.0 | latest
#
# uv.lock holds the release we develop on. The test plugin always pins an older
# Core, and that Core's versions of shared libraries, so both are overridden here
# with what the tested release itself pins.
set -euo pipefail
cd "$(dirname "$0")/.."
release=${1:?usage: tools/test_core.sh <release>|latest}
env=$(mktemp -d)/venv
trap 'rm -rf "$(dirname "$env")"' EXIT

uv venv -q --python 3.14.10 "$env"
export VIRTUAL_ENV=$env
[ "$release" = latest ] && core=homeassistant || core="homeassistant==$release"
uv pip install -q --no-config --no-deps "$core"
version=$("$env/bin/python" -c 'from importlib.metadata import version; print(version("homeassistant"))')
{
  echo "homeassistant==$version"
  grep -iE '^(sqlalchemy|habluetooth)==' "$env"/lib/python*/site-packages/homeassistant/package_constraints.txt
} > "$env/overrides.txt"
uv pip install -q --no-config --group dev --overrides "$env/overrides.txt"

echo "Testing on Home Assistant $version"
"$env/bin/python" -m pytest -p no:cacheprovider "${@:2}"
