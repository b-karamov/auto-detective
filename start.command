#!/bin/zsh
set -eu
cd "$(dirname "$0")"
if [[ ! -x .play/bin/python ]]; then
    if command -v python3.12 >/dev/null; then
        python3.12 -m venv .play
    else
        python3 -m venv .play
    fi
fi
# При повторном запуске используем установленные зависимости.
if ! .play/bin/python - <<'PY'
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
for entry in Path("03_final/requirements.txt").read_text().splitlines():
    if not entry or entry.startswith("#"):
        continue
    name, expected = entry.split("==")
    try:
        if version(name) != expected:
            raise SystemExit(1)
    except PackageNotFoundError:
        raise SystemExit(1)
PY
then
    .play/bin/python -m pip install -r 03_final/requirements.txt
fi
echo "Откройте http://127.0.0.1:${DETECTIVE_PORT:-8717} после загрузки модели"
exec .play/bin/python -u app.py
