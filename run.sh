#!/usr/bin/env bash
# Uruchamia aplikacje (macOS / Linux). Pierwszy start: tworzy .venv i instaluje zaleznosci (kilka minut).
# Uzycie: bash run.sh          - start aplikacji
#         bash run.sh setup    - tylko instalacja
#         bash run.sh update   - ponowna instalacja zaleznosci
set -e
cd "$(dirname "$0")"

PY=""
for c in python3 python; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then
  echo "Nie znaleziono Pythona 3.10+. Zainstaluj z https://www.python.org/downloads/ i uruchom ponownie."
  exit 1
fi

[ -x .venv/bin/python ] || { echo "Tworze srodowisko wirtualne .venv ..."; "$PY" -m venv .venv; }
if [ "${1:-}" = "update" ]; then rm -f .venv/.installed; fi
if [ ! -f .venv/.installed ]; then
  echo "Instaluje zaleznosci - to moze potrwac kilka minut ..."
  .venv/bin/python -m pip install --upgrade pip -q
  .venv/bin/python -m pip install -r requirements.txt
  touch .venv/.installed
fi
if [ "${1:-}" = "setup" ]; then exit 0; fi

mkdir -p "$HOME/.streamlit"
[ -f "$HOME/.streamlit/credentials.toml" ] || printf '[general]\nemail = ""\n' > "$HOME/.streamlit/credentials.toml"
exec .venv/bin/python -m streamlit run src/app_st.py --server.address localhost
