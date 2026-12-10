#!/usr/bin/env bash
# Imprime (JSON) los usuarios cuyas entregas cambiaron entre BEFORE y HEAD.
#
#   BEFORE=<sha> scripts/changed-submissions.sh        # push: github.event.before
#   ONLY_USER=<usuario> scripts/changed-submissions.sh # re-ejecución manual
#
# Los nombres de directorio los controla quien abre el PR: se validan con una regex estricta
# y nunca se interpolan en código. Solo cuentan los directorios que siguen teniendo train.py
# (si alguien borra su entrega, no se corre nada).
set -euo pipefail

MAX_USERS="${MAX_USERS:-20}"
EMPTY_TREE=$(git hash-object -t tree /dev/null)

if [[ -n "${ONLY_USER:-}" ]]; then
  candidates="$ONLY_USER"
else
  base="${BEFORE:-}"
  # Primer push (BEFORE = 000…0) o force-push (BEFORE ya no existe en la historia).
  if [[ -z "$base" || "$base" =~ ^0+$ ]] || ! git cat-file -e "${base}^{commit}" 2>/dev/null; then
    if git rev-parse -q --verify HEAD^ >/dev/null; then base=HEAD^; else base=$EMPTY_TREE; fi
    echo "BEFORE no utilizable; comparando contra $base" >&2
  fi
  candidates=$(git diff --name-only "$base" HEAD -- submissions/ | cut -d/ -f2 | sort -u)
fi

users=()
while IFS= read -r u; do
  [[ -z "$u" ]] && continue
  if [[ ! "$u" =~ ^[A-Za-z0-9-]+$ ]]; then
    echo "omitido (nombre inválido): $(printf '%q' "$u")" >&2
    continue
  fi
  if [[ ! -f "submissions/$u/train.py" ]]; then
    echo "omitido (sin train.py): $u" >&2
    continue
  fi
  users+=("$u")
done <<<"$candidates"

if ((${#users[@]} > MAX_USERS)); then
  echo "Demasiadas entregas en un push (${#users[@]} > $MAX_USERS); se corren las primeras $MAX_USERS" >&2
  users=("${users[@]:0:MAX_USERS}")
fi

if ((${#users[@]} == 0)); then
  echo '[]'
else
  printf '%s\n' "${users[@]}" | jq -R . | jq -sc .
fi
