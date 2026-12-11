#!/usr/bin/env bash
# Valida un PR de entrega SIN ejecutar el código del participante.
#
#   BASE_SHA=<sha base del PR> AUTHOR=<login del autor> scripts/check-submission.sh
#
# Reglas: el PR solo toca submissions/<AUTHOR>/, ahí hay un train.py que compila y nada pesa
# demasiado. Así un PR no puede cambiar runner.py, los workflows ni la entrega de otra persona.
set -euo pipefail

MAX_FILE_BYTES=200000
MAX_DIR_BYTES=1000000

fail() {
  echo "::error::$*"
  exit 1
}

[[ "$AUTHOR" =~ ^[A-Za-z0-9-]+$ ]] || fail "login inesperado: $AUTHOR"

# Tres puntos: solo lo que cambió el PR desde que se separó de main (aunque main haya avanzado).
mapfile -t files < <(git diff --name-only "$BASE_SHA...HEAD")
((${#files[@]} > 0)) || fail "El PR no cambia ningún archivo."

for f in "${files[@]}"; do
  [[ "$f" =~ ^submissions/([^/]+)/ ]] || fail "Solo se pueden cambiar archivos dentro de submissions/$AUTHOR/ (cambia: $f)"
  dir="${BASH_REMATCH[1]}"
  # Los logins de GitHub no distinguen mayúsculas.
  [[ "${dir,,}" == "${AUTHOR,,}" ]] || fail "La carpeta debe ser submissions/$AUTHOR/ (cambia: $f)"
done

dir="submissions/$(printf '%s\n' "${files[@]}" | cut -d/ -f2 | head -1)"
[[ -f "$dir/train.py" ]] || fail "Falta $dir/train.py"
[[ ! -L "$dir" ]] || fail "$dir no puede ser un enlace simbólico"
if find "$dir" -type l | grep -q .; then fail "No se permiten enlaces simbólicos en $dir"; fi
while IFS= read -r f; do
  size=$(stat -c %s "$f")
  ((size <= MAX_FILE_BYTES)) || fail "$f pesa $size bytes (máximo $MAX_FILE_BYTES)"
done < <(find "$dir" -type f)
total=$(du -sb "$dir" | cut -f1)
((total <= MAX_DIR_BYTES)) || fail "$dir pesa $total bytes (máximo $MAX_DIR_BYTES)"

# Compilar no ejecuta el código: solo detecta errores de sintaxis antes del merge.
python3 -m py_compile "$dir/train.py" || fail "$dir/train.py tiene errores de sintaxis"
echo "OK: $dir"
