#!/usr/bin/env bash
# Genererer v2.0 JSON-templates for alle 13 standard 1920-skjema frå referansebileta i data/schema_samples/
# Utmappe: templates/newtemp1920/<vernr>/
# Bruk:
#   ./scripts/generate_templates.sh [vernr]
#   PROVIDER=google MODEL=gemini-4-hydrogen ./scripts/generate_templates.sh v2.1

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

VERNR="${1:-v2.0}"
PROVIDER="${PROVIDER:-google}"
MODEL="${MODEL:-gemini-4-hydrogen}"
OUT_DIR="templates/newtemp1920/${VERNR}"
SAMPLES="data/schema_samples"

if [[ -x ".venv/bin/python" ]]; then
  PY=".venv/bin/python"
elif [[ -x "/home/arne/prosjekt/census1920/.venv/bin/python" ]]; then
  PY="/home/arne/prosjekt/census1920/.venv/bin/python"
else
  PY="python3"
fi

export PYTHONPATH="${ROOT_DIR}/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT_DIR"

echo "Genererer 13 JSON-templates til ${OUT_DIR} med ${PROVIDER}:${MODEL} ..."

# 1. 01hovedliste_by
$PY -m py_scripts.census1920 generate-template \
  "$SAMPLES/by/01hovedliste/0204_s1_no-a1450-ft10101601271034.jpg" \
  "$SAMPLES/by/01hovedliste/0204_s2_no-a1450-ft10101601271035.jpg" \
  --id 01hovedliste_by --niva 01hovedliste --omrade by \
  --skjemanavn "Hovedliste (by)" --oppslag side_1 side_2 \
  --provider "$PROVIDER" --model "$MODEL" \
  --out "$OUT_DIR/01hovedliste_by.json"

# 2. 01hovedliste_land
$PY -m py_scripts.census1920 generate-template \
  "$SAMPLES/land/01hovedliste/0431_s1_no-a1450-fs10101705021234.jpg" \
  "$SAMPLES/land/01hovedliste/0431_s2_3_no-a1450-fs10101705021235.jpg" \
  "$SAMPLES/land/01hovedliste/0431_s4_no-a1450-fs10101705021236.jpg" \
  --id 01hovedliste_land --niva 01hovedliste --omrade land \
  --skjemanavn "Hovedliste (herred / land)" --oppslag side_1 side_2_3 side_4 \
  --provider "$PROVIDER" --model "$MODEL" \
  --out "$OUT_DIR/01hovedliste_land.json"

# 3. 02kretsliste_by
$PY -m py_scripts.census1920 generate-template \
  "$SAMPLES/by/02kretsliste/0204_s1_no-a1450-ft10101601271036.jpg" \
  "$SAMPLES/by/02kretsliste/0204_s2_3_no-a1450-ft10101601271037.jpg" \
  "$SAMPLES/by/02kretsliste/0204_s4_no-a1450-ft10101601271038.jpg" \
  --id 02kretsliste_by --niva 02kretsliste --omrade by \
  --skjemanavn "Kretsliste (by)" --oppslag side_1 side_2_3 side_4 \
  --provider "$PROVIDER" --model "$MODEL" \
  --out "$OUT_DIR/02kretsliste_by.json"

# 4. 02kretsliste_land
$PY -m py_scripts.census1920 generate-template \
  "$SAMPLES/land/02kretsliste/0431_s1_no-a1450-fs10101705021237.jpg" \
  "$SAMPLES/land/02kretsliste/0431_s2_3_no-a1450-fs10101705021238.jpg" \
  "$SAMPLES/land/02kretsliste/2012_s4_no-a1450-fs10131706080084.jpg" \
  --id 02kretsliste_land --niva 02kretsliste --omrade land \
  --skjemanavn "Kretsliste (herred / land)" --oppslag side_1 side_2_3 side_4 \
  --provider "$PROVIDER" --model "$MODEL" \
  --out "$OUT_DIR/02kretsliste_land.json"

# 5. 03husliste_by
$PY -m py_scripts.census1920 generate-template \
  "$SAMPLES/by/03husliste/0204_s4_1_no-a1450-fs11217090406845.jpg" \
  "$SAMPLES/by/03husliste/0204_s2_3_no-a1450-fs11217090406846.jpg" \
  --id 03husliste_by --niva 03husliste --omrade by \
  --skjemanavn "Husliste (by)" --oppslag oppslag_4_1 oppslag_2_3 \
  --provider "$PROVIDER" --model "$MODEL" \
  --out "$OUT_DIR/03husliste_by.json"

# 6. 04hushaldsliste_by
$PY -m py_scripts.census1920 generate-template \
  "$SAMPLES/by/04hushaldsliste/0202_s4_1_no-a1450-fs10171811849680.jpg" \
  "$SAMPLES/by/04hushaldsliste/0202_s2_3_no-a1450-fs10171811849681.jpg" \
  --id 04hushaldsliste_by --niva 04hushaldsliste --omrade by \
  --skjemanavn "Husholdningsliste (by)" --oppslag oppslag_4_1 oppslag_2_3 \
  --provider "$PROVIDER" --model "$MODEL" \
  --out "$OUT_DIR/04hushaldsliste_by.json"

# 7. 04husoghushald_land
$PY -m py_scripts.census1920 generate-template \
  "$SAMPLES/land/04husoghushald/0431_s4_1_no-a1450-fs10171711152326.jpg" \
  "$SAMPLES/land/04husoghushald/0431_s2_3_no-a1450-fs10171711152327.jpg" \
  --id 04husoghushald_land --niva 04husoghushald --omrade land \
  --skjemanavn "Hus- og husholdningsliste (herred / land)" --oppslag oppslag_4_1 oppslag_2_3 \
  --provider "$PROVIDER" --model "$MODEL" \
  --out "$OUT_DIR/04husoghushald_land.json"

# 8. 05personseddel_by
$PY -m py_scripts.census1920 generate-template \
  "$SAMPLES/by/05personseddel/0204_s1_no-a1450-fs10761728900001.jpg" \
  "$SAMPLES/by/05personseddel/0204_s2_no-a1450-fs10761728900002.jpg" \
  --id 05personseddel_by --niva 05personseddel --omrade by \
  --skjemanavn "Personseddel (by)" --oppslag side_1 side_2 \
  --provider "$PROVIDER" --model "$MODEL" \
  --out "$OUT_DIR/05personseddel_by.json"

# 9. 05personseddel_land
$PY -m py_scripts.census1920 generate-template \
  "$SAMPLES/land/05personseddel/0431_s1_no-a1450-fs10771817022921.jpg" \
  "$SAMPLES/land/05personseddel/0431_s2_no-a1450-fs10771817022922.jpg" \
  --id 05personseddel_land --niva 05personseddel --omrade land \
  --skjemanavn "Personseddel (herred / land standard)" --oppslag side_1 side_2 \
  --provider "$PROVIDER" --model "$MODEL" \
  --out "$OUT_DIR/05personseddel_land.json"

# 10. 05personseddel_land_nord
$PY -m py_scripts.census1920 generate-template \
  "$SAMPLES/land/05personseddel/2012_s1_nord_no-a1450-fs10151708868041.jpg" \
  "$SAMPLES/land/05personseddel/2012_s2_nord17_no-a1450-fs10151708868042.jpg" \
  --id 05personseddel_land_nord --niva 05personseddel --omrade land \
  --skjemanavn "Personseddel (Nord-Norge / Hedmark med 17a/17b)" --oppslag side_1 side_2 \
  --provider "$PROVIDER" --model "$MODEL" \
  --out "$OUT_DIR/05personseddel_land_nord.json"

# 11. 07skipsliste
$PY -m py_scripts.census1920 generate-template \
  "$SAMPLES/felles/07skipsliste/2001_s1_URN_NBN_no-a1450-fs10101708292003.jpg" \
  "$SAMPLES/felles/07skipsliste/2001_s2_3_URN_NBN_no-a1450-fs10101708292004.jpg" \
  --id 07skipsliste --niva 07skipsliste --omrade felles \
  --skjemanavn "Skipsliste (felles)" --oppslag side_1 side_2_3 \
  --provider "$PROVIDER" --model "$MODEL" \
  --out "$OUT_DIR/07skipsliste.json"

# 12. 08korrespondanse
$PY -m py_scripts.census1920 generate-template \
  "$SAMPLES/felles/08korrespondanse/0603_brev_no-a1450-ft10101601281194.jpg" \
  --id 08korrespondanse --niva 08korrespondanse --omrade felles \
  --skjemanavn "Korrespondanse (felles)" --oppslag standard \
  --provider "$PROVIDER" --model "$MODEL" \
  --out "$OUT_DIR/08korrespondanse.json"

# 13. 09sammendrag
$PY -m py_scripts.census1920 generate-template \
  "$SAMPLES/land/09sammendrag/0431_ark_no-a1450-fs10101705021232.jpg" \
  --id 09sammendrag --niva 09sammendrag --omrade felles \
  --skjemanavn "Sammendrag / kontrollstrimmel (felles)" --oppslag standard \
  --provider "$PROVIDER" --model "$MODEL" \
  --out "$OUT_DIR/09sammendrag.json"

echo "Ferdig! Validerer alle genererte templates i ${OUT_DIR}:"
$PY -m py_scripts.census1920 validate --templates-dir "$OUT_DIR"
