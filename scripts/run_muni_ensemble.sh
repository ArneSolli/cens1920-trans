#!/usr/bin/env bash
# Køyr 3-av-5 parallell ensemble-transkribering + samrøyst for alle kommunar under
# /scan2/cens/daimg/1920/muni (700 kommunar).
#
# Standard: to-fase køyring (--cities-first):
#   Fase 1: Berre kretslister + samandrag for alle byar (xx01-xx09)
#   Fase 2: Resten (landsbygda + by-hovudlister + samandrag), med full resume i same fylke_XX-mapper.
#
# Nivå-modus:
#   Standard:         01hovedliste, 02kretsliste, 01_02_blanda og 09sammendrag
#   --skipsliste:     Køyrer berre 07skipsliste (eige løp)
#   --other-levels:   Køyrer 03husliste, 04hushaldsliste, 03_04_by_blanda, 04husoghushald, 05personseddel
#                     (STANDARD MAKS: 100 bilete! Bruk --no-limit eller --limit N for å overstyre)
#   --all-lists:      Køyrer alle nivå unntatt 07skipsliste og 10kart
#                     (STANDARD MAKS: 100 bilete med mindre --no-limit er sett)
#
# Døme:
#   ./scripts/run_muni_ensemble.sh --dry-run
#   ./scripts/run_muni_ensemble.sh --cities-only              # Byar først (krets + samandrag)
#   ./scripts/run_muni_ensemble.sh --skipsliste               # Skipslister særskild
#   ./scripts/run_muni_ensemble.sh --other-levels             # Hus/hushald/person (maks 100 bilete)
#   ./scripts/run_muni_ensemble.sh --other-levels --no-limit  # Overstyr maksgrensa og køyr alle
#   ./scripts/run_muni_ensemble.sh --county 01 02
#   ./scripts/run_muni_ensemble.sh --knr 0202 1555

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON="${CENS1920_PYTHON:-${PROJECT_ROOT}/.venv/bin/python}"
if [[ ! -x "${PYTHON}" ]]; then
  PYTHON="$(command -v python3)"
fi

DATA_ROOT="${MUNI_DATA_ROOT:-/scan2/cens/daimg/1920/muni}"
OUT_ROOT="${MUNI_OUT_DIR:-${PROJECT_ROOT}/data/batch_runs/muni_ensemble}"
VOTES="${MUNI_VOTES:-3}"
CLASSIFIER="${MUNI_CLASSIFIER:-hybrid}"
CLASSIFY_WORKERS="${MUNI_CLASSIFY_WORKERS:-8}"

# Standard 4-modell-pool i sky (3 ulike modellfamiliar: GLM, Qwen, Kimi; kan overstyrast med --target).
# NTNU_API_KEY har maks 10 samtidige kall totalt -> 4 + 3 + 2 = 9 (trygt under grensa).
# Lokal ollama:gemma4:12b er kommentert ut som standard fordi den ofte heng i ~60s og kuttar JSON på
# tette kretslistetabellar (56% feilrate i fylke_01); kommenter inn att for t.d. korte personsedlar.
TARGETS=(
  "kix:uib/glm-5.3-flash@6"
  "ntnu:ntnu/Qwen/Qwen3.8-27B-FP8-instant@4"
  "ntnu:ntnu/moonshotai/Kimi-K2.6-instant@3"
  "ntnu:ntnu/zai-org/GLM-5.3-Flash@2"
  # "ollama:gemma4:12b@1"
)

LEVEL_MODE="default"        # default | skipsliste | other-levels | all-lists
INCLUDE_SAMMENDRAG=1
ORDER_MODE="cities-first"   # cities-first | cities-only | rural-only | all
DRY_RUN=0
CLASSIFY_ONLY=0
NO_RESUME=0
RETRY_ERRORS=0
SKIP_MISSING_MODELS=0
LIMIT=""
NO_LIMIT=0
LIMIT_PER_FOLDER=""
CUSTOM_TARGETS=()
FILTER_COUNTIES=()
FILTER_KNRS=()

usage() {
  cat <<'EOF'
Bruk: ./scripts/run_muni_ensemble.sh [val]

Val:
  --root DIR              Rotmappe (standard: /scan2/cens/daimg/1920/muni)
  --out-dir DIR           Målmappe for resultat og loggar (standard: data/batch_runs/muni_ensemble)
  --votes N               Antal ulike modellar per side (standard: 3)
  --classifier MODE       hybrid | visual | llm | none (standard: hybrid)
  --cities-first          Køyr alle by-kretslister først, deretter landsbygda + hovudlister (STANDARD)
  --cities-only           Køyr berre kretslister for byar (xx01-xx09)
  --rural-only            Køyr berre landsbygda (xx10-xx99)
  --no-cities-first       Køyr alle kommunar fylke for fylke i éin runde (utan by-prioritering)
  --skipsliste            Køyr berre 07skipsliste (eige separat løp)
  --other-levels          Køyr hushald, husliste, hus+hushald og personseddel (STANDARD MAKS: 100 bilete!)
  --all-lists             Ta med alle lister (unntatt 07skipsliste og 10kart; STANDARD MAKS: 100 bilete!)
  --no-sammendrag         Ekskluder 09sammendrag frå standard- eller all-lists-køyringa
  --include-sammendrag    Ta med 09sammendrag (på som standard)
  --limit N               Maks bilete per fylke/køyring (standard 100 for --other-levels/--all-lists)
  --no-limit              Overstyr 100-biletsgrensa og køyr ALLE bilete i --other-levels/--all-lists
  --limit-per-folder N    Maks bilete per kommunemappe (for stratifisert test)
  --county FF [FF ...]    Køyr berre utvalde 2-sifra fylke (t.d. --county 01 02 20)
  --knr KNR [KNR ...]     Køyr berre utvalde 4-sifra kommunar (t.d. --knr 0202 1555)
  --target SPEC           Overstyr modell-pool (kan gjentakast)
  --classify-only         Køyr berre rask CPU-klassifisering + sekvenskontroll utan LLM
  --dry-run               Vis oversikt og køyreplan utan å kalle LLM
  --no-resume             Start på nytt (ikkje hopp over tidlegare ferdige røyster)
  --retry-errors          Prøv tidlegare feila røyster på nytt ved resume
  --skip-missing-models   Fortset sjølv om éin av modellane manglar/er nede
  -h, --help              Vis denne hjelpa
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --root) DATA_ROOT="$2"; shift 2 ;;
    --out-dir) OUT_ROOT="$2"; shift 2 ;;
    --votes) VOTES="$2"; shift 2 ;;
    --classifier) CLASSIFIER="$2"; shift 2 ;;
    --cities-first) ORDER_MODE="cities-first"; shift ;;
    --cities-only) ORDER_MODE="cities-only"; shift ;;
    --rural-only) ORDER_MODE="rural-only"; shift ;;
    --no-cities-first) ORDER_MODE="all"; shift ;;
    --skipsliste) LEVEL_MODE="skipsliste"; ORDER_MODE="all"; shift ;;
    --other-levels) LEVEL_MODE="other-levels"; shift ;;
    --all-lists) LEVEL_MODE="all-lists"; shift ;;
    --no-sammendrag) INCLUDE_SAMMENDRAG=0; shift ;;
    --include-sammendrag) INCLUDE_SAMMENDRAG=1; shift ;;
    --no-limit) NO_LIMIT=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --classify-only) CLASSIFY_ONLY=1; shift ;;
    --no-resume) NO_RESUME=1; shift ;;
    --retry-errors) RETRY_ERRORS=1; shift ;;
    --skip-missing-models) SKIP_MISSING_MODELS=1; shift ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --limit-per-folder) LIMIT_PER_FOLDER="$2"; shift 2 ;;
    --target) CUSTOM_TARGETS+=("$2"); shift 2 ;;
    --county)
      shift
      while [[ $# -gt 0 && ! "$1" =~ ^- ]]; do
        FILTER_COUNTIES+=("$1")
        shift
      done
      ;;
    --knr)
      shift
      while [[ $# -gt 0 && ! "$1" =~ ^- ]]; do
        FILTER_KNRS+=("$1")
        shift
      done
      ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Ukjend parameter: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ ! -x "${PYTHON}" ]]; then
  echo "Feil: Fann ikkje Python i ${PYTHON}" >&2
  exit 1
fi

if [[ ! -d "${DATA_ROOT}" ]]; then
  echo "Feil: Fann ikkje datamappa ${DATA_ROOT}" >&2
  exit 1
fi

if [[ ${#CUSTOM_TARGETS[@]} -gt 0 ]]; then
  TARGETS=("${CUSTOM_TARGETS[@]}")
fi

cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
mkdir -p "${OUT_ROOT}"
LOG_FILE="${OUT_ROOT}/run.log"

# Bygg nivåfilter-argument
LEVEL_ARGS=()
if [[ "${LEVEL_MODE}" == "skipsliste" ]]; then
  LEVEL_ARGS=(--level 07skipsliste)
elif [[ "${LEVEL_MODE}" == "other-levels" ]]; then
  LEVEL_ARGS=(--level 03husliste 04hushaldsliste 03_04_by_blanda 04husoghushald 05personseddel)
  if [[ ${NO_LIMIT} -eq 0 && -z "${LIMIT}" && -z "${LIMIT_PER_FOLDER}" ]]; then
    LIMIT="100"
    echo "[GRENSE] --other-levels brukar standard maks ${LIMIT} bilete (bruk --no-limit for å køyre alle)."
  fi
elif [[ "${LEVEL_MODE}" == "all-lists" ]]; then
  if [[ ${INCLUDE_SAMMENDRAG} -eq 1 ]]; then
    LEVEL_ARGS=(--exclude-level 07skipsliste 10kart)
  else
    LEVEL_ARGS=(--exclude-level 07skipsliste 09sammendrag 10kart)
  fi
  if [[ ${NO_LIMIT} -eq 0 && -z "${LIMIT}" && -z "${LIMIT_PER_FOLDER}" ]]; then
    LIMIT="100"
    echo "[GRENSE] --all-lists brukar standard maks ${LIMIT} bilete (bruk --no-limit for å køyre alle)."
  fi
else
  if [[ ${INCLUDE_SAMMENDRAG} -eq 1 ]]; then
    LEVEL_ARGS=(--level 01hovedliste 02kretsliste 01_02_blanda 09sammendrag)
  else
    LEVEL_ARGS=(--level 01hovedliste 02kretsliste 01_02_blanda)
  fi
fi

# Bygg mål-argument
TARGET_ARGS=()
for t in "${TARGETS[@]}"; do
  TARGET_ARGS+=(--target "${t}")
done

EXTRA_ARGS=()
[[ ${DRY_RUN} -eq 1 ]] && EXTRA_ARGS+=(--dry-run)
[[ ${NO_RESUME} -eq 1 ]] && EXTRA_ARGS+=(--no-resume)
[[ ${RETRY_ERRORS} -eq 1 ]] && EXTRA_ARGS+=(--retry-errors)
[[ ${SKIP_MISSING_MODELS} -eq 1 ]] && EXTRA_ARGS+=(--skip-missing-models)
[[ -n "${LIMIT}" ]] && EXTRA_ARGS+=(--limit "${LIMIT}")
[[ -n "${LIMIT_PER_FOLDER}" ]] && EXTRA_ARGS+=(--limit-per-folder "${LIMIT_PER_FOLDER}")

echo "========================================================================" | tee -a "${LOG_FILE}"
echo "Start: $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "${LOG_FILE}"
echo "Data:  ${DATA_ROOT}" | tee -a "${LOG_FILE}"
echo "Ut:    ${OUT_ROOT}" | tee -a "${LOG_FILE}"
echo "Nivå:  ${LEVEL_ARGS[*]}" | tee -a "${LOG_FILE}"
echo "Modus: ${ORDER_MODE}" | tee -a "${LOG_FILE}"
echo "Røyst: ${VOTES} av ${#TARGETS[@]} modellar (${TARGETS[*]})" | tee -a "${LOG_FILE}"
echo "========================================================================" | tee -a "${LOG_FILE}"

# Modus 1: Berre rask CPU-klassifisering + sekvenskontroll over heile utvalet
if [[ ${CLASSIFY_ONLY} -eq 1 ]]; then
  KNR_ARGS=()
  if [[ ${#FILTER_KNRS[@]} -gt 0 ]]; then
    KNR_ARGS=(--knr "${FILTER_KNRS[@]}")
  fi
  "${PYTHON}" -m py_scripts.census1920 batch \
    --root "${DATA_ROOT}" \
    --out-dir "${OUT_ROOT}/classify" \
    --classify-only \
    --classify-workers "${CLASSIFY_WORKERS}" \
    "${LEVEL_ARGS[@]}" \
    "${KNR_ARGS[@]}" \
    "${EXTRA_ARGS[@]}" 2>&1 | tee -a "${LOG_FILE}"
  exit 0
fi

# Modus 2: Eksplisitt kommuneliste (--knr ...)
if [[ ${#FILTER_KNRS[@]} -gt 0 ]]; then
  "${PYTHON}" -m py_scripts.census1920 ensemble \
    --root "${DATA_ROOT}" \
    --out-dir "${OUT_ROOT}/utval" \
    --votes "${VOTES}" \
    --classifier "${CLASSIFIER}" \
    --classify-workers "${CLASSIFY_WORKERS}" \
    --knr "${FILTER_KNRS[@]}" \
    "${LEVEL_ARGS[@]}" \
    "${TARGET_ARGS[@]}" \
    "${EXTRA_ARGS[@]}" 2>&1 | tee -a "${LOG_FILE}"
  exit 0
fi

# Modus 3: Køyr fylke for fylke (gir ferdig samrøyst + review_queue etter kvart fylke, med full resume)
if [[ ${#FILTER_COUNTIES[@]} -gt 0 ]]; then
  COUNTIES=("${FILTER_COUNTIES[@]}")
else
  mapfile -t COUNTIES < <(
    find "${DATA_ROOT}" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' \
      | grep -E '^[0-9]{4}$' \
      | cut -c1-2 \
      | sort -u
  )
fi

echo "Fylke som blir køyrde (${#COUNTIES[@]}): ${COUNTIES[*]}" | tee -a "${LOG_FILE}"

FIRST_COUNTY=1

merge_consensus() {
  if [[ ${DRY_RUN} -eq 0 ]]; then
    echo "" | tee -a "${LOG_FILE}"
    echo "--- [$(date '+%H:%M:%S')] Samlar alle fylke til ${OUT_ROOT}/all_consensus.jsonl ---" | tee -a "${LOG_FILE}"
    cat "${OUT_ROOT}"/fylke_*/consensus.jsonl > "${OUT_ROOT}/all_consensus.jsonl" 2>/dev/null || true
    cat "${OUT_ROOT}"/fylke_*/review_queue.jsonl > "${OUT_ROOT}/all_review_queue.jsonl" 2>/dev/null || true
  fi
}

run_county_pass() {
  local phase_label="$1"
  local area_filter="$2"   # cities | rural | all
  shift 2
  local pass_level_args=("$@")

  echo "" | tee -a "${LOG_FILE}"
  echo ">>> [$(date '+%H:%M:%S')] ${phase_label} <<<" | tee -a "${LOG_FILE}"

  for county in "${COUNTIES[@]}"; do
    local COUNTY_KNRS=()
    if [[ "${area_filter}" == "cities" ]]; then
      mapfile -t COUNTY_KNRS < <(
        find "${DATA_ROOT}" -mindepth 1 -maxdepth 1 -type d -name "${county}0[1-9]" -printf '%f\n' | sort
      )
    elif [[ "${area_filter}" == "rural" ]]; then
      mapfile -t COUNTY_KNRS < <(
        find "${DATA_ROOT}" -mindepth 1 -maxdepth 1 -type d -name "${county}[1-9][0-9]" -printf '%f\n' | sort
      )
    else
      mapfile -t COUNTY_KNRS < <(
        find "${DATA_ROOT}" -mindepth 1 -maxdepth 1 -type d -name "${county}??" -printf '%f\n' | sort
      )
    fi

    if [[ ${#COUNTY_KNRS[@]} -eq 0 ]]; then
      continue
    fi

    local COUNTY_OUT="${OUT_ROOT}/fylke_${county}"
    local CHECK_ARGS=()
    if [[ ${FIRST_COUNTY} -eq 0 ]]; then
      # Modellsjekken er allereie stadfesta på første fylke
      CHECK_ARGS=(--no-check-models)
    fi

    echo "" | tee -a "${LOG_FILE}"
    echo "--- [$(date '+%H:%M:%S')] Fylke ${county} (${area_filter}, ${#COUNTY_KNRS[@]} kommunar) -> ${COUNTY_OUT} ---" | tee -a "${LOG_FILE}"

    set +e
    "${PYTHON}" -m py_scripts.census1920 ensemble \
      --root "${DATA_ROOT}" \
      --out-dir "${COUNTY_OUT}" \
      --votes "${VOTES}" \
      --classifier "${CLASSIFIER}" \
      --classify-workers "${CLASSIFY_WORKERS}" \
      --knr "${COUNTY_KNRS[@]}" \
      "${pass_level_args[@]}" \
      "${TARGET_ARGS[@]}" \
      "${CHECK_ARGS[@]}" \
      "${EXTRA_ARGS[@]}" 2>&1 | tee -a "${LOG_FILE}"
    local rc=${PIPESTATUS[0]}
    set -e

    if [[ ${rc} -eq 130 || ${rc} -eq 143 ]]; then
      echo "[STOPP] Avbrote av brukar (kode ${rc}). Alle ferdige røyster er lagra for resume." | tee -a "${LOG_FILE}"
      exit "${rc}"
    elif [[ ${rc} -eq 2 ]]; then
      echo "[FEIL] Modellsjekk feila (kode 2) – avbryt køyringa." | tee -a "${LOG_FILE}"
      exit 2
    elif [[ ${rc} -ne 0 ]]; then
      # Dersom eit fylke manglar t.d. kretslister for byar, hopp vidare i staden for å avbryte heile løpet
      echo "[MERK] Fylke ${county} (${area_filter}) returnerte kode ${rc} – held fram til neste fylke." | tee -a "${LOG_FILE}"
    else
      FIRST_COUNTY=0
    fi
  done
}

case "${ORDER_MODE}" in
  cities-only)
    run_county_pass "FASE 1: Kretslister for alle byar (xx01-xx09)" "cities" --level 02kretsliste 01_02_blanda
    merge_consensus
    ;;
  rural-only)
    run_county_pass "Landsbygda (xx10-xx99)" "rural" "${LEVEL_ARGS[@]}"
    merge_consensus
    ;;
  cities-first)
    run_county_pass "FASE 1/2: Kretslister for alle byar (xx01-xx09)" "cities" --level 02kretsliste 01_02_blanda
    merge_consensus
    run_county_pass "FASE 2/2: Landsbygda + resterande hovudlister (full resume)" "all" "${LEVEL_ARGS[@]}"
    merge_consensus
    ;;
  all)
    run_county_pass "Alle kommunar fylke for fylke" "all" "${LEVEL_ARGS[@]}"
    merge_consensus
    ;;
esac

if [[ ${DRY_RUN} -eq 0 ]]; then
  echo "Ferdig: $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "${LOG_FILE}"
fi
