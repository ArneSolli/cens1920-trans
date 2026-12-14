# cens1920-trans

Verktøy for **skjemamalar (v2.0)**, **visuell forhåndsklassifisering**, **3-av-4 parallell VLM-transkribering + felt-for-felt samrøyst** og **batch-konvertering / samanstilling** for Folketellinga i Norge 1. desember 1920.

## 1. JSON-skjemamalar og referansebilete (1 per type)

- `templates/census1920/` inneheld alle 13 v2.0 JSON-malane (`01hovedliste_{by,land}`, `02kretsliste_{by,land}`, `03husliste_by`, `04hushaldsliste_by`, `04husoghushald_land`, `05personseddel_{by,land,land_nord}`, `07skipsliste`, `08korrespondanse`, `09sammendrag`).
- `data/schema_samples/` inneheld referansebilete (`.jpg`) og `manifest.json` for kvar skjemavariant + skilleark/blanke sider.

```bash
# Valider alle 13 JSON-malane og sjekk referansebileta
python -m py_scripts.census1920 validate

# Generer nye v2.0 JSON-malar frå referansebileta via Google Gemini (til templates/newtemp1920/<vernr>/)
./scripts/generate_templates.sh v2.0
```

## 2. Oppsett av miljø og API-nøklar

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[vision]"
cp .env.example .env   # Fyll inn UIB_API_KEY, NTNU_API_KEY, evt. GEMINI_API_KEY / Ollama
```

## 3. Transkribering (3-av-4 parallell ensemble + samrøyst)

Standardkøyringa i `scripts/run_muni_ensemble.sh` tek **hovudlister, kretslister og samandrag** (`01hovedliste`, `02kretsliste`, `01_02_blanda`, `09sammendrag`), og køyrer byar først med full resume:

```bash
# Standard: hovudlister, kretslister og samandrag (byar først, deretter landsbygda)
./scripts/run_muni_ensemble.sh

# Skipslister køyrast særskild:
./scripts/run_muni_ensemble.sh --skipsliste

# Andre nivå (husliste, hushaldsliste, hus+hushald, personseddel):
# Standard maksgrense er 100 bilete for å unngå utilsikta storkøyring!
./scripts/run_muni_ensemble.sh --other-levels

# Overstyr 100-biletsgrensa når du faktisk vil køyre alle bilete:
./scripts/run_muni_ensemble.sh --other-levels --no-limit --knr 0202 1555

# Eksporter samrøyst (01hovedliste, 02kretsliste, 07skipsliste, 08korrespondanse, 09sammendrag) til odta-struktur:
python -m py_scripts.census1920 export-odta --src data/batch_runs/muni_ensemble --out-root /scan2/cens/odta/1920
```

## 4. Konvertering av `batch0`–`batch4` og samanstilling til `sams`

Konverterer dei fire eksterne batchane til v2.0-malane i `tmp/batchX` (der `batch0` får `personse` side 2 sett til blank/ekskludert pga. feltforskuving), og byggjer felt-for-felt samrøyst inn i `sams/komm/<knr>/<level>.jsonl`:

```bash
./scripts/run_batch_merge.sh
```

## 5. Fasit-evaluering (ANLS, Presisjon/Recall/F1 og kjernefelt)

`data/fasit/` inneheld 54 fysiske fasit-sider (konvertert frå `fasitg/` til v2.0-malane) på tvers av alle skjemavariantane, og fungerer samtidig som **eksempel på utdata-formatet**:

- `data/fasit/fasit.jsonl` og `data/fasit/by_knr/<knr>/<nivå>.jsonl` – eksempel på v2.0-strukturen per kommune og skjemanivå
- `data/fasit/eval_sams_core/`, `data/fasit/eval_muni_core/` og `data/fasit/eval_fylke02_core/` – eksempel på ferdige evalueringsrapportar (`fasit_eval_report.md`, `fasit_eval_summary.json`, `fasit_eval_errors.jsonl`)

```bash
# Evaluer kjernefelt (--core-fields) med ANLS og Presisjon/Recall/F1
python -m py_scripts.census1920 eval-fasit data/batch_runs/muni_ensemble/fylke_02/votes.jsonl --core-fields
```

## 6. Køyring av testar

```bash
python -m unittest discover -s tests -v
```
