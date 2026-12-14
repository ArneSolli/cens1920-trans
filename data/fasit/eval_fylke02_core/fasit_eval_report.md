# Fasit-evaluering og feilstatistikk – Folketellinga 1920

- Kjelde: `data/batch_runs/muni_ensemble/fylke_02/votes.jsonl`
- Fasit: `data/fasit` (54 fysiske sider)
- Modus: **Kjernefelt (--core-fields)**
- Treff mot fasit: **5** unike sider (**6** side-evalueringar)

## Per modell / kjelde

| Modell / kjelde | Sider | Felt | Eksakt treff | Normalisert treff | ANLS | Presisjon | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `kix__uib_glm-5.3-flash` | 2 | 231 | 82.2% | **82.2%** | **84.3%** | 82.2% | 82.6% | **82.4%** |
| `ntnu__ntnu_Qwen_Qwen3.8-27B-FP8-instant` | 2 | 231 | 78.3% | **78.3%** | **83.5%** | 78.3% | 78.7% | **78.5%** |
| `ntnu__ntnu_moonshotai_Kimi-K2.6-instant` | 2 | 231 | 55.4% | **55.4%** | **57.0%** | 55.6% | 55.6% | **55.6%** |

## Per skjemanivå

| Nivå | Evalueringar | Felt | Eksakt treff | Normalisert treff | ANLS | Presisjon | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `01hovedliste` | 3 | 21 | 66.7% | **66.7%** | **70.5%** | 66.7% | 77.8% | **71.8%** |
| `02kretsliste` | 3 | 672 | 72.2% | **72.2%** | **75.1%** | 72.3% | 72.2% | **72.2%** |

## Felt med flest avvik (topp 15)

| Nivå | Felt | Antal | Normalisert treff | ANLS | Døme (fasit vs pred) |
|---|---|---:|---:|---:|---|
| `01hovedliste` | `tellingskretser[].navn_eller_grenser` | 3 | 0.0% | 0.0% | `'Kun en kreds'` vs `'Krik? en lens'` |
| `01hovedliste` | `tellingskretser[].merknad` | 3 | 0.0% | 0.0% | `None` vs `'Fast bosatt: 224 overstreka og retta til 220'` |
| `02kretsliste` | `rader[].bydel_gate_eller_rode` | 135 | 9.6% | 22.1% | `'Kongens gt. nr. 1'` vs `'Kongens gt.'` |
| `02kretsliste` | `rader[].husets_matr_nr` | 132 | 77.3% | 79.3% | `'4b'` vs `'44½'` |
| `02kretsliste` | `rader[].bosatt_pa_stedet` | 135 | 86.7% | 86.7% | `9` vs `'135'` |
| `02kretsliste` | `rader[].tilstede_natt_til_1_des` | 135 | 87.4% | 87.4% | `9` vs `'132'` |
| `01hovedliste` | `by` | 3 | 66.7% | 93.3% | `'Hølen'` vs `'Kølen'` |
