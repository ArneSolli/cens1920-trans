# Fasit-evaluering og feilstatistikk – Folketellinga 1920

- Kjelde: `/scan2/cens/odta/1920/komm`
- Fasit: `data/fasit` (54 fysiske sider)
- Modus: **Kjernefelt (--core-fields)**
- Treff mot fasit: **14** unike sider (**7** side-evalueringar)

## Per modell / kjelde

| Modell / kjelde | Sider | Felt | Eksakt treff | Normalisert treff | ANLS | Presisjon | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `muni_ensemble` | 7 | 758 | 74.8% | **74.9%** | **84.8%** | 75.6% | 75.3% | **75.5%** |

## Per skjemanivå

| Nivå | Evalueringar | Felt | Eksakt treff | Normalisert treff | ANLS | Presisjon | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `01hovedliste` | 4 | 26 | 65.4% | **65.4%** | **77.4%** | 65.4% | 77.3% | **70.8%** |
| `02kretsliste` | 3 | 732 | 75.1% | **75.3%** | **85.0%** | 76.0% | 75.3% | **75.6%** |

## Felt med flest avvik (topp 15)

| Nivå | Felt | Antal | Normalisert treff | ANLS | Døme (fasit vs pred) |
|---|---|---:|---:|---:|---|
| `02kretsliste` | `rader[].gards_og_bruksnr` | 47 | 0.0% | 0.0% | `'G30b1'` vs `'Gbr.1'` |
| `01hovedliste` | `tellingskretser[].merknad` | 2 | 0.0% | 0.0% | `None` vs `'Fast bosatt: 224 overstreka og retta til 220'` |
| `01hovedliste` | `tellingskretser[].navn_eller_grenser` | 2 | 50.0% | 50.0% | `'Kun en kreds'` vs `'Hele byen'` |
| `02kretsliste` | `rader[].bydel_gate_eller_rode` | 100 | 10.0% | 55.7% | `'Kongens gt. nr. 1'` vs `'Kongens gt.'` |
| `02kretsliste` | `rader[].bosted_eller_beboer_navn` | 47 | 36.2% | 87.8% | `'Arnt Johanesen'` vs `'Arnt Johannesen'` |
| `02kretsliste` | `rader[].husets_matr_nr` | 97 | 86.6% | 88.0% | `'4b'` vs `'44½'` |
| `01hovedliste` | `tellingskretser[].tellerens_navn` | 2 | 50.0% | 95.8% | `'H. Henriksen'` vs `'Y. Henriksen'` |
| `02kretsliste` | `rader[].bosatt_pa_stedet` | 147 | 99.3% | 99.3% | `5` vs `4` |
