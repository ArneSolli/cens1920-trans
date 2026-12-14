# Fasit-evaluering og feilstatistikk – Folketellinga 1920

- Kjelde: `/scan2/cens/odta/1920/sams`
- Fasit: `data/fasit` (54 fysiske sider)
- Modus: **Kjernefelt (--core-fields)**
- Treff mot fasit: **32** unike sider (**30** side-evalueringar)

## Per modell / kjelde

| Modell / kjelde | Sider | Felt | Eksakt treff | Normalisert treff | ANLS | Presisjon | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `consensus` | 30 | 239 | 62.3% | **64.4%** | **74.0%** | 68.1% | 67.0% | **67.5%** |

## Per skjemanivå

| Nivå | Evalueringar | Felt | Eksakt treff | Normalisert treff | ANLS | Presisjon | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `03husliste` | 2 | 18 | 50.0% | **50.0%** | **58.2%** | 64.3% | 50.0% | **56.2%** |
| `04hushaldsliste` | 4 | 32 | 56.2% | **59.4%** | **63.4%** | 59.4% | 82.6% | **69.1%** |
| `04husoghushald` | 4 | 20 | 80.0% | **80.0%** | **80.0%** | 80.0% | 80.0% | **80.0%** |
| `05personseddel` | 20 | 169 | 62.7% | **65.1%** | **77.0%** | 68.8% | 65.1% | **66.9%** |

## Felt med flest avvik (topp 15)

| Nivå | Felt | Antal | Normalisert treff | ANLS | Døme (fasit vs pred) |
|---|---|---:|---:|---:|---|
| `03husliste` | `side_4.bygningen.plassering` | 2 | 0.0% | 0.0% | `'eneste, forgård'` vs `'Eneste bygning på eiendommen, Forgård'` |
| `03husliste` | `side_4.bygningen.bygningstype` | 2 | 0.0% | 0.0% | `'kun_bolig'` vs `'Kun beboelseshus'` |
| `04hushaldsliste` | `hovedhusholdning.almindelige_vaerelser.etasjer` | 2 | 0.0% | 0.0% | `None` vs `'3'` |
| `04hushaldsliste` | `hovedhusholdning.ialt_beboelsesrum.etasjer` | 2 | 0.0% | 0.0% | `None` vs `'3'` |
| `04husoghushald` | `husholdninger[].eier_eller_leieforhold` | 2 | 0.0% | 0.0% | `'forpakter'` vs `'forpakter gården, har føderåd, er i gård-eierens tjeneste'` |
| `05personseddel` | `herred` | 4 | 0.0% | 19.4% | `'Tovdal'` vs `'Tønsberg'` |
| `05personseddel` | `by` | 6 | 33.3% | 33.3% | `'Moss'` vs `'Lørenskog'` |
| `05personseddel` | `q15_stilling_i_husholdningen` | 10 | 40.0% | 40.0% | `'losjerende'` vs `None` |
| `05personseddel` | `q4_fodested` | 10 | 30.0% | 46.5% | `'England'` vs `'Engeland'` |
| `05personseddel` | `q11_arbeidsevne` | 10 | 50.0% | 50.0% | `'arbeidsdyktig'` vs `None` |
| `03husliste` | `side_1.husliste_nr` | 2 | 50.0% | 50.0% | `30` vs `'32'` |
| `03husliste` | `side_4.bygningen.byggemateriale` | 2 | 50.0% | 50.0% | `'trehus'` vs `None` |
| `04hushaldsliste` | `side_1.leilighet_nr` | 2 | 50.0% | 50.0% | `None` vs `'1'` |
| `04hushaldsliste` | `side_1.by` | 2 | 50.0% | 50.0% | `'Hølen'` vs `'Holm'` |
| `04hushaldsliste` | `hovedhusholdning.eier_eller_underpris` | 2 | 50.0% | 50.0% | `None` vs `'eier huset'` |
