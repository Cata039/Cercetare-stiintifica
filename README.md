# Munca la distanță, sprijinul managerial și sănătatea la locul de muncă în România și în UE

Autoare: Jemna Catalina

## Conținut

```
lucrare/
  research_paper_EN.docx      versiunea în engleză, pentru publicare (7 pagini)
  lucrare_RO_final.docx       versiunea finală în română (fără evidențieri)
cod/
  analiza_telemunca.py        scriptul complet de analiză
  data/
    EUROSTAT_lfst_hhwahty$defaultview_spreadsheet.xlsx   seria Eurostat 2016–2025
  rezultate/                  ieșirile scriptului
```

## Ce fișier corespunde cărui element din lucrare

| Fișier | În lucrare |
|---|---|
| `indicatori_tara_calculati.csv` | indicatorii pe țară (Tabelul 1), calculați din microdate |
| `h1_eurostat.csv` | seria Eurostat, Rezultate A |
| `figura1_en.png` / `figura1_ro.png` | Figura 1 (engleză / română) |
| `tabel2_profil_romania.csv` | Tabelul 2 |
| `tabel2_ic_romania.csv` | IC 95% pentru valorile României din Tabelul 2 |
| `tabel3_spearman.csv` | Tabelul 3 |
| `tabel4_regresii.csv` | Tabelul 4 (rândurile `in_Tabelul4 = False` = categoria de control) |
| `tabel4b_robustete_ocupatie.csv` | modelele de robustețe cu ocupație (ISCO) și sector (NACE), Rezultate D |

Interacțiunea exploratorie (OR = 0,88; IC 95% 0,77–1,00; p = 0,054; n = 13.708) este afișată în consolă la rularea scriptului.

## Cum se rulează

1. Instalează dependențele: `pip install numpy pandas scipy matplotlib openpyxl`
2. Pune microdatele EWCTS 2021 în `cod/data/`, cu numele `ewcts_2021_isco2_nace2_nuts2.dta`
   (UK Data Service, SN 9026, format Stata 13).
3. Din folderul `cod/`, rulează: `python analiza_telemunca.py`
   Tabelele și figura se salvează în `cod/rezultate/`.

Pentru un test rapid fără date reale: `python analiza_telemunca.py --demo` (date sintetice, rezultate fără semnificație).
Atenție: modul demo scrie fișiere sintetice în `data/`. Șterge-le înainte de rularea pe datele reale,
altfel scriptul folosește fișierul sintetic de indicatori.

Limba etichetelor din Figura 1 se alege din script: `LIMBA_FIGURA = "en"` sau `"ro"`.

## Date care NU sunt incluse

Microdatele EWCTS 2021 nu sunt incluse, pentru că licența UK Data Service nu permite redistribuirea lor.
Se obțin de la UK Data Service (SN 9026): https://doi.org/10.5255/UKDA-SN-9026-3

## Mediul de calcul

Python 3.13, NumPy, pandas, SciPy, Matplotlib, openpyxl. Regresia logistică ponderată, erorile standard
grupate pe țară și corecția Holm sunt implementate direct în script (fără statsmodels).
