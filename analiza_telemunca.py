# %% [markdown]
# # Prelucrări pentru lucrarea
# **Munca la distanță, sprijinul managerial și sănătatea la locul de muncă în România și în UE**
#
# Scriptul urmează EXACT pașii din secțiunea Metodologie:
#   Pasul 1  Validarea datelor
#   Pasul 2  H1 – România vs. UE (EWCTS 2021 și seria Eurostat 2016–2025)
#   Pasul 3  Profilul României (Tabelul 2)
#   Pasul 4  Verificare între state: corelații Spearman + corecția Holm (Tabelul 3)
#   Pasul 5  Analiza la nivel individual: regresii logistice ponderate (Tabelul 4)
#
# Rulare:
#   python analiza_telemunca.py --demo     # pe date SINTETICE, doar ca să vezi că merge
#   python analiza_telemunca.py            # pe datele tale reale din folderul data/
#
# Dependențe: numpy, pandas, scipy, matplotlib, openpyxl   (nu e nevoie de statsmodels)
#   pip install numpy pandas scipy matplotlib openpyxl
# Fiecare bloc "# %%" poate fi rulat separat în VS Code / Jupyter / Spyder.

# %% ----------------------------------------------------------------------------
# 0. CONFIGURARE  (aici adaptezi numele fișierelor și ale variabilelor)
# -------------------------------------------------------------------------------
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    AICI = Path(__file__).resolve().parent     # folderul în care se află scriptul
except NameError:                              # dacă rulezi blocurile în Jupyter / Spyder
    AICI = Path.cwd()
DATA = AICI / "data"                           # folderul cu datele tale (lângă script)
OUT = AICI / "rezultate"                       # aici se salvează tabelele și figura
OUT.mkdir(exist_ok=True)

# Cele 27 de state membre (coduri); România = "RO"
EU27 = ["AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR", "DE", "EL", "HU",
        "IE", "IT", "LV", "LT", "LU", "MT", "NL", "PL", "PT", "RO", "SK", "SI", "ES", "SE"]

# --- Fișierul cu indicatorii agregați Eurofound (câte un rând pe țară + un rând "EU27")
# Coloane necesare (procente 0–100):
INDICATORI = {                       # coloană            -> denumire în Tabelul 2
    "telework":          "Telemuncă",
    "manager_support":   "Sprijinul managerului",
    "colleague_support": "Sprijinul colegilor",
    "anxiety":           "Anxietate",
    "exhaustion":        "Epuizare",            # = 100 – % fără burnout
    "depression_risk":   "Risc de depresie",
    "worry":             "Îngrijorare legată de muncă",
    "disturbing":        "Situații perturbatoare",
    "high_tension":      "Tensiune ridicată/extremă",
    "high_engagement":   "Implicare ridicată",
}
# + coloane pentru validarea telemuncii (Pasul 1):
TW_CATEGORII = ["tw_full", "tw_hybrid", "tw_occasional", "tw_other_categories"]  # toate categoriile, fără "altele"
# telemunca (EWCTS) = tw_full + tw_hybrid + tw_occasional  (% din angajații cu statut valid)
# = aceeași definiție ca în analiza individuală (cele trei forme de telemuncă)

# --- Microdatele EWCTS 2021 (UK Data Service, SN 9026), format Stata 13
# (folderul UKDA-9026-stata/stata/stata13/)
FISIER_MICRO = DATA / "ewcts_2021_isco2_nace2_nuts2.dta"
FISIER_EUROSTAT = DATA / "EUROSTAT_lfst_hhwahty$defaultview_spreadsheet.xlsx"  # export Eurostat (xlsx)
# Opțional: fișierul cu indicatorii publicați de Eurofound (CSV, un rând pe țară + rând "EU27").
# Dacă NU există, indicatorii pe țară se calculează din microdate (vezi indicatori_din_microdate).
FISIER_AGREGATE = DATA / "ewcts_indicatori_tara.csv"

# Numele variabilelor, luate din "9026_ewcts_2021_datamap.xlsx" și din dicționarul variabilelor construite
COL = dict(
    country="Country",                 # cod numeric 1–37 (1–27 = cele 27 de state membre UE)
    weight="weight_core",              # ponderea (confirmată în dicționarul UKDA, poz. 341)
    age="age",                         # vârsta (valorile negative = refuz / nu știe)
    sex="gender_recoded",              # 1 = bărbat, 2 = femeie
    tw="telework",                     # variabila construită de Eurofound (vezi TW_COD)
    support="support_manager",         # 1 niciodată ... 5 întotdeauna (negativ = lipsă)
    worry="wlb_worry",                 # 1 niciodată ... 5 întotdeauna (negativ = lipsă)
    burnout="burnout",                 # 1 doar emoțională, 2 fără burnout, 3 fizică și emoțională, 4 doar fizică
    anxiety="health_anxiety",          # 1 = da, 2 = nu
    depression="who5_clinical_depression",  # 1 = risc de depresie clinică, 2 = fără risc
    isco="ISCO_1digit",                # ocupația, grupa majoră ISCO-08 (0–9); folosită în modelele de robustețe
    nace="NACE_broad_groups",          # sectorul, grupe largi NACE (1–10); folosit în modelele de robustețe
)
# Angajații din UE27: variabila "telework" este definită DOAR pentru angajații din cele 27 de state
# membre ("EU27 employees only"), deci eșantionul = rândurile cu "telework" completat.
WORRY_PRAG = 4                         # 4 = "adesea", 5 = "întotdeauna"  => îngrijorare = 1

# Codul țării în fișier -> cod ISO (1–27 = statele membre UE; 28+ = țări din afara UE, excluse)
COD_TARA = {1: "AT", 2: "BE", 3: "BG", 4: "CY", 5: "CZ", 6: "DE", 7: "DK", 8: "EE", 9: "EL",
            10: "ES", 11: "FI", 12: "FR", 13: "HR", 14: "HU", 15: "IE", 16: "IT", 17: "LT",
            18: "LU", 19: "LV", 20: "MT", 21: "NL", 22: "PL", 23: "PT", 24: "RO", 25: "SE",
            26: "SI", 27: "SK"}

COD_TARA_TOATE = {**COD_TARA, 28: "UK", 29: "ME", 30: "MK", 31: "RS", 33: "CH", 34: "NO",
                  35: "AL", 36: "BA", 37: "XK"}      # cele 36 de țări din anchetă

# Variabila "telework" (construită de Eurofound, exclude lucrătorii independenți):
#   1 = la sediu, post NEteleworkabil (REFERINȚA)     2 = la sediu, post teleworkabil (control)
#   3 = telemuncă cu normă întreagă                   4 = telemuncă ocazională
#   5 = altele (EXCLUS la H2)                         6 = telemuncă hibridă
TW_COD = {1: "onsite_non", 2: "onsite_tw", 3: "full", 4: "occasional", 6: "hybrid"}
REF = "onsite_non"
FORME = ["full", "hybrid", "occasional"]

# Epuizarea emoțională: True = doar categoria 1 din "burnout" (exclusiv emoțională);
#                       False = categoriile 1 și 3 (orice epuizare emoțională, cu sau fără cea fizică)
# ATENȚIE: alege varianta folosită în analiza care a produs Tabelul 4 din lucrare.
EMO_DOAR = False

# Limba etichetelor din Figura 1: "en" (versiunea în engleză a lucrării) sau "ro"
LIMBA_FIGURA = "en"
ETICHETE = {"ro": dict(ue="UE27", ro="România", ruptura="ruptură de serie", y="Persoane ocupate (%)"),
            "en": dict(ue="EU27", ro="Romania", ruptura="series break", y="Employed persons (%)")}

# %% ----------------------------------------------------------------------------
# Funcții ajutătoare
# -------------------------------------------------------------------------------
def holm(p):
    """Corecția Holm (step-down). Returnează valorile p ajustate, în ordinea inițială.
    p_(i) ajustat = max_{j<=i} min(1, (m - j + 1) * p_(j)), cu p-urile sortate crescător."""
    p = np.asarray(p, float)
    m = len(p)
    ordine = np.argsort(p)
    aj = np.empty(m)
    maxim = 0.0
    for rang, idx in enumerate(ordine):
        val = min(1.0, (m - rang) * p[idx])
        maxim = max(maxim, val)
        aj[idx] = maxim
    return aj


def logit_ponderat_cluster(X, y, w, grup, nume, max_iter=100, tol=1e-10):
    """Regresie logistică ponderată (IRLS) cu erori standard robuste grupate pe țară.
    - w   : ponderile (weight_core)
    - grup: etichete de grup (țara) pentru erorile standard "cluster-robust"
    Corecția pentru eșantion mic: G/(G-1) * (N-1)/(N-K)  (aceeași ca în Stata / statsmodels)."""
    X = np.asarray(X, float); y = np.asarray(y, float); w = np.asarray(w, float)
    n, k = X.shape
    beta = np.zeros(k)
    for _ in range(max_iter):
        eta = X @ beta
        mu = 1 / (1 + np.exp(-eta))
        W = w * mu * (1 - mu)
        H = X.T @ (X * W[:, None])
        grad = X.T @ (w * (y - mu))
        pas = np.linalg.solve(H, grad)
        beta = beta + pas
        if np.max(np.abs(pas)) < tol:
            break
    mu = 1 / (1 + np.exp(-(X @ beta)))
    scor = X * (w * (y - mu))[:, None]                      # contribuția fiecărei observații
    grupuri = pd.factorize(np.asarray(grup))[0]
    G = grupuri.max() + 1
    S = np.zeros((G, k))
    np.add.at(S, grupuri, scor)                             # însumare pe țară
    Hinv = np.linalg.inv(X.T @ (X * (w * mu * (1 - mu))[:, None]))
    V = Hinv @ (S.T @ S) @ Hinv
    V *= G / (G - 1) * (n - 1) / (n - k)
    se = np.sqrt(np.diag(V))
    z = beta / se
    p = 2 * (1 - norm.cdf(np.abs(z)))
    return pd.DataFrame({"coef": beta, "se": se, "z": z, "p": p,
                         "OR": np.exp(beta),
                         "IC95_jos": np.exp(beta - 1.96 * se),
                         "IC95_sus": np.exp(beta + 1.96 * se)}, index=nume)


def matrice_X(d, termeni, cu_interactiune=None):
    """Construiește matricea X: constantă + termeni de interes + vârstă + sex + efecte fixe țară."""
    X = pd.DataFrame(index=d.index)
    X["const"] = 1.0
    for t in termeni:
        X[t] = d[t].astype(float)
    if cu_interactiune:
        a, b = cu_interactiune
        X[f"{a}:{b}"] = d[a].astype(float) * d[b].astype(float)
    X["age"] = d["age"].astype(float)
    X["sex_f"] = (d["sex"] == 2).astype(float)            # 2 = femeie (gender_recoded)
    tari = pd.get_dummies(d["country"], prefix="tara", drop_first=True, dtype=float)
    return pd.concat([X, tari], axis=1)


# %% ----------------------------------------------------------------------------
# DATE DEMO (sintetice) – NU sunt date reale, rezultatele nu au nicio semnificație
# -------------------------------------------------------------------------------
def genereaza_demo():
    rng = np.random.default_rng(7)
    DATA.mkdir(exist_ok=True)
    nonue = ["UK", "NO", "CH", "TR", "RS", "AL", "ME", "MK", "XK"]
    tari = EU27 + nonue
    rows = []
    for t in tari + ["EU27"]:
        r = {"country": t}
        r["tw_full"] = rng.uniform(3, 10); r["tw_occasional"] = rng.uniform(5, 15)
        r["tw_hybrid"] = rng.uniform(5, 15)
        r["tw_other_categories"] = rng.uniform(55, 70)
        for c in INDICATORI:
            if c != "telework":
                r[c] = rng.uniform(5, 70)
        rows.append(r)
    ag = pd.DataFrame(rows)
    ag["telework"] = ag["tw_full"] + ag["tw_hybrid"] + ag["tw_occasional"]
    ag.to_csv(DATA / "ewcts_indicatori_tara.csv", index=False)

    ani = list(range(2016, 2026))
    pd.DataFrame({"year": ani,
                  "RO": [0.7, 0.6, 0.7, 1.3, 3.1, 6.6, 4.3, 3.4, 3.5, 3.6],
                  "EU27": [13.3, 13.3, 13.7, 14.6, 20.7, 23.4, 21.5, 21.3, 21.8, 22.2]}
                 ).to_csv(DATA / "eurostat_lfst_hhwahty.csv", index=False)

    n = 12000
    cod_tara = list(COD_TARA)
    d = pd.DataFrame({
        COL["country"]: rng.choice(cod_tara, n),
        COL["weight"]: rng.uniform(0.3, 3, n),
        COL["age"]: rng.integers(18, 65, n),
        COL["sex"]: rng.choice([1, 2], n),
        COL["tw"]: rng.choice([1, 2, 3, 4, 5, 6], n, p=[.5, .2, .06, .1, .05, .09]),
        COL["support"]: rng.integers(1, 6, n),
    })
    tw_any = d[COL["tw"]].isin([3, 4, 6]).astype(int)
    sup = d[COL["support"]]
    def bern(logit): return (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    d[COL["worry"]] = np.where(bern(-1.2 + 0.7 * tw_any) == 1, 4, 2)
    emo = bern(-1.0 - 0.3 * (sup - 3)); fiz = bern(-1.2 - 0.2 * (sup - 3))
    d[COL["burnout"]] = np.select([(emo == 1) & (fiz == 1), emo == 1, fiz == 1], [3, 1, 4], 2)
    d[COL["anxiety"]] = np.where(bern(-1.5 - 0.3 * (sup - 3)) == 1, 1, 2)
    d[COL["depression"]] = np.where(bern(-2.0 - 0.4 * (sup - 3)) == 1, 1, 2)
    d.loc[rng.choice(n, 300, replace=False), COL["support"]] = -777     # coduri "nu se aplică"
    d.to_csv(DATA / "microdate_demo.csv", index=False)
    print(">> Date SINTETICE generate în", DATA)


# %% ----------------------------------------------------------------------------
# PASUL 1. VALIDAREA DATELOR
# -------------------------------------------------------------------------------
def pas1_validare(ag):
    print("\n=== PASUL 1. Validarea datelor ===")
    tari_gasite = ag[ag["country"] != "EU27"]["country"].nunique()
    print(f"Țări în fișier (fără rândul EU27): {tari_gasite}  (așteptat: 36)")
    print("Rând EU27 prezent:", "EU27" in set(ag["country"]))
    cols = list(INDICATORI) + TW_CATEGORII
    lipsa = ag[cols].isna().sum().sum()
    print("Valori lipsă în indicatori:", int(lipsa))
    sume = ag[TW_CATEGORII].sum(axis=1)
    print(f"Categoriile de telemuncă însumează între {sume.min():.1f}% și {sume.max():.1f}% "
          "(sub 100% => ponderea se raportează la toți angajații cu statut valid, inclusiv 'altele'; "
          "robustețe: raportat la suma categoriilor)")
    return ag


# %% ----------------------------------------------------------------------------
# PASUL 2. H1 – România vs. UE
# -------------------------------------------------------------------------------
def pas2_h1(ag, eurostat):
    print("\n=== PASUL 2. H1 ===")
    ue = ag[ag["country"].isin(EU27)].set_index("country")
    ro = ue.loc["RO", "telework"]
    ue_media = ag.set_index("country").loc["EU27", "telework"]
    altele = ue.drop("RO")["telework"].mean()        # media necomponderată a celorlalte 26
    clasament = ue["telework"].rank(ascending=False, method="min")
    print(f"Telemuncă RO = {ro:.1f}% | UE = {ue_media:.1f}% | dif. = {ro - ue_media:+.1f} pp")
    print(f"Media celorlalte 26 = {altele:.1f}% | dif. = {ro - altele:+.1f} pp")
    print(f"Rang RO între cele 27 (1 = cea mai mare): {int(clasament['RO'])}")
    print("Cea mai apropiată țară:",
          ue["telework"].drop("RO").idxmin(), f"{ue['telework'].drop('RO').min():.1f}%")

    # robustețe: raportat la suma categoriilor valide
    suma = ag.set_index("country")[TW_CATEGORII].sum(axis=1)
    tw = ag.set_index("country")["telework"]
    print(f"Robustețe (raportat la suma categoriilor): RO = {100*tw['RO']/suma['RO']:.1f}%, "
          f"UE = {100*tw['EU27']/suma['EU27']:.1f}%")

    # seria Eurostat
    e = eurostat.copy()
    e["diferenta_pp"] = e["EU27"] - e["RO"]
    print("\nSeria Eurostat (diferența UE27 – RO, pp):")
    print(e[["year", "RO", "EU27", "diferenta_pp"]].round(1).to_string(index=False))
    print("RO sub UE27 în fiecare an:", bool((e["RO"] < e["EU27"]).all()),
          "| NOTĂ: ruptură de serie în 2021 (Eurostat)")
    e.to_csv(OUT / "h1_eurostat.csv", index=False)

    # Figura 1
    et = ETICHETE[LIMBA_FIGURA]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(e["year"], e["EU27"], "o-", color="#1f3a7a", label=et["ue"])
    ax.plot(e["year"], e["RO"], "s-", color="#c0392b", label=et["ro"])
    ax.axvline(2021, ls="--", color="grey", lw=0.8)
    ax.text(2021.05, ax.get_ylim()[1] * 0.5, et["ruptura"], rotation=90, color="grey", fontsize=8)
    ax.set_ylabel(et["y"])
    ax.set_xticks(e["year"]); ax.legend(frameon=False)
    ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / "figura1.png", dpi=200)
    print("Figura salvată:", OUT / "figura1.png")


# %% ----------------------------------------------------------------------------
# PASUL 3. PROFILUL ROMÂNIEI (Tabelul 2)
# -------------------------------------------------------------------------------
def pas3_profil(ag):
    print("\n=== PASUL 3. Profilul României (Tabelul 2) ===")
    a = ag.set_index("country")
    ue27 = a.loc[EU27]
    linii = []
    for c, nume in INDICATORI.items():
        ro = ue27.loc["RO", c]
        ue = a.loc["EU27", c]                           # media UE publicată de Eurofound
        m26 = ue27.drop("RO")[c].mean()                 # media necomponderată a celorlalte 26
        rang = int(ue27[c].rank(ascending=False, method="min")["RO"])
        linii.append([nume, ro, ue, ro - ue, m26, ro - m26, rang])
    t2 = pd.DataFrame(linii, columns=["Indicator", "RO", "UE", "Dif. (pp)",
                                      "Media (26)", "Dif. (pp) ", "Rang"])
    print(t2.round(1).to_string(index=False))
    t2.round(1).to_csv(OUT / "tabel2_profil_romania.csv", index=False)

    # amplitudini între state (folosite în text)
    for c, nume in [("manager_support", "sprijin manager"), ("anxiety", "anxietate")]:
        s = ue27[c]
        print(f"Amplitudine {nume}: {s.min():.1f}% ({s.idxmin()}) – {s.max():.1f}% ({s.idxmax()})")
    return t2


# %% ----------------------------------------------------------------------------
# PASUL 4. VERIFICARE ÎNTRE STATE – Spearman + Holm (Tabelul 3)
# -------------------------------------------------------------------------------
PERECHI = [("telework", "worry"), ("telework", "exhaustion"),          # H2
           ("manager_support", "anxiety"), ("manager_support", "exhaustion"),
           ("manager_support", "depression_risk")]                    # H3


def pas4_spearman(ag):
    print("\n=== PASUL 4. Corelații Spearman între state ===")
    ue27 = ag.set_index("country").loc[EU27]
    fara_ro = ue27.drop("RO")
    linii = []
    for x, y in PERECHI:
        r, p = stats.spearmanr(ue27[x], ue27[y])
        r2, p2 = stats.spearmanr(fara_ro[x], fara_ro[y])
        linii.append([f"{INDICATORI[x]} – {INDICATORI[y]}", r, p, r2, p2])
    t3 = pd.DataFrame(linii, columns=["Asociere", "rho (n=27)", "p", "rho fără RO (n=26)", "p fără RO"])
    t3.insert(3, "p Holm", holm(t3["p"]))        # corecție pentru cele 5 teste
    print(t3.round(3).to_string(index=False))
    # pragul |rho| de la care o corelație devine semnificativă (alfa=0,05, fără corecție), n=27
    n = 27
    t_crit = stats.t.ppf(0.975, n - 2)
    rho_crit = t_crit / np.sqrt(n - 2 + t_crit ** 2)
    print(f"\n|rho| critic pentru n=27, alfa=0,05 (fără corecție): {rho_crit:.2f}")
    t3.round(3).to_csv(OUT / "tabel3_spearman.csv", index=False)
    return t3


# %% ----------------------------------------------------------------------------
# PASUL 5. NIVEL INDIVIDUAL – regresii logistice ponderate (Tabelul 4)
# -------------------------------------------------------------------------------
def curata(serie):
    """Codurile negative (-999 refuz, -888 nu știe, -777 nu se aplică) devin valori lipsă."""
    x = pd.to_numeric(serie, errors="coerce")
    return x.where(x > 0)


def pregateste_micro(df):
    if COL["weight"] not in df.columns:
        cand = [c for c in df.columns if "weight" in c.lower() or c.lower().startswith("w_")]
        raise SystemExit(f"Nu găsesc variabila de pondere '{COL['weight']}'. "
                         f"Coloane posibile în fișier: {cand}. Setează COL['weight'].")
    d = pd.DataFrame({
        "country_cod": df[COL["country"]], "w": pd.to_numeric(df[COL["weight"]], errors="coerce"),
        "age": curata(df[COL["age"]]), "sex": curata(df[COL["sex"]]),
        "tw_raw": pd.to_numeric(df[COL["tw"]], errors="coerce"),
        "support": curata(df[COL["support"]]),
        "worry_raw": curata(df[COL["worry"]]),
        "burnout": curata(df[COL["burnout"]]),
        "anx_raw": curata(df[COL["anxiety"]]),
        "dep_raw": curata(df[COL["depression"]]),
        "isco": curata(df[COL["isco"]]) if COL["isco"] in df.columns else np.nan,
        "nace": curata(df[COL["nace"]]) if COL["nace"] in df.columns else np.nan,
    })
    d = d[d["tw_raw"].notna()]                           # angajații UE27 (telework definită)
    d["country"] = d["country_cod"].map(COD_TARA)
    d = d[d["country"].notna()]                          # doar cele 27 de state membre (cod 1–27)
    d["tw"] = d["tw_raw"].map(TW_COD)                    # NaN = "altele" (cod 5) / lipsă
    d["worry"] = (d["worry_raw"] >= WORRY_PRAG).astype(float).where(d["worry_raw"].notna())
    b = d["burnout"]
    d["exh"] = (b != 2).astype(float).where(b.notna())                       # epuizare globală
    emo_coduri = [1] if EMO_DOAR else [1, 3]
    d["exh_emo"] = b.isin(emo_coduri).astype(float).where(b.notna())         # epuizare emoțională
    d["exh_phys_only"] = (b == 4).astype(float).where(b.notna())             # exclusiv fizică
    d["anxiety"] = (d["anx_raw"] == 1).astype(float).where(d["anx_raw"].notna())
    d["depression"] = (d["dep_raw"] == 1).astype(float).where(d["dep_raw"].notna())
    return d


def pas5_individual(micro):
    print("\n=== PASUL 5. Regresii logistice ponderate (Tabelul 4) ===")
    d = pregateste_micro(micro)
    rez = []

    # ---- H2: telemuncă (referință = la sediu, post neteleworkabil; "altele" excluse)
    d2 = d[d["tw"].notna()].copy()
    for cat in FORME + ["onsite_tw"]:
        d2[f"tw_{cat}"] = (d2["tw"] == cat).astype(float)
    termeni = [f"tw_{c}" for c in FORME + ["onsite_tw"]]
    rezultate_h2 = [("worry", "Îngrijorare"), ("exh", "Epuizare (globală)"),
                    ("exh_emo", "Epuizare emoțională"), ("exh_phys_only", "Epuizare fizică")]
    for y, nume_y in rezultate_h2:
        dd = d2.dropna(subset=[y, "w", "age", "sex", "country"])
        X = matrice_X(dd, termeni)
        fit = logit_ponderat_cluster(X.values, dd[y].values, dd["w"].values,
                                     dd["country"].values, X.columns)
        for cat in FORME + ["onsite_tw"]:
            r = fit.loc[f"tw_{cat}"]
            rez.append(["H2", f"Telemuncă: {cat}", nume_y, len(dd), r.OR, r.IC95_jos, r.IC95_sus,
                        r.p, cat in FORME])

    # ---- H3: sprijinul managerului (per punct pe scala 1–5), toți angajații
    d["support"] = d["support"].astype(float)
    for y, nume_y in [("anxiety", "Anxietate"), ("exh", "Epuizare (globală)"),
                      ("depression", "Risc de depresie")]:
        dd = d.dropna(subset=[y, "support", "w", "age", "sex", "country"])
        X = matrice_X(dd, ["support"])
        fit = logit_ponderat_cluster(X.values, dd[y].values, dd["w"].values,
                                     dd["country"].values, X.columns)
        r = fit.loc["support"]
        rez.append(["H3", "Sprijinul managerului (per punct)", nume_y, len(dd),
                    r.OR, r.IC95_jos, r.IC95_sus, r.p, True])

    t4 = pd.DataFrame(rez, columns=["Ipoteza", "Variabilă explicativă", "Rezultat", "n", "OR",
                                    "IC95_jos", "IC95_sus", "p", "in_Tabelul4"])
    # Holm pentru cele 15 teste din Tabelul 4 (3 forme x 4 rezultate + 3 pentru H3)
    mask = t4["in_Tabelul4"]
    t4.loc[mask, "p_Holm"] = holm(t4.loc[mask, "p"].values)
    t4["semnificativ_dupa_Holm"] = t4["p_Holm"] < 0.05
    print(t4.round(3).to_string(index=False))
    t4.round(4).to_csv(OUT / "tabel4_regresii.csv", index=False)
    print("\n(rândurile cu in_Tabelul4=False = categoria de control 'la sediu, post teleworkabil'; "
          "nu intră în corecția Holm)")

    # ---- ROBUSTEȚE: aceleași modele, cu control suplimentar pentru ocupație (ISCO, 1 cifră)
    #      și sector (NACE, grupe largi), ca efecte fixe
    rob = []
    if d["isco"].isna().all() or d["nace"].isna().all():
        print("\n[robustețe] Variabilele ISCO/NACE lipsesc din date; modelele de robustețe nu au fost estimate.")
        rezultate_rob = []
    else:
        rezultate_rob = rezultate_h2
    def cu_ocupatie(dd, X):
        return pd.concat([X, pd.get_dummies(dd["isco"], prefix="isco", drop_first=True, dtype=float),
                          pd.get_dummies(dd["nace"], prefix="nace", drop_first=True, dtype=float)], axis=1)
    for y, nume_y in rezultate_rob:
        dd = d2.dropna(subset=[y, "w", "age", "sex", "country", "isco", "nace"])
        X = cu_ocupatie(dd, matrice_X(dd, termeni))
        fit = logit_ponderat_cluster(X.values, dd[y].values, dd["w"].values, dd["country"].values, X.columns)
        for cat in FORME + ["onsite_tw"]:
            r = fit.loc[f"tw_{cat}"]
            rob.append(["H2", f"Telemuncă: {cat}", nume_y, len(dd), r.OR, r.IC95_jos, r.IC95_sus, r.p])
    for y, nume_y in ([("anxiety", "Anxietate"), ("exh", "Epuizare (globală)"), ("depression", "Risc de depresie")]
                      if rezultate_rob else []):
        dd = d.dropna(subset=[y, "support", "w", "age", "sex", "country", "isco", "nace"])
        X = cu_ocupatie(dd, matrice_X(dd, ["support"]))
        fit = logit_ponderat_cluster(X.values, dd[y].values, dd["w"].values, dd["country"].values, X.columns)
        r = fit.loc["support"]
        rob.append(["H3", "Sprijinul managerului (per punct)", nume_y, len(dd), r.OR, r.IC95_jos, r.IC95_sus, r.p])
    t4b = pd.DataFrame(rob, columns=["Ipoteza", "Variabilă explicativă", "Rezultat", "n", "OR",
                                     "IC95_jos", "IC95_sus", "p"])
    print("\n[robustețe] Modele cu control pentru ocupație (ISCO) și sector (NACE):")
    print(t4b.round(3).to_string(index=False))
    t4b.round(4).to_csv(OUT / "tabel4b_robustete_ocupatie.csv", index=False)

    # ---- EXPLORATORIU: interacțiunea sprijin manager x telemuncă, pentru epuizare
    d2["tw_any"] = d2["tw"].isin(FORME).astype(float)
    d2["support"] = d2["support"].astype(float)
    dd = d2.dropna(subset=["exh", "support", "w", "age", "sex", "country"])
    X = matrice_X(dd, ["support", "tw_any"], cu_interactiune=("support", "tw_any"))
    fit = logit_ponderat_cluster(X.values, dd["exh"].values, dd["w"].values,
                                 dd["country"].values, X.columns)
    r = fit.loc["support:tw_any"]
    print(f"\n[exploratoriu] Interacțiune sprijin x telemuncă (epuizare): "
          f"OR = {r.OR:.2f}, IC95 [{r.IC95_jos:.2f}; {r.IC95_sus:.2f}], p = {r.p:.3f}")
    return t4



# %% ----------------------------------------------------------------------------
# DATE DIN SURSE REALE: Eurostat (xlsx) și indicatori pe țară calculați din microdate
# -------------------------------------------------------------------------------
def citeste_eurostat(path):
    """Citește exportul Eurostat lfst_hhwahty (xlsx, mai multe foi) și extrage foaia:
    sex = Total, vârsta = 18 ani și peste, gospodărie = Total. Returnează year, RO, EU27."""
    x = pd.ExcelFile(path)
    for nume in x.sheet_names[1:]:
        t = x.parse(nume, header=None)
        if [t.iloc[i, 2] for i in (5, 6, 7)] == ["Total", "18 years or over", "Total"]:
            break
    else:
        raise SystemExit("Nu am găsit foaia Total / 18 years or over / Total în fișierul Eurostat.")
    hdr = t.iloc[10]
    col_an = {}
    for c in t.columns:
        try:
            col_an[int(float(hdr[c]))] = c
        except (ValueError, TypeError):
            pass
    def serie(eticheta):
        r = t[t[0].astype(str).str.startswith(eticheta)].iloc[0]
        return [float(r[c]) for _, c in sorted(col_an.items())]
    return pd.DataFrame({"year": sorted(col_an), "RO": serie("Romania"),
                         "EU27": serie("European Union - 27")})


def indicatori_din_microdate(micro):
    """Calculează, pentru fiecare țară, procentele ponderate (weight_core) din Tabelul 1.
    Rândul "EU27" = procent cumulat ponderat pe cele 27 de state (NU media publicată de Eurofound)."""
    d = micro.copy()
    d["country"] = d[COL["country"]].map(COD_TARA_TOATE)
    d = d[d["country"].notna()]
    w = pd.to_numeric(d[COL["weight"]], errors="coerce")
    tw = pd.to_numeric(d[COL["tw"]], errors="coerce")
    sm, sc = curata(d["support_manager"]), curata(d["support_colleagues"])
    an, bu = curata(d[COL["anxiety"]]), curata(d[COL["burnout"]])
    de, wo = curata(d[COL["depression"]]), curata(d[COL["worry"]])
    ed = curata(d["emot_disturb"])
    eng = pd.to_numeric(d["engagecat"], errors="coerce")
    strain = pd.to_numeric(d["strain_high"], errors="coerce")
    # (coloană, condiție, bază de calcul = respondenți cu valoare validă)
    spec = {
        "telework": (tw.isin([3, 4, 6]), tw.notna()),          # normă întreagă + hibrid + ocazională
        "manager_support": (sm >= 4, sm.notna()),              # "adesea" + "întotdeauna"
        "colleague_support": (sc >= 4, sc.notna()),
        "anxiety": (an == 1, an.notna()),
        "exhaustion": (bu.isin([1, 3, 4]), bu.notna()),        # = 100 – % fără burnout
        "depression_risk": (de == 1, de.notna()),
        "worry": (wo >= WORRY_PRAG, wo.notna()),
        "disturbing": (ed >= 4, ed.notna()),
        "high_tension": (strain == 2, strain.notna()),
        "high_engagement": (eng == 3, eng.notna()),
        "tw_full": (tw == 3, tw.notna()),
        "tw_hybrid": (tw == 6, tw.notna()),
        "tw_occasional": (tw == 4, tw.notna()),
        "tw_other_categories": (~tw.isin([3, 4, 5, 6]), tw.notna()),   # la sediu (1, 2), fără "altele" (cod 5)
    }
    def pondere(grup_mask):
        out = {}
        for nume, (cond, baza) in spec.items():
            m = grup_mask & baza
            out[nume] = 100 * w[m & cond].sum() / w[m].sum()
        return out
    rows = [{"country": c, **pondere(d["country"] == c)} for c in sorted(d["country"].unique())]
    rows.append({"country": "EU27", **pondere(d["country"].isin(EU27))})
    return pd.DataFrame(rows)

def ic_romania(micro, cod_ro=24):
    """IC 95% pentru valorile României din Tabelul 2: aproximare normală, cu mărimea
    efectivă a eșantionului (Kish), n_eff = (suma w)^2 / suma w^2, pentru a ține cont de ponderare."""
    ro = indicatori_din_microdate(micro[micro[COL["country"]] == cod_ro]).set_index("country").loc["RO"]
    d = micro[micro[COL["country"]] == cod_ro]
    w = pd.to_numeric(d[COL["weight"]], errors="coerce")
    tw = pd.to_numeric(d[COL["tw"]], errors="coerce")
    baze = {"telework": tw.notna(), "manager_support": curata(d["support_manager"]).notna(),
            "colleague_support": curata(d["support_colleagues"]).notna(),
            "anxiety": curata(d[COL["anxiety"]]).notna(), "exhaustion": curata(d[COL["burnout"]]).notna(),
            "depression_risk": curata(d[COL["depression"]]).notna(), "worry": curata(d[COL["worry"]]).notna(),
            "disturbing": curata(d["emot_disturb"]).notna(),
            "high_tension": pd.to_numeric(d["strain_high"], errors="coerce").notna(),
            "high_engagement": pd.to_numeric(d["engagecat"], errors="coerce").notna()}
    linii = []
    for c, nume in INDICATORI.items():
        ww = w[baze[c]]
        n_eff = ww.sum() ** 2 / (ww ** 2).sum()
        p = ro[c] / 100
        se = np.sqrt(p * (1 - p) / n_eff)
        linii.append([nume, 100 * p, 100 * (p - 1.96 * se), 100 * (p + 1.96 * se), int(baze[c].sum()), n_eff])
    t = pd.DataFrame(linii, columns=["Indicator", "RO", "IC95_jos", "IC95_sus", "n", "n_efectiv"])
    print("\nIC 95% pentru valorile României (Tabelul 2):")
    print(t.round(1).to_string(index=False))
    t.round(1).to_csv(OUT / "tabel2_ic_romania.csv", index=False)
    return t


# %% ----------------------------------------------------------------------------
# RULARE
# -------------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="generează și folosește date sintetice")
    args = ap.parse_args()
    if args.demo:
        genereaza_demo()
        print("!!! DATE SINTETICE – rezultatele de mai jos NU sunt reale !!!")

    if args.demo:
        ag = pd.read_csv(DATA / "ewcts_indicatori_tara.csv")
        eurostat = pd.read_csv(DATA / "eurostat_lfst_hhwahty.csv")
        micro = pd.read_csv(DATA / "microdate_demo.csv")
    else:
        micro = pd.read_stata(FISIER_MICRO, convert_categoricals=False)   # păstrează codurile numerice
        eurostat = citeste_eurostat(FISIER_EUROSTAT)
        if FISIER_AGREGATE.exists():
            ag = pd.read_csv(FISIER_AGREGATE)
            print("Indicatori pe țară: fișierul Eurofound", FISIER_AGREGATE.name)
        else:
            ag = indicatori_din_microdate(micro)
            ag.round(2).to_csv(OUT / "indicatori_tara_calculati.csv", index=False)
            print("Indicatori pe țară: CALCULAȚI din microdate (rândul EU27 = cumulat ponderat, "
                  "nu media publicată de Eurofound)")

    ag = pas1_validare(ag)
    pas2_h1(ag, eurostat)
    pas3_profil(ag)
    if not args.demo:
        ic_romania(micro)
    pas4_spearman(ag)
    pas5_individual(micro)
    print("\nGata. Tabelele și figura sunt în folderul:", OUT.resolve())
