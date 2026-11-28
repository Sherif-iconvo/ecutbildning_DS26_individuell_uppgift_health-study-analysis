# ecutbildning_DS26_individuell_uppgift_health-study-analysis
# Hälsostudie – analys - Del2

Individuell uppgift i kursen DS26 (EC Utbildning). Analys av data från en hälsostudie med Python och Jupyter Notebook.

## Om projektet

Datasetet innehåller information om 800 deltagare: ålder, kön, längd, vikt, systoliskt blodtryck, kolesterol, rökvanor och om de har en viss sjukdom.

**Del 1 – Grundläggande analys och statistik - som är redan gjort och inskickat.** (branch `del1`, notebook `01_del1_grundlaggande_analys.ipynb`).


**Del 2 – Fördjupning och pipeline** (branch `del2`, notebook `02_del2_fordjupning_pipeline.ipynb`):
- **Strukturerad kod:** återanvändbara funktioner i modulen `src/stats_utils.py`
- **Klassen `HealthAnalyzer`** (`src/health_analyzer.py`) som samlar data och analysmetoder: beskrivande statistik, konfidensintervall, gruppjämförelser, regression och visualisering
- **Linjär algebra i praktiken:** enkel linjär regression (blodtryck ~ ålder) med numpy via normalekvationerna β = (XᵀX)⁻¹Xᵀy, verifierad med scikit-learn
- **Utökad analys:** sjukdomsandel per kön och rökning med 95 % konfidensintervall
- **Multipel regression:** blodtryck ~ ålder + vikt + kolesterol + kön + rökning, jämförd med den enkla modellen (R², justerad R², RMSE), med konfidensintervall och p-värden från statsmodels och kontroll med pairs bootstrap

### Huvudresultat Del 2
- Ålder förklarar cirka 37 % av variationen i blodtryck (≈ 0,54 mmHg per år).
- Ålder och vikt har signifikanta effekter; kolesterol, kön och rökning har det inte när övriga variabler hålls konstanta. Kolesterolets samband med blodtryck förklaras till stor del av ålder (confounding).

## Projektstruktur

```
├── data/
│   └── health_study_dataset.csv
├── notebooks/
│   ├── 01_del1_grundlaggande_analys.ipynb
│   └── 02_del2_fordjupning_pipeline.ipynb
├── src/
│   ├── __init__.py
│   ├── stats_utils.py          # statistiska hjälpfunktioner
│   └── health_analyzer.py      # klassen HealthAnalyzer
├── requirements.txt
└── README.md
```

## Dataset

`data/health_study_dataset.csv`

| Kolumn | Beskrivning |
|---|---|
| `age` | Ålder (år) |
| `sex` | Kön (M/F) |
| `height` | Längd (cm) |
| `weight` | Vikt (kg) |
| `systolic_bp` | Systoliskt blodtryck (mmHg) |
| `cholesterol` | Kolesterol (mmol/L) |
| `smoker` | Rökare (Yes/No) |
| `disease` | Sjukdom (0/1) |

## Krav

- **Python 3.14.7**
- Paketen i `requirements.txt` (bl.a. pandas, numpy, matplotlib, scipy, statsmodels, scikit-learn)

## Installation och körning

1. Klona repot (branch `del2`) och gå till projektmappen:
   ```bash
   git clone -b del2 https://github.com/Sherif-iconvo/ecutbildning_DS26_individuell_uppgift_health-study-analysis.git
   cd ecutbildning_DS26_individuell_uppgift_health-study-analysis
   ```

2. Skapa och aktivera en virtuell miljö:
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS/Linux:
   source .venv/bin/activate
   ```

3. Installera paketen:
   ```bash
   pip install -r requirements.txt
   ```

4. Öppna notebooken i Jupyter eller VS Code och kör **Restart & Run All**:
   - Del 2: `notebooks/02_del2_fordjupning_pipeline.ipynb`

## Reproducerbarhet

- Data läses med relativ sökväg (`../data/health_study_dataset.csv`).
- Slump-seed sätts i början av notebookarna (`np.random.seed(42)`). Funktionerna i `src/` och klassen `HealthAnalyzer` använder dessutom en egen slumpgenerator (`np.random.default_rng(seed)`), så alla simuleringar och bootstrap-resultat blir desamma vid varje körning.
- Del 2-notebooken lägger till projektroten i `sys.path` så att modulerna i `src/` kan importeras utan installation.
- Notebookarna körs från topp till botten utan fel.
