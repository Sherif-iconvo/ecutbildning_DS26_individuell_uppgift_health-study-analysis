# ecutbildning_DS26_individuell_uppgift_health-study-analysis
# Hälsostudie – analys

Individuell uppgift i kursen DS26 (EC Utbildning). Analys av data från en hälsostudie med Python och Jupyter Notebook.

## Om projektet

Datasetet innehåller information om 800 deltagare: ålder, kön, längd, vikt, systoliskt blodtryck, kolesterol, rökvanor och om de har en viss sjukdom.

**Del 1 – Grundläggande analys och statistik** (branch `del1`):
- Beskrivande statistik (medel, median, min, max) och visualiseringar
- Simulering av sjukdomsförekomst med `numpy.random`
- Konfidensintervall för medelblodtrycket (normalapproximation och bootstrap)
- Hypotesprövning: har rökare högre blodtryck än icke-rökare? (Welchs t-test och bootstrap)
- Power-simulering: hur säkert är hypotestestet?

## Projektstruktur

```
├── data/
│   └── health_study_dataset.csv
├── notebooks/
│   └── 01_del1_grundlaggande_analys.ipynb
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
- Paketen i `requirements.txt` (bl.a. pandas, numpy, matplotlib, scipy, statsmodels)

## Installation och körning

1. Klona repot och gå till projektmappen:
   ```bash
   git clone https://github.com/Sherif-iconvo/ecutbildning_DS26_individuell_uppgift_health-study-analysis.git

   cd ecutbildning_DS26_individuell_uppgift_health-study-analysis

   ```

2. Skapa och aktivera en virtuell miljö:
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   
   ```

3. Installera paketen:
   ```bash
   pip install -r requirements.txt
   ```

4. Öppna `notebooks/01_del1_grundlaggande_analys.ipynb` i Jupyter eller VS Code och kör **Restart & Run All**.

## Reproducerbarhet

- Data läses med relativ sökväg (`../data/health_study_dataset.csv`).
- Slump-seed sätts i början av notebooken (`np.random.seed(42)`), så alla simuleringar ger samma resultat vid varje körning.
- Notebooken körs från topp till botten utan fel.
