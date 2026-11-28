"""
health_analyzer.py
==================
Klassen HealthAnalyzer samlar data och analysmetoder för hälsostudien.

Beräkningarna görs med funktionerna i `stats_utils`; klassen håller
reda på datan, kolumnnamnen och slumpgeneratorn så att analyserna kan
köras med korta, tydliga anrop.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import src.stats_utils as utils
from sklearn.linear_model import LinearRegression

class HealthAnalyzer:
    """
    Analysverktyg för hälsostudiens dataset.

    Parameters
    ----------
    df : pandas.DataFrame - Data med minst kolumnerna i `REQUIRED_COLS`.
    seed : int, default 42 - Seed för klassens slumpgenerator (bootstrap, simuleringar).

    Attributes
    ----------
    df : pandas.DataFrame - Kopia av indata.
    rng : numpy.random.Generator
        Slumpgenerator som används av alla slumpbaserade metoder.

    """

    def __init__(self, df, seed=42):
        self._validate(df)                          # Validation in the constructor, so if a required column is missing, we get a clear error immediately.
        self.df = df.copy()                         # The class works on its own copy, so the original data isn't accidentally changed.
        self.seed = seed
        self.rng = np.random.default_rng(seed)      # The class gets its own rng. All random analyses through the class are reproducible with one seed.


    @classmethod
    def from_csv(cls, path: str | Path | None = None, seed=42):
        """
        Skapa en HealthAnalyzer direkt från en CSV-fil.

        Parameters
        ----------
        path : str or pathlib.Path - Sökväg till CSV-filen.
        seed : int, default 42 - Seed för slumpgeneratorn.

        Returns
        -------
        HealthAnalyzer
        """
        return cls(pd.read_csv(path), seed=seed)


    def __repr__(self):
        return (f"HealthAnalyzer(n={len(self.df)}, "
                f"kolumner={len(self.df.columns)}, seed={self.seed})")



    # Interna hjälpmetoder

    NUMERIC_COLS = ["age", "weight", "height", "systolic_bp", "cholesterol"]
    REQUIRED_COLS = NUMERIC_COLS + ["sex", "smoker", "disease"]

    def _validate(self, df):
        missing = [c for c in self.REQUIRED_COLS if c not in df.columns]   
        if missing:
            raise ValueError(f"Saknade kolumner i datan: {missing}")



    
    # Beskrivande statistik

    def summary(self, cols=None):
        """
        Medel, median, min och max för numeriska kolumner.

        Parameters
        ----------
        cols : list of str, optional
            Kolumner att sammanfatta. Standard: `NUMERIC_COLS`.

        Returns
        -------
        pandas.DataFrame
        """
        return utils.describe_columns(self.df, cols or self.NUMERIC_COLS)


    def disease_rate(self, by=None):
        """
        Andel med sjukdom, totalt eller per grupp.

        Parameters
        ----------
        by : str, optional
            Kolumn att gruppera på (t.ex. "sex" eller "smoker").

        Returns
        -------
        float or pandas.Series
            Total andel om `by` är None, annars andel per grupp.
        """
        if by is None:
            return self.df["disease"].mean()
        return self.df.groupby(by)["disease"].mean()



    # Inferens

    def ci_mean(self, col, method="normal", n_boot=10_000, confidence=0.95) -> tuple[float, float, np.ndarray]:
        """
        Konfidensintervall för medelvärdet av en kolumn.

        Parameters
        ----------
        col : str - Kolumnnamn.
        method : {"normal", "bootstrap"}, default "normal"
            Metod för intervallet.
        confidence : float, default 0.95 - Konfidensnivå.
        n_boot : int, default 10 000
            Antal bootstrapsampel (endast för method="bootstrap").

        Returns
        -------
        tuple of float - (nedre gräns, övre gräns).
        """
        x = self.df[col]

        if method == "normal":
            return utils.ci_mean_normal(x, confidence)
        if method == "bootstrap":
            lo, hi, _ = utils.ci_mean_bootstrp(x, n_boot, confidence, rng=self.rng)
            return lo, hi
        else:
            raise ValueError("method måste vara 'normal' eller 'bootstrap'")



    def compare_groups(self, value_col, group_col, group1, group2, alternative="greater", n_boot=10_000):
        """
        Jämför medelvärdet av `value_col` mellan två grupper.

        Kör Welchs t-test, beräknar Cohens d och gör bootstrap av
        skillnaden. Riktningen är group1 - group2.

        Parameters
        ----------
        value_col : str
            Variabeln som jämförs (t.ex. "systolic_bp").
        group_col : str
            Grupperingskolumn (t.ex. "smoker").
        group1, group2 : str
            Gruppernas värden (t.ex. "Yes", "No").
        alternative : {"two-sided", "greater", "less"}, default "greater"
            Mothypotesens riktning.
        n_boot : int, default 10 000 - Antal bootstrapsampel.

        Returns
        -------
        dict
            Nycklar: "n1", "n2", "mean1", "mean2", "diff", "t", "p",
            "cohens_d", "boot_ci_low", "boot_ci_hi","boot_p".
        """

        g1 = self.df.loc[self.df[group_col] == group1, value_col].values
        g2 = self.df.loc[self.df[group_col] == group2, value_col].values
        
        welch = utils.welch_ttest(g1, g2, alternative=alternative)
        boot = utils.bootstrap_diff(g1, g2, n_boot=n_boot, rng=self.rng)
        
        return {
            "n1": len(g1),"n2": len(g2),
            "mean1": g1.mean(), "mean2": g2.mean(),
            "diff": welch["diff"],
            "t": welch["t"], "p": welch["p"],
            "cohens_d": utils.cohens_d(g1, g2),
            "boot_ci_low": boot["ci"][0], "boot_ci_hi": boot["ci"][1],
            "boot_p": boot["p_one_sided"]
            }


    # Regression:

    def linear_regression(self, target, features) -> dict:
        """
        Linjär regression av `target` på en eller flera förklarande variabler.

        Parameters
        ----------
        target : str - Responsvariabel (t.ex. "systolic_bp").
        features : str or list of str.

        Returns
        -------
        dict
            "beta" : ndarray - [intercept, koef_1, ..., koef_p]
            "y_pred" : ndarray - Predikterade värden.
            "residuals" : ndarray - y - y_pred.
            "r2" : float - Förklaringsgrad.
        """

        x = self.df[features]
        y = self.df[target]
        res =  utils.linear_regression(x, y)
        return {
                "beta": res["beta"],
                "y_pred": res["y_pred"],
                "residuals": res["residuals"],
                "r2": res["r2"]
                }



    def multipel_regression(self, target, features) -> dict:
            """
            Linjär regression av `target` på en eller flera förklarande variabler.

            Kategoriska variabler (t.ex. "sex", "smoker") görs om till 0/1-dummyvariabler
            där den första kategorin (alfabetiskt) är referens: F för sex, No för smoker.
    
            Parameters
            ----------
            target : str - Responsvariabel (t.ex. "systolic_bp").
            features : str or list of str - Förklarande variabel/variabler (t.ex. "age", "smoker").
    
            Returns
            -------
            dict
                "coefs" : pandas.Series - Intercept och koefficienter med namn.
                "beta" : ndarray - [intercept, koef_1, ..., koef_p]
                "y_pred" : ndarray - Predikterade värden.
                "residuals" : ndarray - y - y_pred.
                "r2" : float - Förklaringsgrad.
            """

            if isinstance(features, str):
                features = [features]

            X = pd.get_dummies(self.df[features], drop_first=True, dtype=float)
            y = self.df[target]
            res =  utils.linear_regression(X, y)

            return {
                    "coefs": pd.Series(res["beta"], index=["intercept"] + list(X.columns)),
                    "beta": res["beta"],
                    "y_pred": res["y_pred"],
                    "residuals": res["residuals"],
                    "r2": res["r2"]
                    }


    # Visualisering

    def plot_histogram(self, col, bins=30, ax=None):
        
        """
        Histogram för en kolumn med medelvärdet markerat.

        Parameters
        ----------
        col : str - Kolumnnamn.
        bins : int, default 30 - Antal staplar.
        ax : matplotlib.axes.Axes, optional
            Axel att rita i. Skapas om den saknas.

        Returns
        -------
        matplotlib.axes.Axes
        """

        if ax is None:
            _, ax = plt.subplots()
        data = self.df[col]
        ax.hist(data, bins=bins, color="lightsteelblue", edgecolor="white")
        ax.axvline(data.mean(), color="black", linestyle="-", label=f"Medel = {data.mean():.2f}")
        
        ax.set_title(f"Fördelning av {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Antal")
        ax.legend()
        return ax



    def plot_box_by(self, col, by, ax=None):
        """
        Boxplot för en kolumn uppdelad per grupp.

        Parameters
        ----------
        col : str - Variabeln som visas (t.ex. "weight").
        by : str - Grupperingskolumn (t.ex. "sex").
        ax : matplotlib.axes.Axes, optional
            Axel att rita i.

        Returns
        -------
        matplotlib.axes.Axes
        """

        if ax is None:
            _, ax = plt.subplots()
        
        groups = sorted(self.df[by].unique())
        data = [self.df.loc[self.df[by] == g, col] for g in groups]
        
        ax.boxplot(data, tick_labels=groups, showmeans=True)
        ax.set_title(f"{col} per {by}")
        ax.set_xlabel(by)
        ax.set_ylabel(col)
        return ax



    def plot_share(self, col, ax=None):
        """
        Stapeldiagram över andelen (%) i varje kategori.

        Parameters
        ----------
        col : str - Kategorisk kolumn (t.ex. "smoker").
        ax : matplotlib.axes.Axes, optional
            Axel att rita i.

        Returns
        -------
        matplotlib.axes.Axes
        """
        
        if ax is None:
            _, ax = plt.subplots()
        
        share = self.df[col].value_counts(normalize=True).sort_index() * 100

        bars = ax.bar(share.index, share.values, alpha=0.6, color=["seagreen", "indianred"])
        ax.bar_label(bars, fmt="%.1f%%")
        ax.set_title(f"Andel per kategori: {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Andel (%)")
        ax.grid(True, axis="y")
        ax.set_ylim(0, 100)
        plt.tight_layout()
        return ax



    def plot_regression(self, x_col, y_col, ax=None):
        """
        Spridningsdiagram med anpassad regressionslinje (enkel regression).

        Parameters
        ----------
        x_col : str - Förklarande variabel (x-axel).
        y_col : str - Responsvariabel (y-axel).
        ax : matplotlib.axes.Axes, optional
            Axel att rita i.

        Returns
        -------
        matplotlib.axes.Axes
        """

        if ax is None:
            _, ax = plt.subplots()

        x = self.df[x_col]
        y = self.df[y_col]
        # Spridningsdiagram + regressionslinje
        ax.scatter(x, y, alpha=0.6, s=15)
        x_line = np.linspace(x.min(), x.max(), 100)
        fit = self.linear_regression(y_col, x_col)
        intercept, slope = fit["beta"][0], fit["beta"][1]
        y_line = intercept + slope * x_line
        ax.plot(x_line, y_line, color="red", linewidth=2, label=f"y = {intercept:.1f} + {slope:.3f} · ålder  (R² = {fit["r2"]:.2f})")
        ax.set_title(f"{y_col} mot {x_col}")
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.legend()
        return ax

        
    
    def plot_reg_residual(self, x_col, y_col, ax=None):

        """
        Spridningsdiagram runt noll residualslinje.
        
        Parameters
        ----------
        x_col : str - Förklarande variabel (x-axel).
        y_col : str - Responsvariabel (y-axel).
        ax : matplotlib.axes.Axes, optional
                Axel att rita i.
        
        Returns
        -------
        matplotlib.axes.Axes
        """
        
        if ax is None:
            _, ax = plt.subplots()

        X_sk = self.df[[x_col]]                             # obs: dubbla hakparenteser → X måste vara 2D
        y = self.df[y_col].to_numpy()

        model = LinearRegression()
        model.fit(X_sk, y)
        y_pred = model.predict(X_sk)
        residuals = y - y_pred

        ax.scatter(y_pred, residuals, alpha=0.4, s=15)
        ax.axhline(0, color="red", linestyle="--")
        ax.set_title("Residuler")
        ax.set_xlabel(f"Predikerat {x_col}")
        ax.set_ylabel(f"Residual ({y_col})")
        return ax