"""
stats_utils.py
==============
Statistiska hjälpfunktioner för analysen av hälsostudien.

Funktionerna är flyttade från Del 1 och gjorda återanvändbara:
de tar data som indata och returnerar resultat, utan utskrifter/print.
Funktioner som använder slump tar en numpy-generator (`rng`) som
parameter så att resultaten blir reproducerbara.
"""

import numpy as np
import pandas as pd
from scipy import stats


def describe_columns(df: pd.DataFrame, cols: list | str ) -> pd.DataFrame:
    """
    Beräkna medel, median, min och max för valda kolumner.
    """
    return df[cols].agg(["mean", "median", "min", "max"])




def simulate_disease(p: float, n: int, rng=None) -> np.ndarray:
    """
    Simulera sjukdomsstatus (0/1) för n personer med sannolikheten p.

    Parameters
    ----------
    p : float - Sannolikhet för sjukdom (mellan 0 och 1).
    n : int - Antal simulerade personer.
    rng : numpy.random.Generator, optional - Slumpgenerator.

    Returns
    -------
    numpy.ndarray - Array med 0 (frisk) och 1 (sjuk).
    """
    rng = np.random.default_rng if rng is None else rng
    sjuk_groups = [0, 1]
    return rng.choice(sjuk_groups, size=n, p=[1-p, p])
    


def ci_mean_normal(x, confidence=0.95) -> tuple[float, float]:
    """
    Konfidensintervall (KI) för medelvärdet med normalapproximation.

    Beräknas som medel ± z * (s / sqrt(n)), där z hämtas från
    standardnormalfördelningen.

    Parameters
    ----------
    x : array-like - Observationer.

    confidence : float, default 0.95 - Konfidensnivå.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    mean = float(np.mean(x))         
    se = float(np.std(x, ddof=1)) / np.sqrt(n)       # stickprovsstandardfel
    
    alpha = (1 - confidence) / 2                     # 2.5:e procentilen och 97.5:e procentilen
    z = stats.norm.ppf(1 - alpha)                    # ppf: percent point function

    return mean - z * se, mean + z * se



def ci_mean_bootstrp(x, n_boot=10_000, confidence=0.95, rng=None) -> tuple[float, float, np.ndarray]:
    """
    Konfidensintervall (KI) för medelvärdet med bootstrap (percentilmetoden).

    Drar `n_boot` nya stickprov med återläggning (vektoriserat som en
    matris med `n_boot` rader) och tar percentilerna av deras medelvärden.

    Parameters
    ----------
    x : array-like - Observationer.
    n_boot : int, default 10 000 - Antal bootstrapsampel.
    confidence : float, default 0.95 - Konfidensnivå.
    rng : numpy.random.Generator, optional
        Slumpgenerator. Om None skapas en ny utan seed.

    Returns
    -------
    tuple (nedre gräns, övre gräns, array med alla bootstrapmedelvärden).
    """
    rng = np.random.default_rng() if rng is None else rng
    x = np.asarray(x, dtype=float)
    samples = rng.choice(x, size=(n_boot, len(x)), replace=True)    # generates all of bootstrap resamples at once in a 2D matrix (rows(n_boot) & coumns(len(x))), avoiding a slow Python for-loop
    boot_means = samples.mean(axis=1)                               # calculates the average (mean) of each individual bootstrap sample (each row if axis=1, or each column of axis=0). Turning the 2D matrix into a 1D list of simulated means

    alpha = (1 - confidence) / 2                                    # 2.5:e procentilen och 97.5:e procentilen
    lo, hi = np.percentile(boot_means, [100*alpha, 100*(1 - alpha)])
    return float(lo), float(hi), np.asarray(boot_means, dtype=float)



def welch_ttest(group1, group2, alternative="greater") -> dict:
    """
    Welchs t-test för skillnad i medelvärde mellan två grupper.

    Antar inte lika varianser. Med alternative="greater" testas
    H1: medel(group1) > medel(group2).

    Parameters
    ----------
    group1, group2 : array-like - Observationer i respektive grupp.
    alternative : {"two-sided", "greater", "less"}, default "greater" Mothypotesensriktning.

    Returns
    -------
    dict - Nycklar: "t", "p", "dof", "diff" (medel1 - medel2).
    """
    g1, g2 = np.asarray(group1, dtype=float), np.asarray(group2, dtype=float)
    res = stats.ttest_ind(g1, g2, equal_var=False, alternative=alternative)
    return {"t": res.statistic, "p": res.pvalue, "dof": res.df,
            "diff": g1.mean() - g2.mean()}



def cohens_d(group1, group2) -> float:
    """
    Effektstorlek (Cohen's d) med poolad standardavvikelse.

    Parameters
    ----------
    group1, group2 : array-like - Observationer i respektive grupp.

    Returns
    -------
    float - (medel1 - medel2) / poolad standardavvikelse.
    """
    g1, g2 = np.asarray(group1, dtype=float), np.asarray(group2, dtype=float)
    n1, n2 = len(g1), len(g2)

    pooled_sd = np.sqrt(((n1 - 1) * g1.var(ddof=1) + (n2 - 1) * g2.var(ddof=1))
                        / (n1 + n2 - 2))
    return (g1.mean() - g2.mean()) / pooled_sd



def bootstrap_diff(group1, group2, n_boot=10_000, confidence=0.95, rng=None) -> dict:
    """
    Bootstrap av skillnaden i medelvärde mellan två grupper.

    Varje grupp återsamplas separat med återläggning.

    Parameters
    ----------
    group1, group2 : array-like - Observationer i respektive grupp.
    n_boot : int, default 10 000 - Antal bootstrapsampel.
    confidence : float, default 0.95 - Konfidensnivå.
    rng : numpy.random.Generator, optional
        Slumpgenerator. Om None skapas en ny utan seed.

    Returns
    -------
    dict - Nycklar: "diffs" (alla bootstrapskillnader), "ci" (nedre, övre),
        "p_one_sided" (andel skillnader <= 0).
    """
    
    rng = np.random.default_rng() if rng is None else rng
    g1, g2 = np.asarray(group1, dtype=float), np.asarray(group2, dtype=float)
    
    samples_g1 = rng.choice(g1, size=(n_boot, len(g1)), replace=True)    # generates all of bootstrap resamples at once in a 2D matrix (rows(n_boot) & coumns(len(x))), avoiding a slow Python for-loop
    samples_g2 = rng.choice(g2, size=(n_boot, len(g1)), replace=True)    # generates all of bootstrap resamples at once in a 2D matrix (rows(n_boot) & coumns(len(x))), avoiding a slow Python for-loop
   
    m1 = samples_g1.mean(axis=1)                                         # calculates the average (mean) of each individual bootstrap sample (each row if axis=1, or each column of axis=0). Turning the 2D matrix into a 1D list of simulated means
    m2 = samples_g2.mean(axis=1)                                         # calculates the average (mean) of each individual bootstrap sample (each row if axis=1, or each column of axis=0). Turning the 2D matrix into a 1D list of simulated means
    diffs = m1 - m2
    
    alpha = (1 - confidence) / 2                                          # 2.5:e procentilen och 97.5:e procentilen
    lo, hi = np.percentile(diffs, [100*alpha, 100*(1 - alpha)])
    return {"diffs": diffs, "ci": (float(lo), float(hi)), "p_one_sided": np.mean(diffs <= 0)}



def estimate_power_by_simulation(true_diff, n1: int, n2: int, sd: float, base_mean=0.0, alpha=0.05, n_sims=1000, rng=None) -> float:
    """
    Skatta power för Welchs ensidiga t-test med simulering.

    Simulerar `n_sims` dataset där grupp 1 har medel base_mean + true_diff
    och grupp 2 har medel base_mean (båda normalfördelade med samma sd),
    och räknar andelen gånger testet ger p < alpha.

    Parameters
    ----------
    true_diff : float - Sann skillnad i medelvärde (grupp 1 - grupp 2).
    n1, n2 : int - Gruppstorlekar.
    sd : float - Standardavvikelse i båda grupperna.
    base_mean : float, default 0.0 - Medelvärde i grupp 2.
    n_sims : int, default 1000 - Antal simuleringar.
    alpha : float, default 0.05 - Signifikansnivå.
    rng : numpy.random.Generator, optional - Slumpgenerator.

    Returns
    -------
    float - Skattad power (andel signifikanta test).
    """
    rng = np.random.default_rng() if rng is None else rng
    
    g1 = rng.normal(base_mean + true_diff, sd, size=(n_sims, n1))    # simulerade g1
    g2 = rng.normal(base_mean, sd, size=(n_sims, n2))                # simulerade g2

    res = stats.ttest_ind(g1, g2, axis=1, equal_var=False, alternative="greater")
    return np.mean(res.pvalue < alpha)
        
        
                

def power_curve(diffs, n1: int, n2: int, sd: float, base_mean=0.0, alpha=0.05, n_sims=1000, rng=None) -> pd.DataFrame:

    """
    Beräkna simulerad power för flera sanna skillnader.

    Parameters
    ----------
    diffs : array-like - Sanna skillnader att testa.
    övriga parametrar : se `estimate_power_by_simulation`.

    Returns
    -------
    pandas.DataFrame - Kolumner "true_diff" och "power".
    """
    
    rng = np.random.default_rng() if rng is None else rng
    diffs = np.arange(0, 6.5, 0.5)
    powers = [estimate_power_by_simulation(diff, n1, n2, sd, base_mean, alpha, n_sims, rng=None) for diff in diffs]
    
    return pd.DataFrame({"Sann skillnad": diffs, "Power(%)": np.round(np.array(powers) * 100, 1)})



def linear_regression(x, y):
    """
    Linjär regression med minsta kvadrat-metoden (linjär algebra).

    Bygger designmatrisen [1, X] och löser y = Xβ med normalekvationerna metoden.

    Parameters
    ----------
    x : array-like, shape (n,) eller (n, p) - Förklarande variabler (utan interceptkolumn).
    y : array-like, shape (n,) - Responsvariabel.

    Returns
    -------
    dict
        "beta" : ndarray - [intercept, koef_1, ..., koef_p]
        "y_pred" : ndarray - Predikterade värden.
        "residuals" : ndarray - y - y_pred.
        "r2" : float - Förklaringsgrad.
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ones = np.ones(len(x))          # alltid EN kolumn med ettor, oavsett antal variabler

    # Designmatris: kolumn med ettor (intercept) + x
    X = np.column_stack([ones, x])

    # Metod: normalekvationerna:
    beta_hat_norm = np.linalg.inv(X.T @ X) @ X.T @ y
    intercept, slope = beta_hat_norm[0], beta_hat_norm[1]

    # Förklaringsgrad R²
    y_pred = X @ beta_hat_norm
    residuals = y - y_pred
    ss_res = residuals @ residuals                  # summa av kvadrerade residualer (samma som: np.sum(residuals**2))
    ss_tot_mean = (y - y.mean()) @ (y - y.mean())   # total variation
    r2 = 1 - ss_res / ss_tot_mean

    return {
        "beta": beta_hat_norm,
        "y_pred": y_pred,
        "residuals": residuals,
        "r2": r2
        }
    
