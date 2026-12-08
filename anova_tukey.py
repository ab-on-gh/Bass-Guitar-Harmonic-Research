import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.multicomp import pairwise_tukeyhsd

df = pd.read_csv("dataset.csv")

string_col = "folder"
harmonics = ["h1", "h2", "h3", "h4", "h5", "h6", "h7", "h8", "h9", "h10"]

for h in harmonics:
    sub = (
        df[["technique", string_col, h]]
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .copy()
    )

    model = ols(f"{h} ~ C(technique) + C({string_col}) + C(technique):C({string_col})", data=sub).fit()
    anova_table = sm.stats.anova_lm(model, typ=3)

    print(f"=== Two-Way ANOVA (Type III), {h} ===")
    print(anova_table)

    tukey_tech = pairwise_tukeyhsd(
        endog=sub[h],
        groups=sub["technique"],
        alpha=0.05,
    )
    print("\n=== Tukey HSD: Techniques ===")
    print(tukey_tech.summary())

    tukey_string = pairwise_tukeyhsd(
        endog=sub[h],
        groups=sub[string_col],
        alpha=0.05,
    )
    print("\n=== Tukey HSD: Strings ===")
    print(tukey_string.summary())
