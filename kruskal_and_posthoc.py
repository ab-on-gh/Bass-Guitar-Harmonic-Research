"""TODO: SAVE RESULTS TO A READABLE RESULT & NESTED DICTIONARY TO GITHUB, add effect sizes"""

import pandas as pd
from scipy import stats
import scikit_posthocs as sp

df = pd.read_csv("~/research/dataset.csv").dropna()

df['combined'] = df['technique'] + "_" + df['string (note)']

harmonics = ["h2", "h3", "h4", "h5", "h6", "h7", "h8", "h9", "h10"]
harmonic = harmonics[1]

def run_kruskal_and_dunn(dataframe, group_col, value_col, p_adjust='holm'):
    # print(f"\n{'='*50}")
    # print(f"ANALYSIS BY: {group_col.upper()}")
    # print(f"{'='*50}")
    
    groups = [group[value_col].values for _, group in dataframe.groupby(group_col)]
    
    h_stat, p_val = stats.kruskal(*groups)
    # print(f"Kruskal-Wallis H = {h_stat:.4f}, p-value = {p_val:.4e}")
    
    dunn_df = sp.posthoc_dunn(
            dataframe, 
            val_col=value_col, 
            group_col=group_col, 
            p_adjust=p_adjust
        )

    k = len(groups)
    n = sum(len(g) for g in groups)

    eta_squared = (h_stat - k + 1) / (n - k)

    dictionary = {
        "h_stat": h_stat,
        "p_val": p_val,
        "eta_squared": eta_squared,
        "dunn": dunn_df,
    }
    return dictionary

technique = {}
string = {}
combined = {}

for h in harmonics:
    technique[h] = run_kruskal_and_dunn(df, 'technique', harmonic)
    string[h] = run_kruskal_and_dunn(df, 'string (note)', harmonic)
    combined[h] = run_kruskal_and_dunn(df, 'combined', harmonic)