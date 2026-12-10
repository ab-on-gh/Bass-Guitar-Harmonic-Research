"""TODO: SAVE RESULTS TO A READABLE RESULT & NESTED DICTIONARY TO GITHUB, add effect sizes"""

import pandas as pd
from scipy import stats
import scikit_posthocs as sp

df = pd.read_csv("~/research/dataset.csv").dropna()

df['combined'] = df['technique'] + "_" + df['string (note)']

harmonics = ["h2", "h3", "h4", "h5", "h6", "h7", "h8", "h9", "h10"]
harmonic = harmonics[1]

def run_kruskal_and_dunn(dataframe, group_col, value_col, p_adjust='holm'):
    print(f"\n{'='*50}")
    print(f"ANALYSIS BY: {group_col.upper()}")
    print(f"{'='*50}")
    
    groups = [group[value_col].values for _, group in dataframe.groupby(group_col)]
    
    h_stat, p_val = stats.kruskal(*groups)
    print(f"Kruskal-Wallis H = {h_stat:.4f}, p-value = {p_val:.4e}")
    
    if p_val < 0.05:
        print(f"\nDunn's Post-Hoc Pairwise Matrix (adjusted via {p_adjust}):")
        dunn_df = sp.posthoc_dunn(
            dataframe, 
            val_col=value_col, 
            group_col=group_col, 
            p_adjust=p_adjust
        )
        print(dunn_df.round(4))
    else:
        print("\n Omnibus test not significant (p >= 0.05); skipping post-hoc.")

run_kruskal_and_dunn(df, 'technique', harmonic)
run_kruskal_and_dunn(df, 'string (note)', harmonic)
run_kruskal_and_dunn(df, 'combined', harmonic)