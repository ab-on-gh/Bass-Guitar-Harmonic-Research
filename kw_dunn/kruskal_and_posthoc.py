"""TODO: SAVE RESULTS TO A READABLE RESULT & NESTED DICTIONARY TO GITHUB, add effect sizes"""

import pandas as pd
from scipy import stats
import scikit_posthocs as sp
import pickle

df = pd.read_csv("~/research/dataset.csv").dropna()

df['combined'] = df['technique'] + "_" + df['string (note)']

harmonics = ["h2", "h3", "h4", "h5", "h6", "h7", "h8", "h9", "h10"]
harmonic = harmonics[1]

def run_kruskal_and_dunn(dataframe, group_col, value_col, p_adjust='holm'):
    groups = [group[value_col].values for _, group in dataframe.groupby(group_col)]
    
    h_stat, p_val = stats.kruskal(*groups)    
    dunn_df = sp.posthoc_dunn(
            dataframe, 
            val_col=value_col, 
            group_col=group_col, 
            p_adjust=p_adjust
        )

    k = len(groups)
    n = sum(len(g) for g in groups)
    eta_squared = (h_stat - k + 1) / (n - k)

    print(f"Kruskal-Wallis H = {h_stat:.4f}, p-value = {p_val:.4e}, eta-squared: {eta_squared:.4f}, {group_col}, {value_col}")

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
    technique[h] = run_kruskal_and_dunn(df, 'technique', h)
    string[h] = run_kruskal_and_dunn(df, 'string (note)', h)
    combined[h] = run_kruskal_and_dunn(df, 'combined', h)

pickle.dump(technique, open('pooled_technique.pkl', 'wb'))

pickle.dump(string, open('pooled_string.pkl', 'wb'))

pickle.dump(combined, open('specific_string_technique.pkl', 'wb'))