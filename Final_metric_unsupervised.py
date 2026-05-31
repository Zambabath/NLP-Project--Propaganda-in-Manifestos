import pandas as pd
from functools import reduce

def calculate_manifesto_scores_unsupervised(vote_share):
    #Data
    df_emotions = pd.read_csv("master_party_summary.csv")            
    df_simplicity = pd.read_csv("master_simplicity_summary.csv")     
    df_certainty = pd.read_csv("master_certainty_summary.csv")       
    df_repetition = pd.read_csv("master_party_repetition_summary.csv")

    #Merge
    dataframes = [df_emotions, df_simplicity, df_certainty, df_repetition]
    def merging(left, right):
        merge_keys = ['Party']
        if 'Year' in left.columns and 'Year' in right.columns:
            merge_keys.append('Year')
        other_overlaps = set(left.columns).intersection(set(right.columns)) - set(merge_keys)
        right_clean = right.drop(columns=list(other_overlaps))
        return pd.merge(left, right_clean, on=merge_keys, how='inner')

    df_master = reduce(merging, dataframes)
    
    #Calculate repetition density
    df_master['Repetition_Density'] = df_master['Repeated Root Words'] / df_master['Total Meaningful Words']

    #Min max scaling
    metrics_to_scale = {
        'Fear': 'Fear',
        'Hope': 'Hope',
        'Simplicity Ratio': 'Simplicity',
        'Certainty': 'Certainty',
        'Repetition_Density': 'Repetition'
    }
    
    for raw_col, clean_name in metrics_to_scale.items():
        min_val = df_master[raw_col].min()
        max_val = df_master[raw_col].max()
        if max_val > min_val:
            df_master[f'{clean_name}_Index'] = ((df_master[raw_col] - min_val) / (max_val - min_val)) * 100
        else:
            df_master[f'{clean_name}_Index'] = 0.0

    #Calculate the Propaganda Score
    df_master['Final_Propaganda_Score'] = df_master[
        ['Fear_Index', 'Hope_Index', 'Simplicity_Index', 
         'Certainty_Index', 'Repetition_Index']
    ].mean(axis=1)

    results_df = df_master.sort_values(by='Final_Propaganda_Score', ascending=False)
    results_df.to_csv("Final_Propaganda_Index_Scores_unsupervised.csv", index=False)

    #########################################
    #Some checks to make sure it looks right
    vote_share['Party'] = vote_share['Party'].str.upper().str.replace('LIBDEM', 'LIBERALDEMOCRATS')
    
    #Clean master party names to ensure a perfect merge
    df_master['Party'] = df_master['Party'].str.upper().str.replace('LIBDEM', 'LIBERALDEMOCRATS')
    
    df_merged = pd.merge(df_master, vote_share, on=['Year', 'Party'], how='inner')
    
    #Calculate the Pearson correlation
    correlation = df_merged['Final_Propaganda_Score'].corr(df_merged['Vote_Share'])
    
    print(f"Correlation: {correlation:.3f}")