import pandas as pd
from functools import reduce
from Regression import run_manifesto_regression

def calculate_manifesto_scores(vote_share):
    #Weights
    weights_df = run_manifesto_regression(vote_share)
        
    #Convert the weights to a dictionary
    weights_data = {}
    for index, row in weights_df.iterrows():
        weights_data[row['Metric']] = {
            "weight": row['Weight_Multiplier'],
            "direction": row['Direction']
        }
        
    #Get all the csv files
    df_emotions = pd.read_csv("master_party_summary.csv")            
    df_simplicity = pd.read_csv("master_simplicity_summary.csv")     
    df_certainty = pd.read_csv("master_certainty_summary.csv")       
    df_repetition = pd.read_csv("master_party_repetition_summary.csv")

    #drop overlapping columns
    dataframes = [df_emotions, df_simplicity, df_certainty, df_repetition]
    


    def merging(left, right):
        #Merge on both Party and Year
        merge_keys = ['Party']
        if 'Year' in left.columns and 'Year' in right.columns:
            merge_keys.append('Year')
            
        #Drop any other overlapping columns
        other_overlaps = set(left.columns).intersection(set(right.columns)) - set(merge_keys)
        right_clean = right.drop(columns=list(other_overlaps))
        
        return pd.merge(left, right_clean, on=merge_keys, how='inner')

    df_master = reduce(merging, dataframes)

    raw_scores_list = []
    for index, row in df_master.iterrows():
        total_words = row.get('Total Meaningful Words', 0)
        repeated_roots = row.get('Repeated Root Words', 0)
        raw_repetition = (repeated_roots / total_words) if total_words > 0 else 0
        
        raw_scores_list.append({
            'Year': row['Year'],
            'Party': row['Party'],
            'Fear': row['Fear'],
            'Hope': row['Hope'],
            'Simplicity': row['Simplicity Ratio'],
            'Certainty': row['Certainty'],
            'Repetition': raw_repetition
        })
        
    df_raw = pd.DataFrame(raw_scores_list)

    #Min max scaling
    metrics = ['Fear', 'Hope', 'Simplicity', 'Certainty', 'Repetition']
    for m in metrics:
        min_val = df_raw[m].min()
        max_val = df_raw[m].max()

        if max_val > min_val:
            df_raw[f'{m}_Scaled'] = ((df_raw[m] - min_val) / (max_val - min_val)) * 100
        else:
            df_raw[f'{m}_Scaled'] = 0.0

    final_results = []

    def apply_weight(metric_name, scaled_score):
        metric_info = weights_data[metric_name]
        if metric_info["direction"] == "Positive":
            return scaled_score * metric_info["weight"]
        else:
            return (100 - scaled_score) * metric_info["weight"]

    #Apply weights
    for index, row in df_raw.iterrows():
        party = row['Party']
        year = row['Year']
        
        scores = {
            'Fear': row['Fear_Scaled'],
            'Hope': row['Hope_Scaled'],
            'Simplicity': row['Simplicity_Scaled'], 
            'Certainty': row['Certainty_Scaled'],
            'Repetition': row['Repetition_Scaled']
        }

        weighted_fear = apply_weight('Fear', scores['Fear'])
        weighted_hope = apply_weight('Hope', scores['Hope'])
        weighted_simplicity = apply_weight('Simplicity', scores['Simplicity'])
        weighted_certainty = apply_weight('Certainty', scores['Certainty'])
        weighted_repetition = apply_weight('Repetition', scores['Repetition'])

        final_score = weighted_fear + weighted_hope + weighted_simplicity + weighted_certainty + weighted_repetition

        final_results.append({
            'Year': year,
            'Party': party,
            'Final_Propaganda_Score': round(final_score, 2),
            'Fear_Index': round(scores['Fear'], 2),
            'Hope_Index': round(scores['Hope'], 2),
            'Simplicity_Index': round(scores['Simplicity'], 2),
            'Certainty_Index': round(scores['Certainty'], 2),
            'Repetition_Index': round(scores['Repetition'], 2)
        })

        print(f"Final manifesto score: {party} ({year}) | {final_score:.2f} / 100")

    results_df = pd.DataFrame(final_results)
    results_df = results_df.sort_values(by='Final_Propaganda_Score', ascending=False)
    results_df.to_csv("Final_Propaganda_Index_Scores_supervised.csv", index=False)
    print("\nSaved highly-varied scaled records to CSV.")