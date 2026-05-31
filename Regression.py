import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from functools import reduce
from sklearn.linear_model import ElasticNetCV
from sklearn.metrics import r2_score

def run_manifesto_regression(vote_share_df):
    df_emotions = pd.read_csv("master_party_summary.csv")            
    df_simplicity = pd.read_csv("master_simplicity_summary.csv")     
    df_certainty = pd.read_csv("master_certainty_summary.csv")       
    df_repetition = pd.read_csv("master_party_repetition_summary.csv")

    #Merge
    dataframes = [df_emotions, df_simplicity, df_certainty, df_repetition]
    def safe_merge(left, right):
        merge_keys = ['Party']
        if 'Year' in left.columns and 'Year' in right.columns:
            merge_keys.append('Year')
            
        #Drop any other overlapping columns
        other_overlaps = set(left.columns).intersection(set(right.columns)) - set(merge_keys)
        right_clean = right.drop(columns=list(other_overlaps))
        
        return pd.merge(left, right_clean, on=merge_keys, how='inner')

    df_master = reduce(safe_merge, dataframes)

    #Repetition metric
    df_master['Repetition_Density'] = df_master['Repeated Root Words'] / df_master['Total Meaningful Words']

    #Merge
    df_master = pd.merge(df_master, vote_share_df, on=['Year', 'Party'], how='inner')
    df_master = df_master.dropna(subset=['Vote_Share']) 

    #Set X and Y and scale
    X = df_master[['Fear', 'Hope', 'Simplicity Ratio', 'Certainty', 'Repetition_Density']]
    y = df_master['Vote_Share']
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    #Run the Regression
    model = ElasticNetCV(alphas=np.logspace(-3, 2, 100), l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.99, 1.0], cv=5)

    #Fit the model
    model.fit(X_scaled, y)

    #Get the R-squared on the full dataset
    standard_r2 = model.score(X_scaled, y)

    #Get the Adjusted R-squared
    cv_predictions = model.predict(X_scaled)
    cv_r2 = r2_score(y, cv_predictions)

    print(f"Optimal Alpha: {model.alpha_:.4f}")
    print(f"Optimal L1 Ratio: {model.l1_ratio_}")
    print(f"Standard R-Squared: {standard_r2:.4f}")
    print(f"Adjusted R-Squared: {cv_r2:.4f}")

    #Calculate Percentage Weights
    coefficients = model.coef_
    abs_coef = np.abs(coefficients)
    total_coef_sum = np.sum(abs_coef)
    
    if total_coef_sum == 0:
        print("No predictive value.")
        weights = np.zeros(len(coefficients))
    else:
        weights = (abs_coef / total_coef_sum) * 100

    #Map names and build the DataFrame to return
    name_mapping = {
        'Fear': 'Fear',
        'Hope': 'Hope',
        'Simplicity Ratio': 'Simplicity',
        'Certainty': 'Certainty',
        'Repetition_Density': 'Repetition'
    }

    export_data = []

    for feature, weight, raw_coef in zip(X.columns, weights, coefficients):
        direction = "Positive" if raw_coef > 0 else "Negative"
        clean_name = name_mapping[feature]
        
        export_data.append({
            "Metric": clean_name,
            "Weight_Multiplier": round(float(weight / 100), 4),
            "Direction": direction
        })

    weights_df = pd.DataFrame(export_data)

    #csv for graphs
    weights_df.to_csv("Regression_Weights.csv", index=False)
    print("Saved")
    return weights_df