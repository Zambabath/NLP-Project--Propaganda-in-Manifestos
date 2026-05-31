import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

#Data
df = pd.read_csv("Final_Propaganda_Index_Scores_unsupervised.csv")

sns.set_theme(style="whitegrid")
years = sorted(df['Year'].unique())

#Column names
columns_to_plot = {
    'Fear_Index': 'Fear Metric',
    'Hope_Index': 'Hope Metric',
    'Simplicity_Index': 'Simplicity (Flesch) Metric',
    'Certainty_Index': 'Certainty Metric',
    'Repetition_Index': 'Repetition Metric',
    'Final_Propaganda_Score': 'Final Propaganda Index'
}

#Individual graphs
for col, title in columns_to_plot.items():
    if col not in df.columns:
        continue
        
    plt.figure(figsize=(10, 6))
    
    sns.lineplot(
        data=df, 
        x='Year', 
        y=col, 
        hue='Party', 
        marker='o', 
        linewidth=2.5, 
        markersize=8
    )
    
    plt.title(f'{title} by Party (2015-2024)', fontsize=16, fontweight='bold', pad=15)
    plt.xlabel('Election Year', fontsize=14, fontweight='bold')
    plt.ylabel('Score (0-100)', fontsize=14, fontweight='bold')
    plt.xticks(years)
    
    plt.ylim(-5, 105)
    
    plt.legend(title='Party', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    
    #Save
    filename = title.replace(" ", "_").replace("_(Flesch)", "") + "_unsupervised" + ".png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close() 
    
    print(f"Successfully saved {filename}")


vote_share_data = [
    {'Year': 2015, 'Party': 'CONSERVATIVES', 'Vote_Share': 36.9},
    {'Year': 2015, 'Party': 'LABOUR', 'Vote_Share': 30.4},
    {'Year': 2015, 'Party': 'UKIP', 'Vote_Share': 12.6},
    {'Year': 2015, 'Party': 'SNP', 'Vote_Share': 4.7},
    {'Year': 2015, 'Party': 'GREEN', 'Vote_Share': 3.8},
    {'Year': 2015, 'Party': 'PLAIDCYMRU', 'Vote_Share': 0.6},
    {'Year': 2017, 'Party': 'CONSERVATIVES', 'Vote_Share': 42.4},
    {'Year': 2017, 'Party': 'LABOUR', 'Vote_Share': 40.0},
    {'Year': 2017, 'Party': 'UKIP', 'Vote_Share': 1.8},
    {'Year': 2017, 'Party': 'SNP', 'Vote_Share': 3.0},
    {'Year': 2017, 'Party': 'GREEN', 'Vote_Share': 1.6},
    {'Year': 2017, 'Party': 'PLAIDCYMRU', 'Vote_Share': 0.5},
    {'Year': 2017, 'Party': 'LIBERALDEMOCRATS', 'Vote_Share': 7.4},
    {'Year': 2019, 'Party': 'CONSERVATIVES', 'Vote_Share': 43.6},
    {'Year': 2019, 'Party': 'LABOUR', 'Vote_Share': 32.2},
    {'Year': 2019, 'Party': 'BREXIT', 'Vote_Share': 2.0}, 
    {'Year': 2019, 'Party': 'SNP', 'Vote_Share': 3.9},
    {'Year': 2019, 'Party': 'GREEN', 'Vote_Share': 2.7},
    {'Year': 2019, 'Party': 'PLAIDCYMRU', 'Vote_Share': 0.5},
    {'Year': 2019, 'Party': 'LIBERALDEMOCRATS', 'Vote_Share': 11.5},
    {'Year': 2024, 'Party': 'CONSERVATIVES', 'Vote_Share': 23.7},
    {'Year': 2024, 'Party': 'LABOUR', 'Vote_Share': 33.7},
    {'Year': 2024, 'Party': 'REFORMUK', 'Vote_Share': 14.3},
    {'Year': 2024, 'Party': 'SNP', 'Vote_Share': 2.5},
    {'Year': 2024, 'Party': 'GREEN', 'Vote_Share': 6.7},
    {'Year': 2024, 'Party': 'PLAIDCYMRU', 'Vote_Share': 0.7},
    {'Year': 2024, 'Party': 'LIBERALDEMOCRATS', 'Vote_Share': 12.2}
]
df_votes = pd.DataFrame(vote_share_data)

#Clean party names
df['Party'] = df['Party'].str.upper().str.replace('LIBDEM', 'LIBERALDEMOCRATS')
df_votes['Party'] = df_votes['Party'].str.upper().str.replace('LIBDEM', 'LIBERALDEMOCRATS')

#Merge
df_merged = pd.merge(df, df_votes, on=['Year', 'Party'], how='inner')

sns.set_theme(style="whitegrid")

#Heatmap
plt.figure(figsize=(10, 8))

metrics_cols = [col for col in df_merged.columns if 'Index' in col or 'Score' in col or 'Vote_Share' in col]
corr_matrix = df_merged[metrics_cols].corr()

#Heatmap
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1, fmt=".2f", linewidths=.5)
plt.title('Heatmap', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('Validity_Heatmap_unsupervised.png', dpi=300)
print("Saved Validity_Heatmap_unsupervised.png")

#Regression 
plt.figure(figsize=(10, 6))

#Scatter plot with a linear regression line
sns.regplot(
    data=df_merged, 
    x='Final_Propaganda_Score', 
    y='Vote_Share', 
    scatter_kws={'s': 100, 'alpha': 0.7, 'edgecolor': 'black'}, 
    line_kws={'color': 'red', 'linewidth': 2}
)

#Annotate points with Party names
for i, row in df_merged.iterrows():
    plt.text(row['Final_Propaganda_Score'] + 0.8, row['Vote_Share'], f"{row['Party']} '{str(row['Year'])[-2:]}", fontsize=8)

plt.title('Propaganda Score vs. Actual Vote Share', fontsize=16, fontweight='bold', pad=15)
plt.xlabel('Unweighted Propaganda Score (0-100)', fontsize=14)
plt.ylabel('Actual Vote Share (%)', fontsize=14)
plt.tight_layout()
plt.savefig('Validity_Regression_unsupervised.png', dpi=300)
print("Saved Validity_Regression_unsupervised.png")

#R-squared value and Correlation
correlation = df_merged['Final_Propaganda_Score'].corr(df_merged['Vote_Share'])
r_squared = correlation ** 2
print(f"Correlation (r): {correlation:.3f}")
print(f"R-squared: {r_squared:.3f}")