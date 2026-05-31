import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#Data
df = pd.read_csv("Final_Propaganda_Index_Scores_supervised.csv")

#Set the style
sns.set_theme(style="whitegrid")
years = sorted(df['Year'].unique())

#Define base metric names
base_metrics = ['Fear', 'Hope', 'Simplicity', 'Certainty', 'Repetition']

#Get column names
columns_to_plot = {}
for m in base_metrics:
    if f'{m}_Index' in df.columns:
        columns_to_plot[f'{m}_Index'] = f'{m} Index'
    elif f'{m}_Score_100' in df.columns:
        columns_to_plot[f'{m}_Score_100'] = f'{m} Score'

#Add the final score to the list
if 'Final_Propaganda_Score' in df.columns:
    columns_to_plot['Final_Propaganda_Score'] = 'Final Propaganda Score'

#Generate graphs for each metric
for col, title in columns_to_plot.items():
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
    
    #Customize the text and layout
    plt.title(f'{title} by Party (2015-2024)', fontsize=16, fontweight='bold', pad=15)
    plt.xlabel('Election Year', fontsize=14, fontweight='bold')
    plt.ylabel('Score (0-100)', fontsize=14, fontweight='bold')
    plt.xticks(years)
    
    #Place legend outside the plot so it doesn't block the data lines
    plt.legend(title='Party', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    
    #Create a safe filename
    filename = title.replace(" ", "_") + ".png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Successfully saved {filename}")


###############################################################################################################################
#Vote shares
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

#Clean party names for merging
df['Party'] = df['Party'].str.upper().str.replace('LIBDEM', 'LIBERALDEMOCRATS')
df_votes['Party'] = df_votes['Party'].str.upper().str.replace('LIBDEM', 'LIBERALDEMOCRATS')

#Merge the data
df_merged = pd.merge(df, df_votes, on=['Year', 'Party'], how='inner')

sns.set_theme(style="whitegrid")

#Heatmap
##################################################################
plt.figure(figsize=(10, 8))
#Select only the numerical columns
metrics_cols = [col for col in df_merged.columns if 'Index' in col or 'Score' in col or 'Vote_Share' in col]
corr_matrix = df_merged[metrics_cols].corr()

#Draw the heatmap
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1, fmt=".2f", linewidths=.5)
plt.title('Internal Validity: Metric Correlation Heatmap', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('Validity_Heatmap_supervised.png', dpi=300)
print("Saved Validity_Heatmap.png")

#Scatter Plot
##################################################################
plt.figure(figsize=(10, 6))

#Scatter plot with a linear regression line for comparison
sns.regplot(
    data=df_merged, 
    x='Final_Propaganda_Score', 
    y='Vote_Share', 
    scatter_kws={'s': 100, 'alpha': 0.7, 'edgecolor': 'black'}, 
    line_kws={'color': 'red'}
)

#Annotate points with Party names for clarity
#Chnage fontsize since it is too big
for i, row in df_merged.iterrows():
    plt.text(row['Final_Propaganda_Score'] + 0.5, row['Vote_Share'], f"{row['Party']} '{str(row['Year'])[-2:]}", fontsize=8)

plt.title('Predictive Validity: Propaganda Score vs. Vote Share', fontsize=16, fontweight='bold', pad=15)
plt.xlabel('Final Propaganda Score', fontsize=14)
plt.ylabel('Actual Vote Share (%)', fontsize=14)
plt.tight_layout()
plt.savefig('Validity_Regression_supervised.png', dpi=300)
print("Saved Validity_Regression.png")

#Calculate the R-squared value
correlation = df_merged['Final_Propaganda_Score'].corr(df_merged['Vote_Share'])
print(f"Correlation: {correlation:.3f}")