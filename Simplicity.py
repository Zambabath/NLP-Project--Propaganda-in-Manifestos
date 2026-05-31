import os
import pandas as pd
from Sem_functions import is_meaningful_text, analyse_manifesto_simplicity
import re

def simplicity_analyser():
    all_party_dfs = {}
    summary_results = []

    #Loop through every file in the folder
    for filename in os.listdir(r"Cleaned"):
        if filename.endswith(".txt"):
            year_match = re.search(r'\d{4}', filename)
            year = int(year_match.group()) if year_match else "Unknown"
            party_name = re.sub(r'\d{4}', '', filename).replace(".txt", "").strip('_- ')
            file_path = os.path.join(r"Cleaned", filename)
                
            try:
                #Read the cleaned files as utf-8
                with open(file_path, "r", encoding='utf-8', errors='replace') as file:
                    raw_lines = file.readlines()
                    
                #Filter meaningful lines using the helper function
                clean_excerpts = [line.strip() for line in raw_lines if is_meaningful_text(line)]
                    
                #Simplicity analysis using Flesch Reading Ease
                analysis_df = analyse_manifesto_simplicity(clean_excerpts)
                    
                #Store it
                all_party_dfs[party_name] = analysis_df
                    
                #Calculate averages
                avg_simplicity = analysis_df['Simplicity_Score'].mean()
                
                #Identify Simple vs Complex sentences
                complex_sentences = analysis_df[analysis_df['Simplicity_Score'] < 50.0]
                    
                print(f"Party: {party_name:15} | Avg Flesch Score: {avg_simplicity:.4f}")
                    
                #Append to summary
                summary_results.append({
                    "Year": year,
                    "Party": party_name,
                    "Total Sentences": len(analysis_df),
                    "Simplicity Ratio": round(avg_simplicity, 4), 
                    "Complex Sentences Count": len(complex_sentences),
                    "Percentage Complex": round((len(complex_sentences) / len(analysis_df)) * 100, 2)
                })
                
            except Exception as e:
                print(f"Error with {party_name}: {e}")

    summary_df = pd.DataFrame(summary_results)
    print("\nSummary Table:")
    print(summary_df.to_string(index=False))
            
    summary_df.to_csv("master_simplicity_summary.csv", index=False)
    print("saved to csv")
    
    return summary_results