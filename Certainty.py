import os
import pandas as pd
from Sem_functions import is_meaningful_text, analyse_manifesto_certainty
import re

def certainty_analyser():
    summary_results = []

    #Loop through every file in the folder
    for filename in os.listdir(r"Cleaned"):
        if filename.endswith(".txt"):
            year_match = re.search(r'\d{4}', filename)
            year = int(year_match.group()) if year_match else "Unknown"
            party_name = re.sub(r'\d{4}', '', filename).replace(".txt", "").strip('_- ')
            
            file_path = os.path.join(r"Cleaned", filename)
                
            try:
                with open(file_path, "r", encoding='utf-8', errors='replace') as file:
                    raw_lines = file.readlines()
                    
                #Filter meaningful lines using the helper function
                clean_excerpts = [line.strip() for line in raw_lines if is_meaningful_text(line)]
                
                #Certainty analysis
                analysis_df = analyse_manifesto_certainty(clean_excerpts)
                
                if analysis_df.empty:
                    print(f"Party: {party_name:15} | No valid certainty data")
                    continue
                    
                #Calculate averages
                avg_certainty = analysis_df['Certainty_Score'].mean()
                    
                print(f"Party: {party_name:15} | Certainty Score: {avg_certainty:.4f}")
                    
                #Append to summary
                summary_results.append({
                    "Year": year,
                    "Party": party_name,
                    "Certainty": round(avg_certainty, 4),
                })
                
                #Delete the dataframe from memory otherwise it took upwards of 4 hours
                del analysis_df
                
            except Exception as e:
                print(f"Error with {party_name}: {e}")

    summary_df = pd.DataFrame(summary_results)
    print("\nSummary Table:")
    print(summary_df.to_string(index=False))
            
    summary_df.to_csv("master_certainty_summary.csv", index=False)
    print("saved to csv")
    
    return summary_results

