import pandas as pd
import os
from Sem_functions import is_meaningful_text, analyse_manifesto_sentiment
import re 

def semantic_analyser():
    #Dictionary stores all parties
    all_party_dfs = {}

    #List for final summary table of all parties
    summary_results = []
        
    #Loop through every file in the folder
    for filename in os.listdir(r"Cleaned"):
        if filename.endswith(".txt"):
            #Gets the party names easily
            year_match = re.search(r'\d{4}', filename)
            year = int(year_match.group()) if year_match else "Unknown"
            party_name = re.sub(r'\d{4}', '', filename).replace(".txt", "").strip('_- ')
            
            file_path = os.path.join(r"Cleaned", filename)
                
            try:
                #Load the raw text
                #Should now be cleaned to always use windows-1252
                with open(file_path, "r", encoding='utf-8', errors='replace') as file:
                    raw_lines = file.readlines()
                    
                #Clean and filter using the helper function
                clean_excerpts = [line.strip() for line in raw_lines if is_meaningful_text(line)]
                    
                #Run the analysis
                analysis_df = analyse_manifesto_sentiment(clean_excerpts)
                    
                #Store the dataframe in the dictionary
                all_party_dfs[party_name] = analysis_df
                    
                #Calculate the averages for this specific party
                #Adjusts for noise made from neutrals
                emotional_lines_df = analysis_df[analysis_df['Neutral'] < 0.75]
                    
                avg_fear_adj = emotional_lines_df['Fear'].mean() if not emotional_lines_df.empty else 0
                avg_hope_adj = emotional_lines_df['Hope'].mean() if not emotional_lines_df.empty else 0
                    
                print(f"Party: {party_name}  |  Fear: {avg_fear_adj:.4f}  |  Hope: {avg_hope_adj:.4f}")
                    
                #Make a summary table
                summary_results.append({
                    "Year": year,
                    "Party": party_name,
                    "Total Sentences": len(analysis_df),
                    "Emotional Sentences": len(emotional_lines_df),
                    "Fear": round(avg_fear_adj, 4),
                    "Hope": round(avg_hope_adj, 4)
                })

            #Error occurs if file is not right
            #Green party file was wrong with symbols so cleaning had to be done in the previous file
            except Exception as e:
                print(f"Error with {party_name}: {e}")

    summary_df = pd.DataFrame(summary_results)
    print("\nSummary Table:")
    print(summary_df.to_string(index=False))
        
    summary_df.to_csv("master_party_summary.csv", index=False)
    print("saved to csv")
    
    return summary_results

