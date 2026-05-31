import pandas as pd
import os
from Sem_functions import is_meaningful_text, analyse_manifesto_repetition
import re

def repetition_analyser():
    #Dictionary stores frequency data for all parties
    all_party_word_data = {}
    summary_results = []

    #Loop through every file in the folder
    for filename in os.listdir(r"Cleaned"):
        if filename.endswith(".txt"):
            #Get the party names
            year_match = re.search(r'\d{4}', filename)
            year = int(year_match.group()) if year_match else "Unknown"
            party_name = re.sub(r'\d{4}', '', filename).replace(".txt", "").strip('_- ')
            file_path = os.path.join(r"Cleaned", filename)

            try:
                #Load the raw text using the cleaned encoding
                with open(file_path, "r", encoding='utf-8', errors='replace') as file:
                    raw_lines = file.readlines()
                    
                #Clean and filter using the helper function
                clean_excerpts = [line.strip() for line in raw_lines if is_meaningful_text(line)]
                    
                #Run the repetition analysis
                exact_counts, grouped_words = analyse_manifesto_repetition(clean_excerpts)
                
                repeated_roots = [word for word, data in grouped_words.items() if data['total_occurrences'] > 1]
                num_repeated_roots = len(repeated_roots)

                #Store the full dictionaries
                all_party_word_data[party_name] = {
                    "exact": exact_counts,
                    "grouped": grouped_words
                }
                    
                #Calculate the summary stats for this specific party
                total_meaningful_words = sum(exact_counts.values())
                unique_roots = len(grouped_words)
                

                #Sort the dictionary to find the top 10 most used root words
                sorted_roots = sorted(grouped_words.items(), key=lambda item: item[1]['total_occurrences'], reverse=True)
                top_3_words = [word for word, data in sorted_roots[:10]]
                    
                print(f"Party: {party_name:<12} | Words: {total_meaningful_words:<6} | Top Theme: {top_3_words[0]}")
                    
                #Make a summary table
                summary_results.append({
                    "Year": year,
                    "Party": party_name,
                    "Total Meaningful Words": total_meaningful_words,
                    "Unique Root Words": unique_roots,
                    "Repeated Root Words": num_repeated_roots,
                    "Top Word #1": top_3_words[0],
                    "Top Word #2": top_3_words[1],
                    "Top Word #3": top_3_words[2],
                    "Top Word #4": top_3_words[3],
                    "Top Word #5": top_3_words[4]
                })
                
            #Error occurs if file is not right
            except Exception as e:
                print(f"Error with {party_name}: {e}")
        
    summary_df = pd.DataFrame(summary_results)
    print("\nSummary Table:")
    print(summary_df.to_string(index=False))
            
    summary_df.to_csv("master_party_repetition_summary.csv", index=False)
    print("saved to csv")
    
    return summary_results


