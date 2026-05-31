import pandas as pd
from Cleaning import clean_text_files
from Certainty import certainty_analyser
from Simplicity import simplicity_analyser
from Semantic_analyser import semantic_analyser
from Repetition import repetition_analyser
from Final_metric_supervised import calculate_manifesto_scores
from Final_metric_unsupervised import calculate_manifesto_scores_unsupervised
from Regression import run_manifesto_regression

vote_share_data = [
        # 2015
        {'Year': 2015, 'Party': 'Conservatives', 'Vote_Share': 36.9},
        {'Year': 2015, 'Party': 'Labour', 'Vote_Share': 30.4},
        {'Year': 2015, 'Party': 'UKIP', 'Vote_Share': 12.6},
        {'Year': 2015, 'Party': 'SNP', 'Vote_Share': 4.7},
        {'Year': 2015, 'Party': 'Green', 'Vote_Share': 3.8},
        {'Year': 2015, 'Party': 'PlaidCymru', 'Vote_Share': 0.6},
        
        # 2017
        {'Year': 2017, 'Party': 'Conservatives', 'Vote_Share': 42.4},
        {'Year': 2017, 'Party': 'Labour', 'Vote_Share': 40.0},
        {'Year': 2017, 'Party': 'UKIP', 'Vote_Share': 1.8},
        {'Year': 2017, 'Party': 'SNP', 'Vote_Share': 3.0},
        {'Year': 2017, 'Party': 'Green', 'Vote_Share': 1.6},
        {'Year': 2017, 'Party': 'PlaidCymru', 'Vote_Share': 0.5},
        {'Year': 2017, 'Party': 'LibDem', 'Vote_Share': 7.4},
        
        # 2019
        {'Year': 2019, 'Party': 'Conservatives', 'Vote_Share': 43.6},
        {'Year': 2019, 'Party': 'Labour', 'Vote_Share': 32.2},
        {'Year': 2019, 'Party': 'Brexit', 'Vote_Share': 2.0},
        {'Year': 2019, 'Party': 'SNP', 'Vote_Share': 3.9},
        {'Year': 2019, 'Party': 'Green', 'Vote_Share': 2.7},
        {'Year': 2019, 'Party': 'PlaidCymru', 'Vote_Share': 0.5},
        {'Year': 2019, 'Party': 'LibDem', 'Vote_Share': 11.5},
        
        # 2024
        {'Year': 2024, 'Party': 'Conservatives', 'Vote_Share': 23.7},
        {'Year': 2024, 'Party': 'Labour', 'Vote_Share': 33.7},
        {'Year': 2024, 'Party': 'ReformUK', 'Vote_Share': 14.3},
        {'Year': 2024, 'Party': 'SNP', 'Vote_Share': 2.5},
        {'Year': 2024, 'Party': 'Green', 'Vote_Share': 6.7},
        {'Year': 2024, 'Party': 'PlaidCymru', 'Vote_Share': 0.7},
        {'Year': 2024, 'Party': 'LibDem', 'Vote_Share': 12.2}
    ]

#Convert to a DataFrame so it can be easily merged inside the function
vote_share = pd.DataFrame(vote_share_data)

def run_master_pipeline():

    print("cleaning")
    clean_text_files(input_folder="Data_all",output_folder="Cleaned")

    print("Certainty")
    certainty_analyser()

    print("Simplicity")
    simplicity_analyser()

    print("Semantic")
    semantic_analyser()

    print("Repetition")
    repetition_analyser()

    print("Regression")
    run_manifesto_regression(vote_share)

    print("Final Scores Supervised")
    calculate_manifesto_scores(vote_share)
    
    print("Final Scores Unsupervised")
    calculate_manifesto_scores_unsupervised(vote_share)
    
    print("Completed")

if __name__ == "__main__":
    run_master_pipeline()
