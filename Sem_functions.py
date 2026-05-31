import pandas as pd
from transformers import pipeline
from collections import Counter, defaultdict
import spacy
import torch
import textstat

#Helper function to see if the text should be analysed
def is_meaningful_text(text):
    text = text.strip()
    if not text:
        return False
    
    #removes text that is below 4 characters to remove headings/bullet points and things that lower the final scores too much
    if len(text.split()) < 4:
        return False
    

    alpha_chars = sum(c.isalpha() for c in text)
    if alpha_chars < len(text) * 0.5:
        return False
        
    return True

#Put before so it only loads once into the memory
classifier_sem = pipeline(task="text-classification",model="SamLowe/roberta-base-go_emotions",top_k = None)
#Sentiment function that analyses the manifestos
def analyse_manifesto_sentiment(manifesto_texts):
    results_list = []

    #process each sentence
    for text in manifesto_texts:
        predictions = classifier_sem(text)[0]
        
        #Find each score for fear/hope/neutral 
        fear_score = next((item['score'] for item in predictions if item['label'] == 'fear'), 0.0)
        hope_score = next((item['score'] for item in predictions if item['label'] == 'optimism'), 0.0)
        neutral_score = next((item['score'] for item in predictions if item['label'] == 'neutral'), 0.0)
        
        #Frames each type into a word for ease of viewing
        dominant_frame = "Neutral"
        if fear_score > 0.003 and hope_score > 0.03:
            dominant_frame = "Mixed"
        elif fear_score > 0.003:
            dominant_frame = "Fear"
        elif hope_score > 0.03:
            dominant_frame = "Hope"

        results_list.append({
            "Text Snippet": text,
            "Fear": round(fear_score, 4),
            "Hope": round(hope_score, 4),
            "Neutral": round(neutral_score, 4), 
            "Supposed Rhetoric": dominant_frame
        })

    return pd.DataFrame(results_list)

#Flesch Reading Ease score
def analyse_manifesto_simplicity(excerpts):
    results = []
    
    for line in excerpts:
        if not line.strip():
            continue
            
        #Flesch Reading Ease score
        flesch_score = textstat.flesch_reading_ease(line)
        
        #Count words
        total_word_count = textstat.lexicon_count(line)
        
        results.append({
            "Text": line,
            "Total_Words": total_word_count,
            "Simplicity_Score": flesch_score
        })
        
    return pd.DataFrame(results)

if torch.cuda.is_available():
    device = 0 #GPU
else:
    device = -1 #CPU

#Put before so it only loads once into the memory
classifier_cert = pipeline("zero-shot-classification", model="facebook/bart-large-mnli",device=device)
#certainty function
def analyse_manifesto_certainty(texts: list):
    #Filter out empty strings
    valid_texts = [text for text in texts if text.strip()]

    results = []
    candidate_labels = ["certain, definitive, and confident", "uncertain, tentative, and speculative"]
    
    try:
        #Use batch sizes since it is slow
        outputs = classifier_cert(valid_texts, candidate_labels, batch_size=8)
        
        #If there is only one string the pipeline returns a dict
        if isinstance(outputs, dict):
            outputs = [outputs]
            
        #Iterate through the lists of inputs and outputs in parallel
        for text, output in zip(valid_texts, outputs):
            scores = dict(zip(output['labels'], output['scores']))
            certainty_score = scores["certain, definitive, and confident"]
            
            results.append({
                "Text": text,
                "Certainty_Score": certainty_score
            })
            
    except Exception as e:
        print(f"Error")
            
    return pd.DataFrame(results)

#Put before so it only loads once into the memory
nlp = spacy.load("en_core_web_sm")
#Repetition function
def analyse_manifesto_repetition(clean_excerpts):

    #Join all the lines into one giant string for the model
    full_text = " ".join(clean_excerpts)
    
    doc = nlp(full_text)
    
    #Create a counter
    #Use defaultdict since it takes up so much less space and is less complicated without all of those if statements
    exact_counts = Counter()
    grouped_words = defaultdict(lambda: {'total_occurrences': 0, 'variations': Counter()})
    
    for token in doc:
        #Filter out punctuation, whitespace, quotes, and common stop words
        if token.is_punct or token.is_space or token.is_quote or token.is_stop:
            continue
            
        #Standardize to lowercase
        exact_word = token.text.lower()
        base_word = token.lemma_.lower()
        
        #Tally the counts
        exact_counts[exact_word] += 1
        grouped_words[base_word]['total_occurrences'] += 1
        grouped_words[base_word]['variations'][exact_word] += 1
        
    return exact_counts, dict(grouped_words)
