import os
import re

def clean_text_files(input_folder=r"Data_all", output_folder=r"Cleaned"):
    #Create the output folder
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    #Map the bad characters to good characters
    replacements = {
        'Õ': "'",   
        'Ð': "-",   
        'Ò': '"',   
        'Ó': '"',   
        'Ô': "'",   
        '\x0c': "", 
        '\f': "",     
        '“': '"',   
        '”': '"',
        '‘': "'",
        '’': "'",
        '&ndash;': '-',
        '&bquo;': '"',
        '&equo;': '"',
        '&pound;': '£',
        '<pb/>': ''
    }

    #List of potential encodings
    #Green party had different to the others
    encodings = ['utf-8', 'windows-1252', 'mac_roman', 'latin-1']

    #Process every text file in the folder
    for filename in os.listdir(input_folder):
        if filename.endswith(".txt"):
            input_path = os.path.join(input_folder, filename)
            output_path = os.path.join(output_folder, filename)
            
            raw_text = ""
            file_loaded = False
            
            #Read the raw file for the different encoding types
            for enc in encodings:
                try:
                    with open(input_path, "r", encoding=enc, errors='replace') as file:
                        raw_text = file.read()
                    file_loaded = True
                    break
                except UnicodeDecodeError:
                    continue
            
            #See if there is an error with that file
            if not file_loaded:
                print(f"Cleaning error with {filename}")
                continue
            
            #Replace bad_char for good_char
            for bad_char, good_char in replacements.items():
                raw_text = raw_text.replace(bad_char, good_char)

            #Remove source tags
            raw_text = re.sub(r"\\", '', raw_text)
            
            #Remove structural XML tags
            raw_text = re.sub(r'<[^>]+>', '', raw_text)
            
            #Clean up excessive newlines and whitespace
            #Replace 3 or more newlines with a double newline
            raw_text = re.sub(r'\n{3,}', '\n\n', raw_text)
            
            #Strip trailing/leading spaces from each line independently
            lines = [line.strip() for line in raw_text.split('\n')]
            raw_text = '\n'.join(lines)
            
            #Remove any newly created completely blank lines
            raw_text = re.sub(r'\n\s*\n', '\n\n', raw_text).strip()
            
            #Save as UTF-8 as the standard
            with open(output_path, "w", encoding="utf-8") as file:
                file.write(raw_text)
            
            print(f"Cleaned the data for: {filename}")