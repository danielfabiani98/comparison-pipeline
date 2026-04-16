import re
import unicodedata
from nltk.tokenize import sent_tokenize


def clean_text(text):
    """
    Cleans input text:
    - Normalizes Unicode (NFKC)
    - Removes content in square brackets
    - Removes speaker prefixes (e.g., SOCRATE - )
    - Eliminates specific characters: -, –
    - Normalizes whitespace
    """
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize('NFKC', text)
    # Remove citations/metadata in brackets
    text = re.sub(r'\[.*?\]', '', text)
    
    # Remove specific speaker pattern requested (global as well to be sure)
    text = re.sub(r'SOCRATE\s*-\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'ALCIBIADE\s*-\s*', '', text, flags=re.IGNORECASE)
    
    # Eliminate specific punctuation marks globally
    text = text.replace('-', '').replace('–', '')
    
    # Remove other speaker prefixes if they remain at the start
    text = re.sub(r'^(SIMMIA|CEBETE|AGATONE)\s*-\s*', '', text, flags=re.IGNORECASE)
    
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def split_sentences(docs, min_length=10):
    """
    Tokenizes a list of documents into sentences, cleans each one,
    and filters out sentences shorter than min_length characters.
    Also splits on '..' and '...' as requested.
    """
    sentences = []
    filtered_count = 0
    for doc in docs:
        if not isinstance(doc, str):
            continue
            
        # 1. Normalize unicode BEFORE splitting to transform … into ...
        doc = unicodedata.normalize('NFKC', doc)
        
        # 2. Hard split on ellipsis, multiple dots, semicolon and newlines to ensure they act as delimiters
        chunks = re.split(r'\.{2,}|…|\n|;', doc)
        
        for chunk in chunks:
            for s in sent_tokenize(chunk):
                c = clean_text(s)
                if len(c) > min_length:
                    sentences.append(c)
                else:
                    filtered_count += 1
    return sentences, filtered_count
