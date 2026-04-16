import nltk
import sentence_transformers
import bertopic
import sklearn
import numpy as np
import pandas as pd
import umap
import hdbscan

def setup():
    print("--- Starting Environment Setup ---")
    
    # Download NLTK data
    print("Downloading NLTK 'punkt' tokenizer...")
    nltk.download('punkt')
    nltk.download('stopwords')
    
    # Verify installations
    print("\n--- Verifying Installations ---")
    try:
        model = sentence_transformers.SentenceTransformer('all-mpnet-base-v2')
        print("SBERT: all-mpnet-base-v2 initialized successfully.")
    except Exception as e:
        print(f"SBERT Error: {e}")

    try:
        # Simple BERTopic check
        topic_model = bertopic.BERTopic()
        print("BERTopic: Initialized successfully.")
    except Exception as e:
        print(f"BERTopic Error: {e}")

    print("\n--- Version Info ---")
    print(f"NLTK: {nltk.__version__}")
    print(f"Sentence-Transformers: {sentence_transformers.__version__}")
    print(f"BERTopic: {bertopic.__version__}")
    print(f"Scikit-Learn: {sklearn.__version__}")
    
    print("\n--- Setup Complete ---")

if __name__ == "__main__":
    setup()
