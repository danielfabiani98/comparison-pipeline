import numpy as np
from gensim.models.coherencemodel import CoherenceModel
from gensim.corpora.dictionary import Dictionary
from nltk.tokenize import word_tokenize
from sklearn.metrics.pairwise import cosine_similarity


def calculate_coherence(topic_model, sentences):
    """C_v coherence score (0–1, higher is better)."""
    topics = topic_model.get_topics()
    topic_words = [
        [w for w, _ in words if w]
        for topic_id, words in topics.items()
        if topic_id != -1 and words
    ]
    if not topic_words:
        return -1.0

    tokenized_docs = [[t for t in word_tokenize(doc.lower()) if t.isalpha()] for doc in sentences]
    dictionary = Dictionary(tokenized_docs)
    coherence_model = CoherenceModel(
        topics=topic_words,
        texts=tokenized_docs,
        dictionary=dictionary,
        coherence='c_v'
    )
    return coherence_model.get_coherence()


