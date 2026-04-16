from bertopic import BERTopic
from umap import UMAP
from hdbscan import HDBSCAN
from bertopic.vectorizers import ClassTfidfTransformer
from src.utils import calculate_coherence


def setup_umap(n_neighbors, n_components, min_dist=0.0, random_seed=42):
    return UMAP(
        n_neighbors=n_neighbors,
        n_components=n_components,
        min_dist=min_dist,
        metric='cosine',
        random_state=random_seed
    )


def setup_hdbscan(min_cluster_size, min_samples):
    return HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric='euclidean',
        cluster_selection_method='eom',
        prediction_data=True
    )


def setup_model(umap_model, hdbscan_model, embedding_model, vectorizer_model,
                representation_model=None, top_n_words=10, nr_topics="auto"):
    return BERTopic(
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        embedding_model=embedding_model,
        vectorizer_model=vectorizer_model,
        ctfidf_model=ClassTfidfTransformer(reduce_frequent_words=True),
        top_n_words=top_n_words,
        nr_topics=nr_topics,
        representation_model=representation_model,
        language='multilingual',
        calculate_probabilities=True
    )


def run_bertopic(data, embeddings, vectorizer_model, embedding_model,
                 n_neighbors, n_components, min_dist=0.0,
                 min_cluster_size=5, min_samples=1,
                 top_n_words=10, nr_topics="auto",
                 representation_model=None, random_seed=42):
    """Run BERTopic with given parameters. Returns (model, topics, cv_coherence)."""
    umap_model = setup_umap(n_neighbors, n_components, min_dist, random_seed)
    hdbscan_model = setup_hdbscan(min_cluster_size, min_samples)

    model = setup_model(
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        embedding_model=embedding_model,
        vectorizer_model=vectorizer_model,
        top_n_words=top_n_words,
        representation_model=representation_model,
        nr_topics=nr_topics
    )

    topics, _ = model.fit_transform(data, embeddings)
    cv_coherence = calculate_coherence(model, data)

    return model, topics, cv_coherence
