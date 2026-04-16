import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from bertopic.representation import LlamaCPP
from sklearn.feature_extraction.text import CountVectorizer
import plotly.graph_objects as go
import plotly.express as px
import umap
from gensim.corpora.dictionary import Dictionary
from gensim.models.coherencemodel import CoherenceModel
from src.optimize_bertopic import run_optimization
from src.model import setup_model, setup_umap, setup_hdbscan
from src.preprocessor import split_sentences
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import json
import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

def calculate_topic_coherence(topic_model, sentences, dataset_name):
    """
    Calcola la Topic Coherence (Cv) usando Gensim con sistema di caching.
    """
    # 1. Estrazione delle parole chiave per ogni topic (escludendo il Topic -1)
    topics = topic_model.get_topics()
    topic_words = []
    for topic_id in sorted(topics.keys()):
        if topic_id != -1:
            words = [word for word, _ in topics[topic_id]]
            topic_words.append(words)
            
    if not topic_words:
        print(f"\n[{dataset_name}] Nessun topic valido per la coerenza.")
        return 0.0

    # 2. Controllo Cache
    cache_dir = os.path.join("cache", "coherence")
    os.makedirs(cache_dir, exist_ok=True)
    
    import hashlib
    # Hash basato sulle parole chiave dei topic per rilevare cambiamenti
    topic_str = str(topic_words).encode('utf-8')
    topic_hash = hashlib.md5(topic_str).hexdigest()
    cache_path = os.path.join(cache_dir, f"{dataset_name.replace(' ', '_')}_{topic_hash}.json")
    
    if os.path.exists(cache_path):
        with open(cache_path, "r") as f:
            cached_data = json.load(f)
            print(f"\n[{dataset_name}] Topic Coherence (Cv) caricata da cache: {cached_data['coherence_score']:.4f}")
            return cached_data['coherence_score']

    print(f"\n[{dataset_name}] Calcolo scientifico Topic Coherence (Cv)...")
    
    # 3. Tokenizzazione e calcolo (Usa word_tokenize con filtro isalpha per coerenza con BERTopic)
    texts = [[t for t in word_tokenize(doc.lower()) if t.isalpha()] for doc in sentences]
    dictionary = Dictionary(texts)
    coherence_model = CoherenceModel(
        topics=topic_words, 
        texts=texts, 
        dictionary=dictionary, 
        coherence='c_v'
    )
    
    coherence_score = coherence_model.get_coherence()
    print(f"  Coherence Score (Cv) per {dataset_name}: {coherence_score:.4f}")
    
    # 4. Salvataggio in cache
    with open(cache_path, "w") as f:
        json.dump({"coherence_score": coherence_score, "topics": topic_words}, f)
        
    return coherence_score

def visualize_shared_space(emb_A, emb_B, sentences_A, sentences_B, label_A="Plato", label_B="Report"):
    """
    Crea una visualizzazione interattiva dei due dataset nello stesso spazio.
    Replica la logica della Fig 13 di Chandra & Ranjan.
    """
    # 1. Unione degli embedding per definire lo spazio comune
    X = np.vstack([emb_A, emb_B])
    
    # 2. Assegnazione delle etichette (Labels)
    labels = [label_A] * len(sentences_A) + [label_B] * len(sentences_B)
    texts = sentences_A + sentences_B
    
    # 3. Riduzione UMAP calcolata sull'insieme totale
    print(f"Generating Shared Semantic Map ({len(texts)} sentences)...")
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42)
    coords = reducer.fit_transform(X)
    
    # 4. Creazione del plot interattivo (Stile BERTopic)
    fig = px.scatter(
        x=coords[:, 0], y=coords[:, 1],
        color=labels,
        hover_data=[texts],
        title=f"Shared Latent Space: {label_A} vs {label_B}",
        labels={'x': 'UMAP Dimension 1', 'y': 'UMAP Dimension 2'},
        template="plotly_white"
    )
    
    maps_dir = os.path.join("results", "maps")
    os.makedirs(maps_dir, exist_ok=True)
    out_path = os.path.join(maps_dir, "shared_semantic_space.html")
    fig.write_html(out_path)
    print(f"Visualizzazione condivisa salvata in '{out_path}'")

def run_pipeline(sentences_A, sentences_B, emb_A, emb_B, params_A, params_B, sbert, llama_model_path=None):
    print("\n--- Step 3: Semantic Comparison (LLM-ASC) ---")
    pairwise_sim = cosine_similarity(emb_A, emb_B)
    global_sim = pairwise_sim.mean()
    sim_scores_A = pairwise_sim.mean(axis=1)
    sim_scores_B = pairwise_sim.mean(axis=0)

    print(f"Global Semantic Alignment: {global_sim:.4f}")

    print("\n--- Top 10 / Bottom 10 Sentence Pairs ---")

    print("\n[A → B] Top 10 frasi di Plato più vicine a Report-Feno:")
    for idx in np.argsort(sim_scores_A)[::-1][:10]:
        print(f"  [{sim_scores_A[idx]:.3f}] {sentences_A[idx]}")

    print("\n[A → B] Bottom 10 frasi di Plato più lontane da Report-Feno:")
    for idx in np.argsort(sim_scores_A)[:10]:
        print(f"  [{sim_scores_A[idx]:.3f}] {sentences_A[idx]}")

    print("\n[B → A] Top 10 frasi di Report-Feno più vicine a Plato:")
    for idx in np.argsort(sim_scores_B)[::-1][:10]:
        print(f"  [{sim_scores_B[idx]:.3f}] {sentences_B[idx]}")

    print("\n[B → A] Bottom 10 frasi di Report-Feno più lontane da Plato:")
    for idx in np.argsort(sim_scores_B)[:10]:
        print(f"  [{sim_scores_B[idx]:.3f}] {sentences_B[idx]}")

    print("\n[Sanity Check] Top 10 coppie con similarità più alta:")
    flat_indices = np.argsort(pairwise_sim.ravel())[::-1][:10]
    for flat_idx in flat_indices:
        i, j = divmod(flat_idx, pairwise_sim.shape[1])
        score = pairwise_sim[i, j]
        print(f"  [{score:.3f}]")
        print(f"    A: {sentences_A[i]}")
        print(f"    B: {sentences_B[j]}")

    print("\n--- Step 4: Topic Modeling (BERTopic) ---")

    # Initialize LlamaCPP representation model once (if path provided)
    representation_model = None
    
    # Load manual topic labels if available
    manual_labels = {}
    labels_file = "topic_labels.json"
    if os.path.exists(labels_file):
        try:
            with open(labels_file, "r", encoding="utf-8") as f:
                manual_labels = json.load(f)
        except Exception as e:
            print(f"Warning: Could not load {labels_file}: {e}")

    if llama_model_path:
        print(f"Loading LLaMA model from {llama_model_path}...")
        from llama_cpp import Llama
        llm = Llama(
            model_path=llama_model_path,
            n_ctx=4096,
            n_gpu_layers=-1,
            verbose=False
        )
        representation_model = LlamaCPP(llm)
        print("LLaMA model loaded.")

    extra_stopwords = ["socrate", "alcibiade", "simmia", "cebete", "agatone"]
    all_stopwords = stopwords.words('italian') + stopwords.words('english') + extra_stopwords

    def create_topic_model(params):
        custom_vectorizer = CountVectorizer(
            tokenizer=lambda doc: [t for t in word_tokenize(doc.lower()) if t.isalpha()],
            token_pattern=None,
            stop_words=all_stopwords
        )
        return setup_model(
            umap_model=setup_umap(params['n_neighbors'], params['n_components']),
            hdbscan_model=setup_hdbscan(params['min_cluster_size'], params['min_samples']),
            embedding_model=sbert,
            vectorizer_model=custom_vectorizer,
            representation_model=representation_model,
        )

    def extract_labels(topic_model, topics_dict, n_topics):
        """Extract topic labels: LlamaCPP-generated if available, else top-3 keywords."""
        info = topic_model.get_topic_info()
        use_llm = representation_model is not None and "LlamaCPP" in info.columns
        labels = []
        for i in range(n_topics):
            if use_llm:
                llm_entry = info.loc[info["Topic"] == i, "LlamaCPP"].values
                llm_label = llm_entry[0][0][0] if len(llm_entry) and llm_entry[0] else ""
                labels.append(f"Topic {i}: {llm_label}")
            else:
                kw = ", ".join([w for w, _ in topics_dict[i][:3]])
                labels.append(f"Topic {i}: {kw}")
        return labels

    print(f"Fitting model A with params {params_A}...")
    topic_model_A = create_topic_model(params_A)
    _, _ = topic_model_A.fit_transform(sentences_A, emb_A)
    topics_dict_A = topic_model_A.get_topics()
    n_topics_A = len(topics_dict_A) - 1

    print("Generating Topic Labels for A...")
    topic_labels_A = extract_labels(topic_model_A, topics_dict_A, n_topics_A)

    print(f"Fitting model B with params {params_B}...")
    topic_model_B = create_topic_model(params_B)
    _, _ = topic_model_B.fit_transform(sentences_B, emb_B)
    topics_dict_B = topic_model_B.get_topics()
    n_topics_B = len(topics_dict_B) - 1

    print("Generating Topic Labels for B...")
    topic_labels_B = extract_labels(topic_model_B, topics_dict_B, n_topics_B)

    maps_dir = os.path.join("results", "maps")
    os.makedirs(maps_dir, exist_ok=True)
    print("\n--- Generating UMAP Document Maps ---")
    reduced_A = setup_umap(n_neighbors=15, n_components=2).fit_transform(emb_A)
    fig_A = topic_model_A.visualize_documents(
        sentences_A, reduced_embeddings=reduced_A, title="Plato — UMAP Document Map"
    )
    fig_A.write_html(os.path.join(maps_dir, "umap_plato.html"))
    print("  Saved: results/maps/umap_plato.html")
    
    reduced_B = setup_umap(n_neighbors=15, n_components=2).fit_transform(emb_B)
    fig_B = topic_model_B.visualize_documents(
        sentences_B, reduced_embeddings=reduced_B, title="Report-Feno — UMAP Document Map"
    )
    fig_B.write_html(os.path.join(maps_dir, "umap_report.html"))
    print("  Saved: results/maps/umap_report.html")

    # --- Step 4.1: Scientific Validation (Coherence & Clustering) ---
    print("\n--- Step 4.1: Scientific Validation ---")
    coherence_A = calculate_topic_coherence(topic_model_A, sentences_A, "Platone (A)")
    coherence_B = calculate_topic_coherence(topic_model_B, sentences_B, "NDE (B)")

    heatmaps_dir = os.path.join("results", "heatmaps")
    os.makedirs(heatmaps_dir, exist_ok=True)

    print("\nGenerating Hierarchical Clustering Visuals...")
    if n_topics_A > 1:
        fig_hier_A = topic_model_A.visualize_hierarchy(title="Plato — Hierarchical Clustering")
        fig_hier_A.write_html(os.path.join(heatmaps_dir, "hierarchical_clustering_plato.html"))
    if n_topics_B > 1:
        fig_hier_B = topic_model_B.visualize_hierarchy(title="Report — Hierarchical Clustering")
        fig_hier_B.write_html(os.path.join(heatmaps_dir, "hierarchical_clustering_report.html"))
    print(f"  Saved hierarchical plots to {heatmaps_dir}")

    # Print all Topics
    print("\n" + "="*30)
    print("DETAILED TOPICS FOUND")
    print("="*30)
    print("\n--- DATASET A (PLATO) TOPICS ---")
    for i in range(n_topics_A):
        words = ", ".join([f"{w} ({s:.2f})" for w, s in topics_dict_A[i]])
        print(f"{topic_labels_A[i]}  [{words}]")
        rep_docs = topic_model_A.get_representative_docs(i)
        if rep_docs:
            print(f"  Rep Doc Sample: \"{rep_docs[0][:150]}...\"")

    print("\n--- DATASET B (REPORT-FENO) TOPICS ---")
    for i in range(n_topics_B):
        words = ", ".join([f"{w} ({s:.2f})" for w, s in topics_dict_B[i]])
        print(f"{topic_labels_B[i]}  [{words}]")
        rep_docs = topic_model_B.get_representative_docs(i)
        if rep_docs:
            print(f"  Rep Doc Sample: \"{rep_docs[0][:150]}...\"")
    print("="*30 + "\n")

    # Comparison
    if len(topic_model_A.get_topic_info()) > 1 and len(topic_model_B.get_topic_info()) > 1:
        te_A = topic_model_A.topic_embeddings_[1:]
        te_B = topic_model_B.topic_embeddings_[1:]
        
        sim_matrix = cosine_similarity(te_A, te_B)
        
        # AvgSim bidirezionale (Chandra & Ranjan)
        avg_sim_A_to_B = sim_matrix.max(axis=1).mean()
        avg_sim_B_to_A = sim_matrix.max(axis=0).mean()
        
        print(f"\nAvgSim (A->B): {avg_sim_A_to_B:.4f}")
        print(f"AvgSim (B->A): {avg_sim_B_to_A:.4f}")

        # Most similar pairs
        for i in range(len(te_A)):
            most_similar = np.argmax(sim_matrix[i])
            score = sim_matrix[i, most_similar]
            print(f"Topic A-{i} strongest match: Topic B-{most_similar} (sim: {score:.2f})")

        # CSV Export for detailed analysis
        results_data = []

        for i in range(n_topics_A):
            all_phrases = [sentences_A[j] for j, t in enumerate(topic_model_A.topics_) if t == i]
            
            # Lookup manual labels
            etichetta = manual_labels.get("Plato (A)", {}).get(str(i), {}).get("etichetta", "N/A")
            descrizione = manual_labels.get("Plato (A)", {}).get(str(i), {}).get("descrizione", "N/A")
            
            results_data.append({
                "Dataset": "Plato (A)",
                "Topic_ID": i,
                "Etichetta Descrittiva": etichetta,
                "Di cosa parla?": descrizione,
                "Label": topic_labels_A[i],
                "Keywords": ", ".join([w for w, _ in topics_dict_A[i]]),
                "Representative_Docs": " | ".join(topic_model_A.get_representative_docs(i)),
                "All_Phrases": " | ".join(all_phrases)
            })

        for i in range(n_topics_B):
            all_phrases = [sentences_B[j] for j, t in enumerate(topic_model_B.topics_) if t == i]
            
            # Lookup manual labels
            etichetta = manual_labels.get("Report-Feno (B)", {}).get(str(i), {}).get("etichetta", "N/A")
            descrizione = manual_labels.get("Report-Feno (B)", {}).get(str(i), {}).get("descrizione", "N/A")
            
            results_data.append({
                "Dataset": "Report-Feno (B)",
                "Topic_ID": i,
                "Etichetta Descrittiva": etichetta,
                "Di cosa parla?": descrizione,
                "Label": topic_labels_B[i],
                "Keywords": ", ".join([w for w, _ in topics_dict_B[i]]),
                "Representative_Docs": " | ".join(topic_model_B.get_representative_docs(i)),
                "All_Phrases": " | ".join(all_phrases)
            })
            
        tables_dir = os.path.join("results", "topic_tabs")
        heatmaps_dir = os.path.join("results", "heatmaps")
        os.makedirs(tables_dir, exist_ok=True)
        os.makedirs(heatmaps_dir, exist_ok=True)

        csv_path = os.path.join(tables_dir, "topic_analysis_results.csv")
        df_results = pd.DataFrame(results_data)
        df_results.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"\nDetailed results exported to '{csv_path}'")

        # Interactive heatmap (Plotly)
        heatmap_path = os.path.join(heatmaps_dir, "topic_similarity_heatmap.html")
        fig_heat = go.Figure(data=go.Heatmap(
            z=sim_matrix,
            x=topic_labels_B,
            y=topic_labels_A,
            colorscale='YlOrRd',
            zmin=0, zmax=1,
            text=np.round(sim_matrix, 2),
            texttemplate="%{text}",
            hovertemplate="A: %{y}<br>B: %{x}<br>Sim: %{z:.3f}<extra></extra>"
        ))
        fig_heat.update_layout(
            title="Cross-Model Topic Similarity (Chandra & Ranjan 2022)",
            xaxis_title="Report-Feno Topics",
            yaxis_title="Plato Topics"
        )
        fig_heat.write_html(heatmap_path)
        print(f"\nHeatmap saved as '{heatmap_path}'")
        
        # Shared Latent Space Visualization
        visualize_shared_space(emb_A, emb_B, sentences_A, sentences_B, 
                               label_A="Plato", label_B="Reports")
        
        return global_sim, sim_matrix
    else:
        print("\nNo topics found in one or both models (only outliers). Similarity matrix skipped.")
        return global_sim, None

if __name__ == "__main__":
    file_A = "data/dataset_platone - Foglio1.csv"
    file_B = "data/dataset_NDE_copia - Foglio1.csv"

    # Optional: path to a GGUF model for LlamaCPP topic labeling (set to None to skip)
    LLAMA_MODEL_PATH = None  # e.g. "models/mistral-7b-instruct.Q4_K_M.gguf"

    def load_file(path):
        if not os.path.exists(path):
            print(f"Error: {path} not found.")
            return []
        
        # Try different encodings
        encodings = ['utf-8', 'iso-8859-1', 'cp1252']
        content = None
        for enc in encodings:
            try:
                with open(path, 'r', encoding=enc) as f:
                    content = f.read()
                break
            except UnicodeDecodeError:
                continue
        
        if content is None:
            print(f"Error: Could not decode {path} with common encodings.")
            return []

        # If it looks like a CSV (even if it has .txt extension)
        if "," in content.split("\n", 1)[0] or path.lower().endswith('.csv'):
            try:
                import io
                df = pd.read_csv(io.StringIO(content))
                # Known columns in order of preference
                prefs = ['report', 'Testo', 'dreams', 'text', 'content', 'body', 'dream']
                col = None
                for p in prefs:
                    if p in df.columns:
                        col = p
                        break
                if col is None:
                    col = df.columns[0]
                return df[col].dropna().astype(str).tolist()
            except Exception as e:
                # Fallback to plain text if CSV parsing fails
                print(f"Warning: CSV parsing failed for {path}, treating as plain text. Error: {e}")
                return [content]
        else:
            return [content]

    def _params_key(filename):
        """Derives a stable JSON key from a filename, consistent across save and load."""
        lower = filename.lower()
        if "plato" in lower:
            return "Platone"
        if "nde" in lower:
            return "NDE"
        if "feno" in lower:
            return "Report-Feno"
        if "dream" in lower:
            return "Dreams"
        return os.path.splitext(filename)[0].capitalize()

    def get_params_for_file(filename, params_data):
        """Finds matching parameters in json by derived key."""
        return params_data.get(_params_key(filename))

    print(f"\n{'='*50}")
    print(f"PIPELINE START: {file_A} vs {file_B}")
    print(f"{'='*50}")

    docs_A = load_file(file_A)
    docs_B = load_file(file_B)

    if docs_A and docs_B:
        print("--- Step 1: Preprocessing ---")
        sentences_A, filt_A = split_sentences(docs_A)
        sentences_B, filt_B = split_sentences(docs_B)
        print(f"Dataset A ({os.path.basename(file_A)}): {len(sentences_A)} sentences (filtered {filt_A} too short)")
        print(f"Dataset B ({os.path.basename(file_B)}): {len(sentences_B)} sentences (filtered {filt_B} too short)")

        print("\n--- Step 2: SBERT Encoding ---")
        model_name = 'nickprock/sentence-bert-base-italian-xxl-uncased'
        sbert = SentenceTransformer(model_name)
        cache_dir = os.path.join("cache")
        os.makedirs(cache_dir, exist_ok=True)

        def _cache_paths(filepath):
            stem = os.path.splitext(os.path.basename(filepath))[0]
            return (os.path.join(cache_dir, f"{stem}_sentences.json"),
                    os.path.join(cache_dir, f"{stem}_embeddings.npy"))

        def load_or_encode(filepath, sentences, sbert_model):
            sent_path, emb_path = _cache_paths(filepath)
            if os.path.exists(sent_path) and os.path.exists(emb_path):
                with open(sent_path, "r", encoding="utf-8") as f:
                    cached_sentences = json.load(f)
                if cached_sentences == sentences:
                    print(f"  [{os.path.basename(filepath)}] Loading embeddings from cache...")
                    return np.load(emb_path), sentences
                print(f"  [{os.path.basename(filepath)}] Sentences changed — re-encoding...")
            else:
                print(f"  [{os.path.basename(filepath)}] No cache found — encoding...")
            embeddings = sbert_model.encode(sentences, show_progress_bar=True)
            np.save(emb_path, embeddings)
            with open(sent_path, "w", encoding="utf-8") as f:
                json.dump(sentences, f, ensure_ascii=False)
            return embeddings, sentences

        emb_A, sentences_A = load_or_encode(file_A, sentences_A, sbert)
        emb_B, sentences_B = load_or_encode(file_B, sentences_B, sbert)

        params_file = "best_params.json"
        if os.path.exists(params_file):
            print(f"\nLoading optimized parameters from {params_file}...")
            with open(params_file, "r") as f:
                params_data = json.load(f)
            
            params_A = get_params_for_file(os.path.basename(file_A), params_data)
            params_B = get_params_for_file(os.path.basename(file_B), params_data)
            
            if not params_A or not params_B:
                 print("Warning: Could not find specific params for these files. Using defaults.")
                 params_A = params_A or {'n_neighbors': 15, 'n_components': 5, 'min_cluster_size': 10, 'min_samples': 1}
                 params_B = params_B or {'n_neighbors': 15, 'n_components': 5, 'min_cluster_size': 10, 'min_samples': 1}
        else:
            print("\n--- First run: Running Optuna optimization ---")
            print(f"Optimizing {os.path.basename(file_A)}...")
            params_A = run_optimization(sentences_A, emb_A, sbert)
            print(f"Optimizing {os.path.basename(file_B)}...")
            params_B = run_optimization(sentences_B, emb_B, sbert)
            with open(params_file, "w") as f:
                json.dump({_params_key(os.path.basename(file_A)): params_A,
                       _params_key(os.path.basename(file_B)): params_B}, f, indent=2)
            print(f"Parameters saved to {params_file}")

        # Full Pipeline Execution
        global_sim, sim_matrix = run_pipeline(sentences_A, sentences_B, emb_A, emb_B, params_A, params_B, sbert, LLAMA_MODEL_PATH)
        
        # Additional Terminal Output for the user
        print(f"\n{'='*50}")
        print("FINAL SUMMARY - TERMINAL OUTPUT")
        print(f"{'='*50}")
        print(f"Dataset A: {file_A}")
        print(f"Dataset B: {file_B}")
        print(f"Global Semantic Alignment (SBERT): {global_sim:.4f}")
        
        if sim_matrix is not None:
            print("\nUMAP maps:    results/maps/umap_plato.html")
            print("              results/maps/umap_report.html")
            print("Heatmap:      results/heatmaps/topic_similarity_heatmap.html")
            print("CSV:          results/topic_tabs/topic_analysis_results.csv")
        else:
            print("\nTopic Modeling comparison skipped (insufficient clusters).")
            
        print(f"{'='*50}\n")
    else:
        print("Pipeline aborted due to missing files.")
