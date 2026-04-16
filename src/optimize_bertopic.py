import os
import csv
import optuna
from optuna.samplers import NSGAIISampler
from sklearn.feature_extraction.text import CountVectorizer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from src.model import run_bertopic

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _define_search_space(trial, n_rows):
    """Adapts search space ranges based on dataset size."""
    if n_rows < 1000:
        return {
            'n_components':     trial.suggest_int('n_components', 2, 10),
            'n_neighbors':      trial.suggest_int('n_neighbors', 5, 20),
            'min_cluster_size': trial.suggest_int('min_cluster_size', 2, 15),
            'min_samples':      trial.suggest_int('min_samples', 1, 5),
        }
    elif n_rows < 5000:
        return {
            'n_components':     trial.suggest_int('n_components', 2, 20),
            'n_neighbors':      trial.suggest_int('n_neighbors', 10, 30),
            'min_cluster_size': trial.suggest_int('min_cluster_size', 5, 30),
            'min_samples':      trial.suggest_int('min_samples', 1, 10),
        }
    else:
        return {
            'n_components':     trial.suggest_int('n_components', 2, 20),
            'n_neighbors':      trial.suggest_int('n_neighbors', 15, 50),
            'min_cluster_size': trial.suggest_int('min_cluster_size', 10, 50),
            'min_samples':      trial.suggest_int('min_samples', 2, 20),
        }


def objective(trial, sentences, embeddings, sbert_model):
    params = _define_search_space(trial, len(sentences))
    vectorizer = CountVectorizer(
        tokenizer=lambda doc: [t for t in word_tokenize(doc.lower()) if t.isalpha()],
        token_pattern=None,
        stop_words=stopwords.words('italian') + stopwords.words('english')
    )

    try:
        model, topics, cv_coherence = run_bertopic(
            data=sentences,
            embeddings=embeddings,
            vectorizer_model=vectorizer,
            embedding_model=sbert_model,
            n_neighbors=params['n_neighbors'],
            n_components=params['n_components'],
            min_cluster_size=params['min_cluster_size'],
            min_samples=params['min_samples'],
        )
    except Exception:
        raise optuna.exceptions.TrialPruned()

    n_real_topics = len([t for t in model.get_topics() if t != -1])
    if n_real_topics < 2:
        raise optuna.exceptions.TrialPruned()

    if cv_coherence < 0:
        raise optuna.exceptions.TrialPruned()

    trial.set_user_attr('n_topics', n_real_topics)
    return cv_coherence


def run_optimization(sentences, embeddings, sbert_model, n_trials=60):
    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(
        sampler=sampler,
        direction='maximize'
    )
    study.optimize(
        lambda trial: objective(trial, sentences, embeddings, sbert_model),
        n_trials=n_trials
    )

    # Save all trial results to CSV
    os.makedirs(os.path.join("results", "optuna"), exist_ok=True)
    csv_path = os.path.join("results", "optuna", "optuna_trials.csv")
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['trial', 'state', 'cv_coherence',
                         'n_components', 'n_neighbors', 'min_cluster_size', 'min_samples', 'n_topics'])
        for t in study.trials:
            if t.state == optuna.trial.TrialState.COMPLETE:
                writer.writerow([t.number, 'complete',
                                  f"{t.values[0]:.4f}",
                                  t.params['n_components'], t.params['n_neighbors'],
                                  t.params['min_cluster_size'], t.params['min_samples'],
                                  t.user_attrs.get('n_topics', '')])
            elif t.state == optuna.trial.TrialState.PRUNED:
                writer.writerow([t.number, 'pruned', '',
                                  t.params.get('n_components', ''), t.params.get('n_neighbors', ''),
                                  t.params.get('min_cluster_size', ''), t.params.get('min_samples', ''), ''])
    print(f"  Trial results saved to: {csv_path}")

    best_trial = study.best_trial
    if not best_trial:
        print("Warning: No valid trials found. Using conservative defaults.")
        return {'n_neighbors': 5, 'n_components': 3, 'min_cluster_size': 3, 'min_samples': 1}

    print(f"Best params: {best_trial.params}")
    print(f"  C_v Coherence: {best_trial.value:.4f}")
    print(f"  Topics found: {best_trial.user_attrs.get('n_topics', '?')}")

    return best_trial.params
