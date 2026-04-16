"""
qwen3_wordnet_analysis.py

Per N=100 parole inglesi casuali:
  - trova sinonimi e contrari tramite WordNet
  - calcola l'embedding di ogni parola dalla matrice di input di Qwen3-0.6B
  - calcola cosine similarity (media + std) tra parola e sinonimi / contrari
  - salva tutto in CSV
  - stampa media e std globale sinonimi vs contrari

Flag:
  --resume    Riutilizza le parole già presenti nel CSV esistente
              invece di campionarne di nuove.
"""

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
import nltk
from nltk.corpus import wordnet as wn

nltk.download("wordnet", quiet=True)

# ── Config ─────────────────────────────────────────────────────────────────────
MODEL_ID  = "Qwen/Qwen3-0.6B"
N_WORDS   = 100
OUT_CSV   = str(Path(__file__).parent / "wordnet_cosine_analysis.csv")
POS_LABEL = {"n": "noun", "a": "adjective", "r": "adverb"}
POS_INV   = {v: k for k, v in POS_LABEL.items()}


# ── WordNet helpers ────────────────────────────────────────────────────────────

def _clean(name: str) -> str | None:
    clean = name.replace("_", " ").strip()
    if clean.isalpha() and " " not in clean:
        return clean
    return None


def get_synonyms_antonyms(word: str) -> tuple[list[str], list[str]]:
    synonyms: set[str] = set()
    antonyms: set[str] = set()
    word_lower = word.lower()
    for syn in wn.synsets(word):
        for lemma in syn.lemmas():
            name = _clean(lemma.name())
            if name and name.lower() != word_lower:
                synonyms.add(name.lower())
            for ant in lemma.antonyms():
                ant_name = _clean(ant.name())
                if ant_name:
                    antonyms.add(ant_name.lower())
    return sorted(synonyms), sorted(antonyms)


def get_random_word_with_synonyms(max_attempts: int = 500) -> tuple[str, str, list, list] | None:
    """Campiona una parola con ≥2 sinonimi e ≥2 contrari."""
    pos_choices = ["n", "a", "r"]
    for _ in range(max_attempts):
        pos = random.choice(pos_choices)
        synsets = list(wn.all_synsets(pos))
        synset  = random.choice(synsets)
        candidates = [l.name() for l in synset.lemmas() if _clean(l.name()) is not None]
        if not candidates:
            continue
        word = random.choice(candidates).lower()
        synonyms, antonyms = get_synonyms_antonyms(word)
        if len(synonyms) >= 2 and len(antonyms) >= 2:
            return word, pos, synonyms, antonyms
    return None


def load_words_from_csv(csv_path: str) -> list[tuple[str, str, list, list]]:
    """
    Carica le parole già analizzate dal CSV esistente.
    Restituisce lista di (word, pos, synonyms, antonyms).
    """
    df = pd.read_csv(csv_path, sep=";", decimal=",")
    words_data = []
    for _, row in df.iterrows():
        word     = row["word"]
        pos      = POS_INV.get(row["pos"], "n")
        synonyms = row["synonyms"].split("|") if pd.notna(row["synonyms"]) and row["synonyms"] else []
        antonyms = row["antonyms"].split("|") if pd.notna(row["antonyms"]) and row["antonyms"] else []
        words_data.append((word, pos, synonyms, antonyms))
    print(f"Resume: caricate {len(words_data)} parole dal CSV esistente.")
    return words_data


# ── Embedding helpers ──────────────────────────────────────────────────────────

def word_to_embedding(
    word: str,
    tokenizer: AutoTokenizer,
    embedding_matrix: torch.Tensor,
) -> torch.Tensor | None:
    token_ids = tokenizer.encode(word, add_special_tokens=False)
    if not token_ids:
        return None
    vecs = embedding_matrix[token_ids]
    return F.normalize(vecs.mean(dim=0), p=2, dim=0)


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a * b).sum().item()


# ── Core loop ──────────────────────────────────────────────────────────────────

def analyze_word(
    word: str,
    pos: str,
    synonyms: list[str],
    antonyms: list[str],
    tokenizer: AutoTokenizer,
    embedding_matrix: torch.Tensor,
) -> dict | None:
    word_emb = word_to_embedding(word, tokenizer, embedding_matrix)
    if word_emb is None:
        return None

    # Calcola tutte le sim per sinonimi e contrari
    syn_pairs = [(s, cosine_sim(word_emb, e)) for s in synonyms
                 if (e := word_to_embedding(s, tokenizer, embedding_matrix)) is not None]
    ant_sims  = [cosine_sim(word_emb, e) for a in antonyms
                 if (e := word_to_embedding(a, tokenizer, embedding_matrix)) is not None]

    # Se N_sinonimi > N_contrari, tieni solo i top N_contrari sinonimi per cosine sim
    n_ant = len(ant_sims)
    if len(syn_pairs) > n_ant:
        syn_pairs = sorted(syn_pairs, key=lambda x: x[1], reverse=True)[:n_ant]
        synonyms_used = [s for s, _ in syn_pairs]
        trimmed = True
    else:
        synonyms_used = [s for s, _ in syn_pairs]
        trimmed = False

    syn_sims = [sim for _, sim in syn_pairs]

    mean_syn = float(np.mean(syn_sims))   if syn_sims else None
    std_syn  = float(np.std(syn_sims))    if len(syn_sims) > 1 else (0.0 if syn_sims else None)
    mean_ant = float(np.mean(ant_sims))   if ant_sims else None
    std_ant  = float(np.std(ant_sims))    if len(ant_sims) > 1 else (0.0 if ant_sims else None)

    return {
        "word":                   word,
        "pos":                    POS_LABEL.get(pos, pos),
        "n_synonyms_total":       len(synonyms),
        "n_synonyms_used":        len(syn_sims),
        "n_antonyms":             len(antonyms),
        "synonyms_used":          "|".join(synonyms_used),
        "synonyms_all":           "|".join(synonyms),
        "antonyms":               "|".join(antonyms),
        "trimmed_synonyms":       trimmed,
        "mean_cos_sim_synonyms":  round(mean_syn, 4) if mean_syn is not None else None,
        "std_cos_sim_synonyms":   round(std_syn,  4) if std_syn  is not None else None,
        "mean_cos_sim_antonyms":  round(mean_ant, 4) if mean_ant is not None else None,
        "std_cos_sim_antonyms":   round(std_ant,  4) if std_ant  is not None else None,
    }


def run_analysis(
    tokenizer: AutoTokenizer,
    embedding_matrix: torch.Tensor,
    word_list: list[tuple] | None = None,
    n_words: int = N_WORDS,
) -> list[dict]:
    """
    Se word_list è fornita (resume), analizza quelle parole.
    Altrimenti campiona n_words parole nuove.
    """
    rows      = []
    collected = 0
    total     = len(word_list) if word_list else n_words
    source    = iter(word_list) if word_list else None

    while collected < total:
        if source is not None:
            try:
                word, pos, synonyms, antonyms = next(source)
            except StopIteration:
                break
        else:
            result = get_random_word_with_synonyms()
            if result is None:
                continue
            word, pos, synonyms, antonyms = result

        row = analyze_word(word, pos, synonyms, antonyms, tokenizer, embedding_matrix)
        if row is None:
            continue

        rows.append(row)
        collected += 1
        trimmed_marker = f" [top {row['n_synonyms_used']}/{row['n_synonyms_total']}]" if row["trimmed_synonyms"] else ""
        print(
            f"[{collected:>3}/{total}]  {word:<22}"
            f"  syn={row['mean_cos_sim_synonyms']:.3f}±{row['std_cos_sim_synonyms']:.3f}{trimmed_marker}"
            f"  ant={row['mean_cos_sim_antonyms']:.3f}±{row['std_cos_sim_antonyms']:.3f}"
        )

    return rows


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Riutilizza le parole già presenti nel CSV invece di campionarne di nuove",
    )
    parser.add_argument(
        "--n-words",
        type=int,
        default=N_WORDS,
        help=f"Numero di parole da analizzare (default: {N_WORDS})",
    )
    args = parser.parse_args()

    print(f"Caricamento {MODEL_ID} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model     = AutoModel.from_pretrained(MODEL_ID, torch_dtype=torch.float32, trust_remote_code=True)
    model.eval()

    embedding_matrix = model.get_input_embeddings().weight.data
    vocab_size, hidden_size = embedding_matrix.shape
    print(f"Modello pronto  |  vocab: {vocab_size}  |  dim: {hidden_size}\n")

    word_list = None
    if args.resume:
        if not Path(OUT_CSV).exists():
            print(f"ERRORE: CSV non trovato in {OUT_CSV}. Lancia prima senza --resume.")
            return
        word_list = load_words_from_csv(OUT_CSV)

    rows = run_analysis(tokenizer, embedding_matrix, word_list=word_list, n_words=args.n_words)

    # ── Salvataggio CSV ────────────────────────────────────────────────────────
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8", sep=";", decimal=",")
    print(f"\nCSV salvato: {OUT_CSV}")

    # ── Riepilogo globale ──────────────────────────────────────────────────────
    syn_vals = df["mean_cos_sim_synonyms"].dropna()
    ant_vals = df["mean_cos_sim_antonyms"].dropna()

    print("\n" + "=" * 50)
    print("RIEPILOGO GLOBALE")
    print("=" * 50)
    print(f"Parole analizzate         : {len(df)}")
    print(f"Media cos_sim SINONIMI    : {syn_vals.mean():.4f}  (std: {syn_vals.std():.4f})")
    print(f"Media cos_sim CONTRARI    : {ant_vals.mean():.4f}  (std: {ant_vals.std():.4f})")
    print(f"Differenza (syn - ant)    : {syn_vals.mean() - ant_vals.mean():.4f}")
    print("=" * 50)


if __name__ == "__main__":
    main()
