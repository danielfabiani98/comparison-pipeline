import argparse
import random
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
import nltk
from nltk.corpus import wordnet as wn
from wordfreq import word_frequency

nltk.download("wordnet", quiet=True)

MODEL_ID = "Qwen/Qwen3-0.6B"
TOP_K = 10
POS_MAP = {"n": "sostantivo", "a": "aggettivo", "r": "avverbio"}


# ── 1. Selezione parola inglese casuale ───────────────────────────────────────

def get_random_english_word() -> tuple[str, str]:
    """Restituisce (parola, pos) campionando da WordNet (noun/adj/adv)."""
    pos_choices = ["n", "a", "r"]
    while True:
        pos = random.choice(pos_choices)
        synsets = list(wn.all_synsets(pos))
        synset = random.choice(synsets)
        lemmas = [l.name().replace("_", " ") for l in synset.lemmas()
                  if "_" not in l.name() and l.name().isalpha()]
        if lemmas:
            return random.choice(lemmas), pos


# ── 2. Parola → embedding ─────────────────────────────────────────────────────

def word_to_embedding(
    word: str,
    tokenizer: AutoTokenizer,
    embedding_matrix: torch.Tensor,
) -> tuple[torch.Tensor, list[int]]:
    """
    Tokenizza la parola e restituisce il suo embedding L2-normalizzato.
    Se la parola produce più token, fa la media dei vettori.
    """
    token_ids = tokenizer.encode(word, add_special_tokens=False)
    vecs = embedding_matrix[token_ids]          # [n_tokens, hidden]
    emb = vecs.mean(dim=0)                      # [hidden]
    emb = F.normalize(emb, p=2, dim=0)
    return emb, token_ids


# ── 3. Top-K token più vicini ─────────────────────────────────────────────────

def find_top_k_nearest(
    query_emb: torch.Tensor,
    embedding_matrix: torch.Tensor,
    k: int = 50,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Calcola cosine similarity tra query e tutti i token del vocabolario.
    Restituisce (scores, token_ids) per i top-k.
    """
    norm_matrix = F.normalize(embedding_matrix, p=2, dim=1)  # [vocab, hidden]
    cosine_sim = norm_matrix @ query_emb                      # [vocab]
    scores, ids = torch.topk(cosine_sim, k=k)
    return scores, ids


# ── 4. Filtro token inglesi ───────────────────────────────────────────────────

def is_english_token(token_str: str) -> bool:
    """
    True se il token è una parola inglese leggibile:
    - solo lettere ASCII (niente CJK, punteggiatura, numeri)
    - frequenza > 0 nel corpus inglese di wordfreq
    """
    clean = token_str.strip()
    if not clean or not clean.isalpha() or not clean.isascii():
        return False
    return word_frequency(clean.lower(), "en") > 0


# ── 5. Stampa risultati ───────────────────────────────────────────────────────

def print_results(
    word: str,
    pos: str,
    token_ids_input: list[int],
    top_scores: torch.Tensor,
    top_ids: torch.Tensor,
    tokenizer: AutoTokenizer,
    english_only: bool,
) -> None:
    input_ids_set = set(token_ids_input)
    pos_label = POS_MAP.get(pos, pos)

    print(f"\nParola input : '{word}'  [{pos_label}]")
    print(f"Tokenizzata  : {len(token_ids_input)} token  (IDs: {token_ids_input})")
    print()

    header = f"TOP {TOP_K} TOKEN PIÙ VICINI" + (" (solo inglese)" if english_only else "")
    sep = "─" * 52
    print(header)
    print(sep)
    print(f" {'Rank':>4}  {'Token ID':>8}  {'Token':<20}  {'Cos Sim':>8}")
    print(sep)

    rank = 0
    for score, tid in zip(top_scores.tolist(), top_ids.tolist()):
        decoded = tokenizer.decode([tid])
        if english_only and not is_english_token(decoded):
            continue
        rank += 1
        marker = "  ← input" if tid in input_ids_set else ""
        print(f" {rank:>4}  {tid:>8}  {repr(decoded):<20}  {score:>8.4f}{marker}")
        if rank >= TOP_K:
            break

    print(sep)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen3 token embedding explorer")
    parser.add_argument(
        "--english-only",
        action="store_true",
        help="Filtra l'output mantenendo solo token inglesi leggibili",
    )
    args = parser.parse_args()

    print(f"Caricamento di {MODEL_ID} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModel.from_pretrained(MODEL_ID, torch_dtype=torch.float32, trust_remote_code=True)
    model.eval()

    embedding_matrix = model.get_input_embeddings().weight.data
    vocab_size, hidden_size = embedding_matrix.shape
    print(f"Modello pronto  |  vocabolario: {vocab_size}  |  dim: {hidden_size}")

    word, pos = get_random_english_word()
    query_emb, token_ids_input = word_to_embedding(word, tokenizer, embedding_matrix)

    # Candidati: top 50 per avere margine sufficiente con il filtro inglese
    top_scores, top_ids = find_top_k_nearest(query_emb, embedding_matrix, k=50)

    print_results(word, pos, token_ids_input, top_scores, top_ids, tokenizer, args.english_only)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        traceback.print_exc()
