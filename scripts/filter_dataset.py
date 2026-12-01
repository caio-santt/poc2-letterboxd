#!/usr/bin/env python3
"""
Pipeline de filtragem e higienizacao do dataset do POC II (Letterboxd).

Le de forma somente-leitura (streaming):
  - datasets/movies_info.json
  - datasets/movies_reviews.jsonl

Aplica:
  1. Deduplicacao de reviews por `reviewURL` (remove as 38 duplicatas).
  2. Higienizacao de sentinelas:
     - `reviewRating == "none"` -> None (null)
     - `reviewLang == "null"`   -> None (null)
     - `"null"` em `genres`     -> removido da lista
  3. Filtro de Filmes: retem filmes com `>= min_threads` reviews comentadas
     (padrao: >= 5 threads -> 663 filmes, retendo 95,9% de todas as threads).
  4. Extracao de Threads (`commentsCount > 0`): retem 100% das threads dos
     filmes selecionados sem descartar comentarios curtos (35.656 threads).
  5. Extracao de Reviews Singulares (`commentsCount == 0`): retem reviews sem
     comentarios dos filmes selecionados que atendam `reviewLikesCount >= min_likes`
     e `reviewWordCount >= min_words` (padrao: likes >= 5 e palavras >= 15 -> 35.486).

Gera em `poc2/data/`:
  - `filtered_slugs.txt`        : lista ordenada dos slugs retidos (para o boxdspiderv2)
  - `movies_v1_filtered.json`   : metadados originais do v1 apenas dos filmes retidos + contagens
  - `threads.jsonl`             : todas as threads dos filmes retidos
  - `standalone_reviews.jsonl`  : reviews singulares filtradas dos filmes retidos
  - `filter_summary.json`       : estatisticas completas da filtragem
"""

from __future__ import annotations

import argparse
import collections
import json
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATASETS_DIR = ROOT_DIR / "datasets"
OUT_DIR = ROOT_DIR / "poc2" / "data"

WORD_RE = re.compile(r"\w+", re.UNICODE)

# Slugs removidos do Letterboxd (404 em 2026 - videos amadores do YouTube)
EXCLUDED_INVALID_SLUGS = {
    "blogueirinha-the-ugly",
    "os-bagunceiros",
    "herobrine-the-legend",
}


def count_words(text: str | None) -> int:
    if not text:
        return 0
    return len(WORD_RE.findall(text.strip()))


def clean_review_record(raw: dict) -> dict:
    """Normaliza sentinelas e adiciona contagens de palavras uteis para analise."""
    rec = dict(raw)
    if rec.get("reviewRating") == "none":
        rec["reviewRating"] = None
    if rec.get("reviewLang") == "null":
        rec["reviewLang"] = None

    rev_text = (rec.get("reviewText") or "").strip()
    rec["reviewText"] = rev_text
    rec["reviewWordCount"] = count_words(rev_text)

    comments = rec.get("comments") or []
    total_comment_words = 0
    for c in comments:
        c_text = (c.get("commentText") or "").strip()
        c["commentText"] = c_text
        total_comment_words += count_words(c_text)
    rec["totalCommentWords"] = total_comment_words
    return rec


def main() -> None:
    parser = argparse.ArgumentParser(description="Filtra e higieniza os dados para o POC II.")
    parser.add_argument("--min-threads", type=int, default=5, help="Minimo de threads no filme (padrao: 5)")
    parser.add_argument("--min-likes", type=int, default=5, help="Minimo de likes para reviews sem comentarios (padrao: 5)")
    parser.add_argument("--min-words", type=int, default=15, help="Minimo de palavras para reviews sem comentarios (padrao: 15)")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    info_path = DATASETS_DIR / "movies_info.json"
    reviews_path = DATASETS_DIR / "movies_reviews.jsonl"

    print(f"[1/3] Carregando metadados originais de {info_path} ...")
    with open(info_path, "r", encoding="utf-8") as f:
        movies_data = json.load(f)["movies"]

    ordered_slugs = list(movies_data.keys())
    print(f"      Total de filmes no dataset bruto: {len(ordered_slugs)}")

    # Passagem 1: contar reviews, threads e comentarios unicos por filme
    print(f"[2/3] Passagem 1 em {reviews_path} (contagem por filme e deduplicacao) ...")
    seen_urls: set[str] = set()
    dup_lines = 0
    total_unique_reviews = 0
    total_unique_threads = 0
    total_unique_comments = 0

    movie_reviews_cnt: collections.Counter[str] = collections.Counter()
    movie_threads_cnt: collections.Counter[str] = collections.Counter()
    movie_comments_cnt: collections.Counter[str] = collections.Counter()

    with open(reviews_path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            url = r["reviewURL"]
            if url in seen_urls:
                dup_lines += 1
                continue
            seen_urls.add(url)

            slug = r["movieName"]
            cc = r.get("commentsCount") or 0
            total_unique_reviews += 1
            movie_reviews_cnt[slug] += 1
            if cc > 0:
                total_unique_threads += 1
                total_unique_comments += cc
                movie_threads_cnt[slug] += 1
                movie_comments_cnt[slug] += cc

    # Selecionar filmes com >= min_threads mantendo a ordem original de movies_info.json
    # e descartando slugs invalidos/removidos da plataforma
    kept_slugs_list = [
        s for s in ordered_slugs
        if movie_threads_cnt[s] >= args.min_threads and s not in EXCLUDED_INVALID_SLUGS
    ]
    kept_slugs_set = set(kept_slugs_list)

    print(
        f"      Filmes retidos (>= {args.min_threads} threads): {len(kept_slugs_list)} / {len(ordered_slugs)} "
        f"({len(kept_slugs_list) / len(ordered_slugs) * 100:.1f}%)"
    )

    # Passagem 2: gravar threads.jsonl e standalone_reviews.jsonl em streaming
    print(f"[3/3] Passagem 2: exportando arquivos filtrados para {OUT_DIR} ...")
    seen_urls.clear()

    threads_out_path = OUT_DIR / "threads.jsonl"
    standalone_out_path = OUT_DIR / "standalone_reviews.jsonl"
    unified_out_path = OUT_DIR / "reviews_filtered.jsonl"
    slugs_out_path = OUT_DIR / "filtered_slugs.txt"
    movies_out_path = OUT_DIR / "movies_v1_filtered.json"
    summary_out_path = OUT_DIR / "filter_summary.json"

    kept_threads_count = 0
    kept_comments_count = 0
    kept_standalone_count = 0
    kept_movies_total_reviews = 0
    movie_standalone_cnt: collections.Counter[str] = collections.Counter()

    with (
        open(reviews_path, "r", encoding="utf-8") as fin,
        open(threads_out_path, "w", encoding="utf-8") as f_threads,
        open(standalone_out_path, "w", encoding="utf-8") as f_standalone,
        open(unified_out_path, "w", encoding="utf-8") as f_unified,
    ):
        for line in fin:
            r = json.loads(line)
            url = r["reviewURL"]
            if url in seen_urls:
                continue
            seen_urls.add(url)

            slug = r["movieName"]
            if slug not in kept_slugs_set:
                continue

            kept_movies_total_reviews += 1
            cc = r.get("commentsCount") or 0

            if cc > 0:
                cleaned = clean_review_record(r)
                line_out = json.dumps(cleaned, ensure_ascii=False) + "\n"
                f_threads.write(line_out)
                f_unified.write(line_out)
                kept_threads_count += 1
                kept_comments_count += cc
            else:
                likes = r.get("reviewLikesCount") or 0
                if likes >= args.min_likes:
                    n_words = count_words(r.get("reviewText"))
                    if n_words >= args.min_words:
                        cleaned = clean_review_record(r)
                        line_out = json.dumps(cleaned, ensure_ascii=False) + "\n"
                        f_standalone.write(line_out)
                        f_unified.write(line_out)
                        kept_standalone_count += 1
                        movie_standalone_cnt[slug] += 1

    # Salvar filtered_slugs.txt
    with open(slugs_out_path, "w", encoding="utf-8") as f:
        for slug in kept_slugs_list:
            f.write(slug + "\n")

    # Construir e salvar movies_v1_filtered.json higienizado
    filtered_movies_dict = {}
    for rank_idx, slug in enumerate(kept_slugs_list, start=1):
        raw_info = dict(movies_data[slug]["info"])
        # Limpar "null" literal da lista de generos e cast se existir
        raw_genres = raw_info.get("genres") or []
        raw_info["genres"] = [g for g in raw_genres if g and g != "null"]
        raw_cast = raw_info.get("cast") or []
        raw_info["cast"] = [c for c in raw_cast if c and c != "null"]
        raw_info["slug"] = slug
        raw_info["datasetRank"] = rank_idx
        raw_info["uniqueReviewsInDataset"] = movie_reviews_cnt[slug]
        raw_info["threadsCount"] = movie_threads_cnt[slug]
        raw_info["totalCommentsCount"] = movie_comments_cnt[slug]
        raw_info["keptStandaloneReviewsCount"] = movie_standalone_cnt[slug]
        filtered_movies_dict[slug] = raw_info

    with open(movies_out_path, "w", encoding="utf-8") as f:
        json.dump({"movies": filtered_movies_dict}, f, ensure_ascii=False, indent=2)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "parameters": {
            "min_threads_per_movie": args.min_threads,
            "standalone_min_likes": args.min_likes,
            "standalone_min_words": args.min_words,
        },
        "raw_dataset": {
            "total_movies": len(ordered_slugs),
            "movies_with_at_least_1_thread": sum(1 for s in ordered_slugs if movie_threads_cnt[s] >= 1),
            "total_review_lines": total_unique_reviews + dup_lines,
            "duplicate_review_lines_removed": dup_lines,
            "unique_reviews": total_unique_reviews,
            "unique_threads": total_unique_threads,
            "total_comments": total_unique_comments,
        },
        "filtered_dataset": {
            "kept_movies": len(kept_slugs_list),
            "kept_movies_pct": round(len(kept_slugs_list) / len(ordered_slugs) * 100, 2),
            "total_reviews_in_kept_movies": kept_movies_total_reviews,
            "total_reviews_in_kept_movies_pct": round(kept_movies_total_reviews / total_unique_reviews * 100, 2),
            "kept_threads": kept_threads_count,
            "kept_threads_pct": round(kept_threads_count / total_unique_threads * 100, 2),
            "kept_comments": kept_comments_count,
            "kept_comments_pct": round(kept_comments_count / total_unique_comments * 100, 2),
            "kept_standalone_reviews": kept_standalone_count,
            "total_records_for_llm": kept_threads_count + kept_standalone_count,
        },
        "output_files": {
            "filtered_slugs": str(slugs_out_path.relative_to(ROOT_DIR)),
            "movies_v1_filtered": str(movies_out_path.relative_to(ROOT_DIR)),
            "reviews_filtered": str(unified_out_path.relative_to(ROOT_DIR)),
            "threads": str(threads_out_path.relative_to(ROOT_DIR)),
            "standalone_reviews": str(standalone_out_path.relative_to(ROOT_DIR)),
        },
    }

    with open(summary_out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== RESUMO DA FILTRAGEM CONCLUIDA ===")
    print(json.dumps(summary["filtered_dataset"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
