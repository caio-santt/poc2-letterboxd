#!/usr/bin/env python3
"""
Mescla os metadados temporais/sociais originais do v1 (`poc2/data/movies_v1_filtered.json`)
com os metadados estaticos enriquecidos do `boxdspiderv2` (`poc2/data/movies_v2_raw.json`),
gerando `poc2/data/movies_enriched.json` para os 660 filmes validos do POC II.

Regras de Mesclagem (Consistencia Temporal + Enriquecimento Estatico):
1. Metricas dinamicas/sociais (viewsCount, ratedCount, likesCount, fansCount, listedCount,
   totalReviewsCount, collectedReviewsCount, letterboxdRatingAvg, trueRatingAvg,
   starRatingsDistribution) sao 100% preservadas do v1 (fotografia da epoca das reviews).
2. Campos estaticos intrinsecos a obra que estavam truncados ou ausentes no v1 sao
   incorporados/corrigidos a partir do v2:
   - `synopsis` e `tagline` (novos do v2)
   - `themes` (subgeneros/temas Nanocrowd do Letterboxd, novos do v2)
   - `directors` (uniao ordenada v2 + v1, corrigindo 71 filmes onde o v1 omitiu co-diretores)
   - `genres` (uniao ordenada v2 + v1 sem "null", corrigindo 54 filmes com generos faltantes)
   - `cast` (elenco completo do v2 sem o corte de 10 nomes do v1 e sem "null")
   - `crew` (equipe tecnica estruturada por funcao, novo do v2)
   - `countries`, `studios`, `languages` (novos do v2)
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "poc2" / "data"


def ordered_union(primary: list[str] | None, fallback: list[str] | None) -> list[str]:
    out: list[str] = []
    for item in (primary or []) + (fallback or []):
        if item and item != "null" and item not in out:
            out.append(item)
    return out


def main() -> None:
    v1_path = DATA_DIR / "movies_v1_filtered.json"
    v2_path = DATA_DIR / "movies_v2_raw.json"
    out_path = DATA_DIR / "movies_enriched.json"

    v1_movies: dict[str, dict] = json.load(open(v1_path, "r", encoding="utf-8"))["movies"]
    v2_list: list[dict] = json.load(open(v2_path, "r", encoding="utf-8"))
    v2_movies: dict[str, dict] = {d["slug"]: d for d in v2_list}

    enriched: dict[str, dict] = {}
    missing_in_v2: list[str] = []

    for slug, m1 in v1_movies.items():
        m2 = v2_movies.get(slug)
        if not m2:
            missing_in_v2.append(slug)
            continue

        v1_cast_clean = [c for c in (m1.get("cast") or []) if c and c != "null"]
        v2_cast_clean = [c for c in (m2.get("cast") or []) if c and c != "null"]

        merged = {
            # --- Identificacao e Posicao ---
            "slug": slug,
            "datasetRank": m1["datasetRank"],
            "page": m1["page"],
            "name": m1["name"],
            "originalName": m1["originalName"],
            "releaseYear": m1["releaseYear"],
            "durationMin": m1["durationMin"] or m2.get("duration_mins"),
            # --- Contexto Textual e Tematico da Obra (Novo v2 + v1 corrigido) ---
            "synopsis": m2.get("synopsis"),
            "tagline": m2.get("tagline"),
            "genres": ordered_union(m2.get("genres"), m1.get("genres")),
            "themes": m2.get("themes") or [],
            # --- Creditos e Origem Completa (v2 + fallback v1) ---
            "directors": ordered_union(m2.get("directors"), m1.get("directors")),
            "cast": v2_cast_clean if v2_cast_clean else v1_cast_clean,
            "crew": m2.get("crew") or {},
            "countries": m2.get("countries") or ["Brazil"],
            "language": m1["language"],
            "languages": m2.get("language") or ([m1["language"]] if m1.get("language") else []),
            "studios": m2.get("studios") or [],
            # --- Metricas Temporais / Sociais Originais (Preservadas 100% do v1) ---
            "letterboxdRatingAvg": m1["letterboxdRatingAvg"],
            "trueRatingAvg": m1["trueRatingAvg"],
            "starRatingsDistribution": m1["starRatingsDistribution"],
            "ratedCount": m1["ratedCount"],
            "viewsCount": m1["viewsCount"],
            "listedCount": m1["listedCount"],
            "likesCount": m1["likesCount"],
            "fansCount": m1["fansCount"],
            "totalReviewsCount": m1["totalReviewsCount"],
            "collectedReviewsCount": m1["collectedReviewsCount"],
            # --- Contagens Reais no Recorte Filtrado do POC II ---
            "uniqueReviewsInDataset": m1["uniqueReviewsInDataset"],
            "threadsCount": m1["threadsCount"],
            "totalCommentsCount": m1["totalCommentsCount"],
            "keptStandaloneReviewsCount": m1["keptStandaloneReviewsCount"],
        }
        enriched[slug] = merged

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"movies": enriched}, f, ensure_ascii=False, indent=2)

    print(f"Gerado {out_path} com {len(enriched)} filmes enriquecidos (faltantes no v2: {len(missing_in_v2)}).")


if __name__ == "__main__":
    main()
