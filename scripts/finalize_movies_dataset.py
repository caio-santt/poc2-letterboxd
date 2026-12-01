#!/usr/bin/env python3
"""
Consolida o dataset final de filmes (poc2/data/movies_enriched.json) adicionando:
1. Macro-Temas via consenso multi-modelo LLM (primaryMacroTheme, secondaryMacroThemes, etc.);
2. Macro-Generos do artigo WebMedia 2025 (Narrative Fiction, Historical/War, Musical/Documentary);
3. Metricas matematicas de polarizacao sobre starRatingsDistribution (ratingStdDev, ratingVariance,
   bimodalityCoefficient, extremeRatingsRatio) e os 4 Perfis de Distribuicao de Notas via K-Means (k=4)
   calibrados nos 1.737 filmes do POC I / WebMedia 2025 (Highly-Rated, Polarizing, Tepid/Balanced, Well-Distributed).
"""

import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

ROOT_DIR = Path("/home/caio/UFMG/projeto_orientado")
RAW_MOVIES_PATH = ROOT_DIR / "datasets" / "movies_info.json"
ENRICHED_MOVIES_PATH = ROOT_DIR / "poc2" / "data" / "movies_enriched.json"
CONSENSUS_THEMES_PATH = ROOT_DIR / "poc2" / "data" / "themes_660" / "themes_660_consensus_report.json"

STARS = [0.5 * i for i in range(1, 11)]  # [0.5, 1.0, ..., 5.0]


def compute_histogram_metrics(hist: list[int]) -> dict[str, float]:
    total = sum(hist)
    if total <= 0:
        return {
            "ratingMeanFromHist": 0.0,
            "ratingStdDev": 0.0,
            "ratingVariance": 0.0,
            "ratingSkewness": 0.0,
            "ratingKurtosis": 0.0,
            "bimodalityCoefficient": 0.0,
            "extremeRatingsRatio": 0.0,
            "lowExtremeRatio": 0.0,
            "highExtremeRatio": 0.0,
        }

    probs = [c / total for c in hist]
    mean = sum(p * s for p, s in zip(probs, STARS))
    var = sum(p * ((s - mean) ** 2) for p, s in zip(probs, STARS))
    std = math.sqrt(var)

    if std > 1e-9:
        m3 = sum(p * ((s - mean) ** 3) for p, s in zip(probs, STARS)) / (std ** 3)
        m4 = sum(p * ((s - mean) ** 4) for p, s in zip(probs, STARS)) / (std ** 4)
        # Sarle's bimodality coefficient: BC = (skewness^2 + 1) / kurtosis
        bc = ((m3 ** 2) + 1.0) / m4 if m4 > 1e-9 else 0.0
    else:
        m3, m4, bc = 0.0, 0.0, 0.0

    # Proporcao de notas nos extremos: 0.5/1.0 (indices 0,1) e 5.0 (indice 9)
    low_ext = probs[0] + probs[1]
    high_ext = probs[9]
    extreme_ratio = probs[0] + probs[9]

    return {
        "ratingMeanFromHist": round(mean, 4),
        "ratingStdDev": round(std, 4),
        "ratingVariance": round(var, 4),
        "ratingSkewness": round(m3, 4),
        "ratingKurtosis": round(m4, 4),
        "bimodalityCoefficient": round(bc, 4),
        "extremeRatingsRatio": round(extreme_ratio, 4),
        "lowExtremeRatio": round(low_ext, 4),
        "highExtremeRatio": round(high_ext, 4),
    }


def kmeans_10d(vectors: list[list[float]], k: int = 4, max_iter: int = 200, n_init: int = 30, seed: int = 42) -> tuple[list[int], list[list[float]]]:
    """K-Means++ em Python puro sobre os vetores de 10 bins de porcentagem (reproduzindo Section 4.4 do WebMedia 2025)."""
    rng = random.Random(seed)
    n = len(vectors)
    dim = len(vectors[0])

    def sq_dist(a: list[float], b: list[float]) -> float:
        return sum((x - y) ** 2 for x, y in zip(a, b))

    best_inertia = float("inf")
    best_labels: list[int] = []
    best_centroids: list[list[float]] = []

    for _ in range(n_init):
        # K-Means++ initialization
        centroids = [list(vectors[rng.randrange(n)])]
        for _ in range(1, k):
            dists = [min(sq_dist(v, c) for c in centroids) for v in vectors]
            total_d = sum(dists)
            if total_d <= 0:
                centroids.append(list(vectors[rng.randrange(n)]))
                continue
            r = rng.uniform(0, total_d)
            cum = 0.0
            for idx, d in enumerate(dists):
                cum += d
                if cum >= r:
                    centroids.append(list(vectors[idx]))
                    break

        labels = [0] * n
        for _ in range(max_iter):
            new_labels = [
                min(range(k), key=lambda c_idx: sq_dist(v, centroids[c_idx]))
                for v in vectors
            ]
            if new_labels == labels:
                break
            labels = new_labels
            for c_idx in range(k):
                members = [vectors[i] for i in range(n) if labels[i] == c_idx]
                if members:
                    centroids[c_idx] = [
                        sum(m[d] for m in members) / len(members)
                        for d in range(dim)
                    ]

        inertia = sum(sq_dist(vectors[i], centroids[labels[i]]) for i in range(n))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = list(labels)
            best_centroids = [list(c) for c in centroids]

    return best_labels, best_centroids


def fit_webmedia_rating_profiles() -> dict[str, str]:
    """
    Ajusta o K-Means (k=4) nos 1.737 filmes originais de datasets/movies_info.json
    e nomeia cada cluster conforme a Figura 7 do artigo WebMedia 2025:
      - Polarizing: menor cluster (~3%), pico simultaneo em 5.0 (bin 9) e 0.5 (bin 0)
      - Highly-Rated: alta concentracao no topo (4.0 a 5.0)
      - Tepid/Balanced: maior concentracao nas notas baixas/medias (1.5 a 3.0)
      - Well-Distributed: pico em 3.5-4.0 (~42% do dataset)
    """
    with open(RAW_MOVIES_PATH, "r", encoding="utf-8") as f:
        raw_movies = json.load(f)["movies"]

    slugs = []
    vectors = []
    for slug, m in raw_movies.items():
        info = m.get("info", m)
        hist = info.get("starRatingsDistribution") or [0] * 10
        tot = sum(hist)
        vec = [c / tot for c in hist] if tot > 0 else [0.1] * 10
        slugs.append(slug)
        vectors.append(vec)

    labels, centroids = kmeans_10d(vectors, k=4)
    counts = Counter(labels)

    # Identifica cada cluster pelas propriedades dos centroides (Figura 7 do artigo):
    # 1. Polarizing: maior valor de bin[0] + bin[9] com bin[9] alto (e menor contagem, ~54 filmes)
    polarizing_idx = max(range(4), key=lambda idx: centroids[idx][0] * 2.5 + centroids[idx][9])
    remaining = [i for i in range(4) if i != polarizing_idx]

    # 2. Highly-Rated: maior media ponderada de estrelas entre os restantes
    def centroid_mean(c: list[float]) -> float:
        return sum(p * s for p, s in zip(c, STARS))

    highly_rated_idx = max(remaining, key=lambda idx: centroid_mean(centroids[idx]))
    remaining = [i for i in remaining if i != highly_rated_idx]

    # 3. Tepid/Balanced: menor media ponderada entre os 2 restantes
    tepid_idx = min(remaining, key=lambda idx: centroid_mean(centroids[idx]))
    well_dist_idx = [i for i in remaining if i != tepid_idx][0]

    cluster_name_map = {
        highly_rated_idx: "Highly-Rated",
        polarizing_idx: "Polarizing",
        tepid_idx: "Tepid/Balanced",
        well_dist_idx: "Well-Distributed",
    }

    print("=== K-Means (k=4) WebMedia 2025 nos 1.737 filmes brutos ===")
    for idx in range(4):
        name = cluster_name_map[idx]
        c = centroids[idx]
        print(
            f"  {name:18s}: n={counts[idx]:4d} | mean={centroid_mean(c):.2f} | 0.5*={c[0]:.3f} | 3.0*={c[5]:.3f} | 4.0*={c[7]:.3f} | 5.0*={c[9]:.3f}"
        )

    return {slug: cluster_name_map[lbl] for slug, lbl in zip(slugs, labels)}


def get_webmedia_macro_genres(genres: list[str]) -> tuple[str, list[str]]:
    """
    Mapeia os generos oficiais para os 3 Macro-Generos da Secao 4.3 do artigo WebMedia 2025:
      - Musical/Documentary: Documentary, Music
      - Historical/War: History, War
      - Narrative Fiction: Drama, Comedy, Romance, Action, Horror, Animation, Crime, Thriller, Fantasy, Family, Adventure, Mystery, Science Fiction, Western
    Retorna (primaryMacroGenre, list_of_macro_genres).
    """
    g_set = set(genres)
    macros = []
    if g_set & {"Documentary", "Music"}:
        macros.append("Musical/Documentary")
    if g_set & {"History", "War"}:
        macros.append("Historical/War")
    narrative_set = {
        "Drama", "Comedy", "Romance", "Action", "Horror", "Animation",
        "Crime", "Thriller", "Fantasy", "Family", "Adventure", "Mystery",
        "Science Fiction", "Western",
    }
    if g_set & narrative_set:
        macros.append("Narrative Fiction")
    if not macros:
        macros.append("TV Movie / Other")

    # Para categorizacao exclusiva (primaryMacroGenre), priorizamos os grupos especificos
    # identificados no artigo (Musical/Documentary -> Historical/War -> Narrative Fiction)
    primary = macros[0]
    return primary, macros


def main() -> None:
    profile_by_slug = fit_webmedia_rating_profiles()

    with open(CONSENSUS_THEMES_PATH, "r", encoding="utf-8") as f:
        consensus_data = json.load(f)["consensus_by_slug"]

    with open(ENRICHED_MOVIES_PATH, "r", encoding="utf-8") as f:
        enriched_root = json.load(f)
    movies = enriched_root["movies"]

    profile_counts_660 = Counter()
    macro_genre_counts_660 = Counter()

    for slug, m in movies.items():
        # 1. Macro-Temas LLM
        t_rec = consensus_data[slug]
        m["primaryMacroTheme"] = t_rec["consensus_primary_theme"]
        m["secondaryMacroThemes"] = t_rec["consensus_secondary_themes"]
        m["allMacroThemes"] = [t_rec["consensus_primary_theme"]] + t_rec["consensus_secondary_themes"]
        m["macroThemeExactModelMatch"] = t_rec["exact_primary_match"]
        m["macroThemesPerModel"] = t_rec["per_model"]

        # 2. Macro-Generos WebMedia 2025
        prim_mg, all_mg = get_webmedia_macro_genres(m.get("genres") or [])
        m["webmediaPrimaryMacroGenre"] = prim_mg
        m["webmediaMacroGenres"] = all_mg
        macro_genre_counts_660[prim_mg] += 1

        # 3. Metricas Matematicas de Polarizacao e Perfil K-Means WebMedia 2025
        hist = m.get("starRatingsDistribution") or [0] * 10
        h_metrics = compute_histogram_metrics(hist)
        m.update(h_metrics)
        m["ratingDelta"] = round(
            (m.get("letterboxdRatingAvg") or 0.0) - (m.get("trueRatingAvg") or 0.0), 4
        )
        prof = profile_by_slug.get(slug, "Well-Distributed")
        m["webmediaRatingProfile"] = prof
        profile_counts_660[prof] += 1

    with open(ENRICHED_MOVIES_PATH, "w", encoding="utf-8") as f:
        json.dump(enriched_root, f, indent=2, ensure_ascii=False)

    print("\n=== Distribuicao dos Perfis de Nota (WebMedia K-Means) nos 660 filmes ===")
    for k, v in profile_counts_660.most_common():
        print(f"  {k:18s}: {v:3d} filmes ({100*v/len(movies):.1f}%)")

    print("\n=== Distribuicao dos Macro-Generos (WebMedia) nos 660 filmes ===")
    for k, v in macro_genre_counts_660.most_common():
        print(f"  {k:22s}: {v:3d} filmes ({100*v/len(movies):.1f}%)")

    print(f"\nSucesso! Atualizado {ENRICHED_MOVIES_PATH} com {len(movies)} filmes consolidados.")


if __name__ == "__main__":
    main()
