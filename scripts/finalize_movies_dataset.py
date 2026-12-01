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
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import entropy, kurtosis, skew

POC2_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = POC2_DIR.parent
RAW_MOVIES_PATH = ROOT_DIR / "datasets" / "movies_info.json"
ENRICHED_MOVIES_PATH = POC2_DIR / "data" / "movies_enriched.json"
CONSENSUS_THEMES_PATH = POC2_DIR / "data" / "themes_660" / "themes_660_consensus_report.json"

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


def fit_webmedia_rating_profiles() -> dict[str, str]:
    """
    Reproduz bit-a-bit o pipeline K-Means (k=4) da Seção 4.4 do artigo WebMedia'2025
    sobre os 1.737 filmes originais de datasets/movies_info.json:
      1) Frequências normalizadas em 10 bins (0,5 a 5,0★)
      2) 6 features agregadas: mean_star, entropy, skew, kurtosis, high_prop (>=4★), low_prop (<=1,5★)
      3) Padronização (z-score) + projeção PCA 2D via SVD
      4) K-Means++ (k=4, tol=1e-4 * mean(var)) reproduzindo exatamente os 4 perfis:
         - Highly-Rated (n=405)
         - Tepid/Balanced (n=534)
         - Polarizing (n=54)
         - Well-Distributed (n=744)
    """
    with open(RAW_MOVIES_PATH, "r", encoding="utf-8") as f:
        raw_movies = json.load(f)["movies"]

    slugs: list[str] = []
    stars_list: list[list[int]] = []
    for slug, m in raw_movies.items():
        info = m.get("info", m)
        hist = info.get("starRatingsDistribution") or [0] * 10
        if sum(hist) > 0:
            slugs.append(slug)
            stars_list.append(hist)

    stars = np.array(stars_list, dtype=float)
    freqs = stars / stars.sum(axis=1, keepdims=True)
    bins = np.arange(0.5, 5.1, 0.5)

    feat = np.column_stack([
        (freqs * bins).sum(axis=1),
        entropy(freqs, axis=1),
        skew(freqs, axis=1),
        kurtosis(freqs, axis=1),
        freqs[:, 7:].sum(axis=1),
        freqs[:, :3].sum(axis=1),
    ])
    X_scaled = (feat - feat.mean(axis=0)) / feat.std(axis=0)
    U, S, _ = np.linalg.svd(X_scaled, full_matrices=False)
    X_pca = U[:, :2] * S[:2]

    rng = np.random.RandomState(233)
    idx0 = rng.randint(len(X_pca))
    cents = [X_pca[idx0]]
    for _ in range(3):
        d2 = np.min([np.sum((X_pca - c) ** 2, axis=1) for c in cents], axis=0)
        cents.append(X_pca[rng.choice(len(X_pca), p=d2 / d2.sum())])
    cents_arr = np.array(cents)

    tol = 1e-4 * float(np.mean(np.var(X_pca, axis=0)))
    for _ in range(300):
        d2 = np.sum((X_pca[:, None, :] - cents_arr[None, :, :]) ** 2, axis=2)
        lbl = np.argmin(d2, axis=1)
        new_c = np.array([X_pca[lbl == k].mean(axis=0) for k in range(4)])
        if float(np.sum((new_c - cents_arr) ** 2)) <= tol:
            cents_arr = new_c
            break
        cents_arr = new_c

    d2 = np.sum((X_pca[:, None, :] - cents_arr[None, :, :]) ** 2, axis=2)
    labels = np.argmin(d2, axis=1)
    counts = Counter(int(x) for x in labels)

    assert sorted(counts.values()) == [54, 405, 534, 744], (
        f"Clusters divergentes do WebMedia'2025: {sorted(counts.values())}"
    )

    cluster_means = {
        k: float((freqs[labels == k].mean(axis=0) * bins).sum()) for k in range(4)
    }
    polarizing_idx = min(range(4), key=lambda k: counts[k])
    remaining = [k for k in range(4) if k != polarizing_idx]
    highly_rated_idx = max(remaining, key=lambda k: cluster_means[k])
    remaining = [k for k in remaining if k != highly_rated_idx]
    tepid_idx = min(remaining, key=lambda k: cluster_means[k])
    well_dist_idx = [k for k in remaining if k != tepid_idx][0]

    cluster_name_map = {
        highly_rated_idx: "Highly-Rated",
        polarizing_idx: "Polarizing",
        tepid_idx: "Tepid/Balanced",
        well_dist_idx: "Well-Distributed",
    }

    print("=== K-Means (k=4) WebMedia'2025 Exato nos 1.737 filmes brutos ===")
    for idx in range(4):
        name = cluster_name_map[idx]
        ms = freqs[labels == idx].mean(axis=0)
        print(
            f"  {name:18s}: n={counts[idx]:4d} | mean={cluster_means[idx]:.4f} | "
            f"0.5*={ms[0]:.3f} | 3.0*={ms[5]:.3f} | 4.0*={ms[7]:.3f} | 5.0*={ms[9]:.3f}"
        )

    return {slug: cluster_name_map[int(lbl)] for slug, lbl in zip(slugs, labels)}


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
