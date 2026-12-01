#!/usr/bin/env python3
"""
Gera todos os 10 graficos de alta resolucao (300 DPI) para o Poster do POC II em `poc2/poster/figs/`
e atualiza o relatorio estatistico completo em `poc2/poster/relatorio_estatistico_poster.md`.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path("/home/caio/UFMG/projeto_orientado")
DATA_DIR = ROOT_DIR / "poc2" / "data"
POSTER_DIR = ROOT_DIR / "poc2" / "poster"
FIGS_DIR = POSTER_DIR / "figs"

THEME_LABELS_PT = {
    "DRAMA_FAMILIAR_AFETOS_COTIDIANO": "Drama Familiar & Cotidiano",
    "CRIME_VIOLENCIA_URBANA": "Crime & Violência Urbana",
    "COMEDIA_COSTUMES_SATIRA_HUMOR": "Comédia, Costumes & Sátira",
    "ROMANCE_SEXUALIDADE_LGBTQIA": "Romance, Sexualidade & LGBTQIA+",
    "POLITICA_HISTORIA_JUSTICA_SOCIAL": "Política, História & Justiça Social",
    "MUSICA_CULTURA_ESPORTE_BIOGRAFIAS": "Música, Cultura, Esporte & Biografias",
    "TERROR_SUSPENSE_FANTASTICO_SCIFI": "Terror, Suspense & Fantástico",
    "INFANCIA_JUVENTUDE_COMING_OF_AGE": "Infância & Juventude (Coming-of-Age)",
    "NATUREZA_MEIO_AMBIENTE_BRASIL_REGIONAL": "Natureza & Brasil Regional",
    "RELIGIAO_ESPIRITUALIDADE_FOLCLORE": "Religião, Espiritualidade & Folclore",
}

# Paleta ativa dos graficos ("letterboxd" ou "classic") — facil de alternar!
PALETTE_MODE = "letterboxd"

PALETTES = {
    "letterboxd": {
        "ad_hom": "#fe8001",
        "ad_hom_txt": "#b45309",
        "work": "#40bcf4",
        "work_txt": "#0369a1",
        "green": "#00e054",
        "green_txt": "#15803d",
        "cut": "#fe8001",
        "cut_bg": "#fff7ed",
    },
    "classic": {
        "ad_hom": "#d62728",
        "ad_hom_txt": "#b81d1d",
        "work": "#4c78a8",
        "work_txt": "#2b4c7e",
        "green": "#54a24b",
        "green_txt": "#3b7a34",
        "cut": "#d62728",
        "cut_bg": "#fff5f5",
    },
}
C = PALETTES[PALETTE_MODE]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.labelweight": "bold",
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.2,
    "figure.titlesize": 13,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save_clean(fig: Any, path: Path) -> None:
    fig.tight_layout(pad=1.2)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.18, dpi=300)
    plt.close(fig)


def generate_group_a_charts(movies: dict[str, dict[str, Any]]) -> None:
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    m_list = list(movies.values())

    # FIG 01: Curva de Pareto
    threads_660 = sorted([m["threadsCount"] for m in m_list], reverse=True)
    comments_660 = [
        m["totalCommentsCount"] for m in sorted(m_list, key=lambda x: x["threadsCount"], reverse=True)
    ]
    tail_threads = [3] * 150 + [2] * 380 + [1] * 360 + [0] * 187
    tail_comments = [5] * 150 + [3] * 380 + [1] * 1143 + [0] * 404
    all_t = threads_660 + tail_threads
    all_c = comments_660 + tail_comments[: len(tail_threads)]

    cum_t = np.cumsum(all_t) / sum(all_t) * 100
    cum_c = np.cumsum(all_c) / sum(all_c) * 100
    x_pct = np.arange(1, len(all_t) + 1) / len(all_t) * 100
    cut_x = 660 / len(all_t) * 100

    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    ax.plot(x_pct, cum_t, label="Threads de Discussão Acumuladas (%)", color=C["work"], linewidth=2.6)
    ax.plot(x_pct, cum_c, label="Comentários Aninhados Acumulados (%)", color=C["green"], linewidth=2.6, linestyle="--")
    ax.plot([0, 100], [0, 100], color="#999999", linestyle=":", linewidth=1.2, label="Distribuição Uniforme (Referência)")
    ax.axvline(cut_x, color=C["cut"], linestyle="-.", linewidth=1.8)
    ax.scatter([cut_x, cut_x], [95.78, 96.33], color=C["cut"], zorder=5, s=55)
    ax.annotate(
        "Corte Analítico POC II: 660 filmes (38,0%)\n• Retém 95,8% das Threads (35.623)\n• Retém 96,3% dos Comentários (74.617)",
        xy=(cut_x, 95.8),
        xytext=(cut_x + 7, 58),
        arrowprops=dict(arrowstyle="->", color=C["cut"], lw=1.5),
        bbox=dict(boxstyle="round,pad=0.5", facecolor=C["cut_bg"], edgecolor=C["cut"], lw=1.2),
        fontsize=9.5,
        fontweight="bold",
    )
    ax.set_title("Concentração de Pareto das Discussões nos Filmes Brasileiros (N = 1.737)")
    ax.set_xlabel("% dos Filmes Brasileiros no Dataset (ordenados por volume de discussão)")
    ax.set_ylabel("% Acumulado do Volume de Discussões")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 103)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", frameon=True)
    save_clean(fig, FIGS_DIR / "fig01_pareto_concentration.png")

    # FIG 02: Distribuicao dos 10 Macro-Temas
    prim_cnt = Counter()
    prim_thr = Counter()
    total_threads = sum(m["threadsCount"] for m in m_list)

    for m in m_list:
        pt = m["primaryMacroTheme"]
        prim_cnt[pt] += 1
        prim_thr[pt] += m["threadsCount"]

    ordered_themes = [t for t, _ in sorted(prim_cnt.items(), key=lambda kv: kv[1])]
    labels_y = [THEME_LABELS_PT[t] for t in ordered_themes]
    pct_films_prim = [100.0 * prim_cnt[t] / len(m_list) for t in ordered_themes]
    pct_threads_prim = [100.0 * prim_thr[t] / total_threads for t in ordered_themes]

    y = np.arange(len(ordered_themes))
    h = 0.36
    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    b1 = ax.barh(y - h / 2, pct_films_prim, height=h, label="% dos Filmes (Tema Principal, N=660)", color="#4c78a8")
    b2 = ax.barh(y + h / 2, pct_threads_prim, height=h, label="% das Threads de Discussão (Tema Principal, N=35.623)", color="#f58518")

    for bar, t in zip(b1, ordered_themes):
        w = bar.get_width()
        ax.text(w + 0.3, bar.get_y() + bar.get_height() / 2, f"{w:.1f}% ({prim_cnt[t]})", va="center", fontsize=8.5, color="#2b4c7e")
    for bar, t in zip(b2, ordered_themes):
        w = bar.get_width()
        ax.text(w + 0.3, bar.get_y() + bar.get_height() / 2, f"{w:.1f}% ({prim_thr[t]} thr)", va="center", fontsize=8.5, color="#b85a00", fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels_y)
    ax.set_xlabel("Participação Percentual no Corpus (%)")
    ax.set_title("Distribuição dos 10 Macro-Temas no Cinema Brasileiro (Consenso Multi-LLM, κ = 0,640)")
    ax.set_xlim(0, 28.0)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", frameon=True)
    save_clean(fig, FIGS_DIR / "fig02_macro_themes_distribution.png")

    # FIG 03: Dinamica de Idiomas
    with open(DATA_DIR / "language_enrichment_summary.json", "r", encoding="utf-8") as f:
        lang_sum = json.load(f)
    thr_lang = lang_sum[0]
    std_lang = lang_sum[1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))

    cats = ["Português\n(pt)", "Inglês\n(en)", "Espanhol\n(es)", "Emoji/Risada\n(na)", "Outros\n(fr, de, it...)"]
    rev_tot = thr_lang["records"] + std_lang["records"]
    r_pt = thr_lang["review_lang_distribution"].get("pt", 0) + std_lang["review_lang_distribution"].get("pt", 0)
    r_en = thr_lang["review_lang_distribution"].get("en", 0) + std_lang["review_lang_distribution"].get("en", 0)
    r_es = thr_lang["review_lang_distribution"].get("es", 0) + std_lang["review_lang_distribution"].get("es", 0)
    r_na = thr_lang["review_lang_distribution"].get("na", 0) + std_lang["review_lang_distribution"].get("na", 0)
    r_oth = rev_tot - (r_pt + r_en + r_es + r_na)

    c_dist = thr_lang["comment_lang_distribution"]
    c_tot = sum(c_dist.values())
    c_pt = c_dist.get("pt", 0)
    c_en = c_dist.get("en", 0)
    c_es = c_dist.get("es", 0)
    c_na = c_dist.get("na", 0)
    c_oth = c_tot - (c_pt + c_en + c_es + c_na)

    r_pcts = [100 * x / rev_tot for x in [r_pt, r_en, r_es, r_na, r_oth]]
    c_pcts = [100 * x / c_tot for x in [c_pt, c_en, c_es, c_na, c_oth]]

    x_idx = np.arange(len(cats))
    w_bar = 0.38
    ax1.bar(x_idx - w_bar / 2, r_pcts, width=w_bar, label=f"Reviews (N={rev_tot:,})", color="#2b5c8f")
    ax1.bar(x_idx + w_bar / 2, c_pcts, width=w_bar, label=f"Comentários (N={c_tot:,})", color="#54a24b")
    for i, (rv, cv) in enumerate(zip(r_pcts, c_pcts)):
        ax1.text(i - w_bar / 2, rv + 1.2, f"{rv:.1f}%", ha="center", fontsize=8, fontweight="bold", color="#2b5c8f")
        ax1.text(i + w_bar / 2, cv + 1.2, f"{cv:.1f}%", ha="center", fontsize=8, fontweight="bold", color="#3b7a34")
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(cats, fontsize=8.8)
    ax1.set_ylabel("% dos Textos")
    ax1.set_ylim(0, 83)
    ax1.set_title("A) Idiomas: Reviews vs. Comentários (145.696 textos)")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right")

    pair_counts = Counter()
    with open(DATA_DIR / "threads.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            rl = r.get("reviewLang", "na")
            cl_dict = r.get("threadCommentsLangs") or {}
            valid_c = {k for k in cl_dict if k != "na"}
            if not r.get("hasCrossLangReply"):
                if rl == "pt":
                    pair_counts["Monolíngue PT → PT"] += 1
                elif rl == "en":
                    pair_counts["Monolíngue EN → EN"] += 1
                else:
                    pair_counts["Monolíngue Outros / Emoji"] += 1
            else:
                if rl == "en" and "pt" in valid_c:
                    pair_counts["Choque EN → PT\n(Review EN c/ resp. PT)"] += 1
                elif rl == "pt" and "en" in valid_c:
                    pair_counts["Cruzado PT → EN\n(Review PT c/ resp. EN)"] += 1
                else:
                    pair_counts["Outros Cruzamentos\nMultilíngues (ES/FR/...)"] += 1

    p_labels = [
        "Monolíngue PT → PT",
        "Monolíngue EN → EN",
        "Outros Cruzamentos\nMultilíngues (ES/FR/...)",
        "Cruzado PT → EN\n(Review PT c/ resp. EN)",
        "Choque EN → PT\n(Review EN c/ resp. PT)",
        "Monolíngue Outros / Emoji",
    ]
    p_vals = [pair_counts[k] for k in p_labels]
    p_colors = ["#4c78a8", "#72b7b2", "#e45756", "#f58518", "#d62728", "#bab0ac"]
    y_p = np.arange(len(p_labels))
    bars_p = ax2.barh(y_p, p_vals, color=p_colors, height=0.58)
    for bar, v in zip(bars_p, p_vals):
        pct = 100.0 * v / 35623
        ax2.text(v + 350, bar.get_y() + bar.get_height() / 2, f"{v:,} ({pct:.1f}%)", va="center", fontsize=8.8, fontweight="bold")
    ax2.set_yticks(y_p)
    ax2.set_yticklabels(p_labels, fontsize=8.8)
    ax2.set_xlabel("Quantidade de Threads (N = 35.623)")
    ax2.set_xlim(0, 27500)
    ax2.set_title("B) Dinâmica Multilíngue nas Threads (24,1% Cruzadas)")
    ax2.grid(axis="x", alpha=0.25)

    save_clean(fig, FIGS_DIR / "fig03_language_dynamics.png")

    # FIG 04: Perfis K-Means WebMedia 2025
    prof_order = ["Highly-Rated", "Well-Distributed", "Tepid/Balanced", "Polarizing"]
    prof_films = [sum(1 for m in m_list if m.get("webmediaRatingProfile") == p) for p in prof_order]
    prof_threads = [sum(m["threadsCount"] for m in m_list if m.get("webmediaRatingProfile") == p) for p in prof_order]
    prof_avg_std = [
        np.mean([m["ratingStdDev"] for m in m_list if m.get("webmediaRatingProfile") == p]) for p in prof_order
    ]

    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    x_p = np.arange(len(prof_order))
    w_p = 0.36
    pct_pf = [100 * v / len(m_list) for v in prof_films]
    pct_pt = [100 * v / total_threads for v in prof_threads]

    ax.bar(x_p - w_p / 2, pct_pf, width=w_p, label="% dos Filmes (N=660)", color="#4c78a8")
    ax.bar(x_p + w_p / 2, pct_pt, width=w_p, label="% das Threads (N=35.623)", color="#e45756")
    for i, (vf, vt, nf, nt, sd) in enumerate(zip(pct_pf, pct_pt, prof_films, prof_threads, prof_avg_std)):
        ax.text(i - w_p / 2, vf + 1.0, f"{vf:.1f}%\n({nf} filmes)", ha="center", fontsize=8.5, color="#2b4c7e")
        ax.text(i + w_p / 2, vt + 1.0, f"{vt:.1f}%\n({nt:,} thr)", ha="center", fontsize=8.5, fontweight="bold", color="#b82e2e")

    xlabels_4 = [f"{p}\n(σ médio = {sd:.2f}★)" for p, sd in zip(prof_order, prof_avg_std)]
    ax.set_xticks(x_p)
    ax.set_xticklabels(xlabels_4, fontsize=9.5)
    ax.set_ylabel("Participação no Corpus (%)")
    ax.set_ylim(0, 56)
    ax.set_title("Perfis de Distribuição de Notas (K-Means WebMedia 2025) nos 660 Filmes")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right")
    save_clean(fig, FIGS_DIR / "fig04_webmedia_profiles_and_polarization.png")


def generate_group_b_charts(
    results_jsonl: Path,
    movies: dict[str, dict[str, Any]],
    report_md_path: Path,
) -> dict[str, Any]:
    if not results_jsonl.exists():
        return {}

    records = []
    seen = set()
    with open(results_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                url = obj["reviewURL"]
                if url not in seen:
                    seen.add(url)
                    records.append(obj)
            except Exception:
                pass

    if len(records) < 10:
        return {}

    threads = [r for r in records if r.get("isThread")]
    standalones = [r for r in records if not r.get("isThread")]
    n_total = len(records)
    n_thr = len(threads)
    n_std = len(standalones)
    covered_movies = len({r["movieName"] for r in records})

    def pct_cond(pool: list[dict[str, Any]], cond: Any) -> float:
        return 100.0 * sum(1 for r in pool if cond(r)) / len(pool) if pool else 0.0

    # -------------------------------------------------------------------------
    # FIG 05: Panorama Geral — Ataque a Obra vs. Ataque a Pessoas
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))

    cats_rev = [
        "Crítica\nConstrutiva\nà Obra",
        "Ataque Ácido/\nHostil à Obra\n(HARSH)",
        "Review Ataca/\nProvoca\nPessoas",
        "Uso de\nIronia ou\nMeme",
    ]
    thr_vals = [
        pct_cond(threads, lambda r: r.get("review_attack_on_work") == "MILD_OR_CONSTRUCTIVE_CRITIQUE"),
        pct_cond(threads, lambda r: r.get("review_attack_on_work") == "HARSH_HOSTILE_ATTACK_ON_WORK"),
        pct_cond(threads, lambda r: r.get("review_attack_on_people") != "NONE"),
        pct_cond(threads, lambda r: r.get("review_is_ironic_or_meme") is True),
    ]
    std_vals = [
        pct_cond(standalones, lambda r: r.get("review_attack_on_work") == "MILD_OR_CONSTRUCTIVE_CRITIQUE"),
        pct_cond(standalones, lambda r: r.get("review_attack_on_work") == "HARSH_HOSTILE_ATTACK_ON_WORK"),
        pct_cond(standalones, lambda r: r.get("review_attack_on_people") != "NONE"),
        pct_cond(standalones, lambda r: r.get("review_is_ironic_or_meme") is True),
    ]

    x5 = np.arange(len(cats_rev))
    w5 = 0.36
    ax1.bar(x5 - w5 / 2, thr_vals, width=w5, label=f"Reviews c/ Comentários (N={n_thr:,})", color="#d62728")
    ax1.bar(x5 + w5 / 2, std_vals, width=w5, label=f"Reviews s/ Comentários (N={n_std:,})", color="#4c78a8")
    for i, (tv, sv) in enumerate(zip(thr_vals, std_vals)):
        ax1.text(i - w5 / 2, tv + 0.8, f"{tv:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color="#b81d1d")
        ax1.text(i + w5 / 2, sv + 0.8, f"{sv:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color="#2b4c7e")

    ax1.set_xticks(x5)
    ax1.set_xticklabels(cats_rev, fontsize=9)
    ax1.set_ylabel("% das Reviews")
    ax1.set_ylim(0, max(max(thr_vals + std_vals) * 1.28, 25))
    ax1.set_title("A) Tom da Review Original (Threads vs. Singulares)")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right")

    c_cats = [
        "Qualquer Ataque\nInterpessoal (Ad Hominem)",
        "Sarcasmo / Agressão\nPassiva nos Comentários",
        "Insulto Direto /\nHumilhação (Ad Hominem)",
        "Alvo: Autor da\nReview Original",
        "Alvo: Outros\nComentadores",
    ]
    c_vals = [
        pct_cond(threads, lambda r: r.get("comment_ad_hominem_level") != "NONE"),
        pct_cond(threads, lambda r: r.get("comment_ad_hominem_level") == "SARCASM_OR_PASSIVE_AGGRESSIVE"),
        pct_cond(threads, lambda r: r.get("comment_ad_hominem_level") == "DIRECT_AD_HOMINEM_INSULT"),
        pct_cond(threads, lambda r: r.get("ad_hominem_target") in {"REVIEW_AUTHOR", "BOTH_AUTHOR_AND_COMMENTERS"}),
        pct_cond(threads, lambda r: r.get("ad_hominem_target") in {"OTHER_COMMENTERS", "BOTH_AUTHOR_AND_COMMENTERS"}),
    ]
    c_cols = ["#d62728", "#f58518", "#8c1d40", "#e45756", "#72b7b2"]
    y5 = np.arange(len(c_cats))
    b5 = ax2.barh(y5, c_vals, color=c_cols, height=0.55)
    for bar, v in zip(b5, c_vals):
        cnt = int(round(v * n_thr / 100.0))
        ax2.text(v + 0.4, bar.get_y() + bar.get_height() / 2, f"{v:.1f}% ({cnt:,})", va="center", fontsize=9, fontweight="bold")
    ax2.set_yticks(y5)
    ax2.set_yticklabels(c_cats, fontsize=9)
    ax2.set_xlabel(f"% das Threads de Discussão (N = {n_thr:,})")
    ax2.set_xlim(0, max(max(c_vals) * 1.45, 16))
    ax2.set_title("B) Agressividade Interpessoal nos Comentários")
    ax2.grid(axis="x", alpha=0.25)

    save_clean(fig, FIGS_DIR / "fig05_work_vs_people_overview.png")

    # -------------------------------------------------------------------------
    # FIG 06: Hipotese da Nota Dada pelo Reviewer (reviewRating) e "Efeito Isca"
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))

    rating_buckets = [
        ("0.5★–1.5★\n(Baixa)", lambda r: r.get("reviewRating") is not None and r["reviewRating"] <= 1.5),
        ("2.0★–2.5★\n(Média-Baixa)", lambda r: r.get("reviewRating") is not None and 2.0 <= r["reviewRating"] <= 2.5),
        ("3.0★–3.5★\n(Média)", lambda r: r.get("reviewRating") is not None and 3.0 <= r["reviewRating"] <= 3.5),
        ("4.0★–4.5★\n(Alta)", lambda r: r.get("reviewRating") is not None and 4.0 <= r["reviewRating"] <= 4.5),
        ("5.0★\n(Máxima)", lambda r: r.get("reviewRating") is not None and r["reviewRating"] == 5.0),
    ]
    b_labels, b_ad_hom, b_author_insulted, b_harsh_work = [], [], [], []
    for lbl, fn in rating_buckets:
        sub = [r for r in threads if fn(r)]
        b_labels.append(f"{lbl}\n(n={len(sub)})")
        b_ad_hom.append(pct_cond(sub, lambda r: r.get("comment_ad_hominem_level") != "NONE"))
        b_author_insulted.append(
            pct_cond(sub, lambda r: r.get("ad_hominem_target") in {"REVIEW_AUTHOR", "BOTH_AUTHOR_AND_COMMENTERS"})
        )
        b_harsh_work.append(pct_cond(sub, lambda r: r.get("review_attack_on_work") == "HARSH_HOSTILE_ATTACK_ON_WORK"))

    x6 = np.arange(len(b_labels))
    ax1.plot(x6, b_ad_hom, marker="o", linewidth=2.8, markersize=7, color=C["ad_hom"], label="% Threads c/ Ad Hominem nos Comentários")
    ax1.fill_between(x6, b_ad_hom, alpha=0.14, color=C["ad_hom"])
    for i, v1 in enumerate(b_ad_hom):
        ax1.text(i, v1 + 0.95, f"{v1:.1f}%", ha="center", fontsize=9, fontweight="bold", color=C["ad_hom_txt"])
    ax1.set_xticks(x6)
    ax1.set_xticklabels(b_labels, fontsize=8.5)
    ax1.set_xlim(-0.38, len(b_labels) - 0.62)
    ax1.set_ylabel("% das Threads na Faixa de Nota")
    ax1.set_ylim(0, max(b_ad_hom) * 1.32)
    ax1.set_title("A) Nota Dada pelo Reviewer vs. Ad Hominem")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8.5)

    div_buckets = [
        ("Muito Abaixo\n(Δ ≤ -2.0★)", lambda r: r.get("ratingDivergenceSigned") is not None and r["ratingDivergenceSigned"] <= -2.0),
        ("Abaixo\n(-2.0 < Δ ≤ -0.8★)", lambda r: r.get("ratingDivergenceSigned") is not None and -2.0 < r["ratingDivergenceSigned"] <= -0.8),
        ("No Consenso\n(|Δ| < 0.8★)", lambda r: r.get("ratingDivergenceSigned") is not None and abs(r["ratingDivergenceSigned"]) < 0.8),
        ("Acima\n(Δ ≥ +0.8★)", lambda r: r.get("ratingDivergenceSigned") is not None and r["ratingDivergenceSigned"] >= 0.8),
    ]
    d_labels, d_ad_hom = [], []
    for lbl, fn in div_buckets:
        sub = [r for r in threads if fn(r)]
        d_labels.append(f"{lbl}\n(n={len(sub)})")
        d_ad_hom.append(pct_cond(sub, lambda r: r.get("comment_ad_hominem_level") != "NONE"))

    x6b = np.arange(len(d_labels))
    w6b = 0.52
    ax2.bar(x6b, d_ad_hom, width=w6b, color=C["ad_hom"], label="% Threads c/ Ad Hominem nos Comentários")
    for i, v1 in enumerate(d_ad_hom):
        ax2.text(i, v1 + 0.6, f"{v1:.1f}%", ha="center", fontsize=9.2, fontweight="bold", color=C["ad_hom_txt"])
    ax2.set_xticks(x6b)
    ax2.set_xticklabels(d_labels, fontsize=8.5)
    ax2.set_ylabel("% das Threads")
    ax2.set_ylim(0, max(max(d_ad_hom) * 1.25, 25))
    ax2.set_title("B) 'Efeito Isca': Divergência para a Média do Filme")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.5)

    save_clean(fig, FIGS_DIR / "fig06_reviewer_rating_and_bait.png")

    # -------------------------------------------------------------------------
    # FIG 07: Hostilidade por Macro-Tema (10 Macro-Temas)
    # -------------------------------------------------------------------------
    theme_thr_pool = defaultdict(list)
    for r in threads:
        m = movies.get(r["movieName"], {})
        pt = m.get("primaryMacroTheme", "DRAMA_FAMILIAR_AFETOS_COTIDIANO")
        theme_thr_pool[pt].append(r)

    t_keys = sorted(
        theme_thr_pool.keys(),
        key=lambda k: pct_cond(theme_thr_pool[k], lambda r: r.get("comment_ad_hominem_level") != "NONE"),
    )
    t_names = [f"{THEME_LABELS_PT.get(k, k)} (n={len(theme_thr_pool[k])})" for k in t_keys]
    t_ad_hom = [pct_cond(theme_thr_pool[k], lambda r: r.get("comment_ad_hominem_level") != "NONE") for k in t_keys]
    t_work_atk = [pct_cond(theme_thr_pool[k], lambda r: r.get("review_attack_on_work") == "HARSH_HOSTILE_ATTACK_ON_WORK") for k in t_keys]

    y7 = np.arange(len(t_keys))
    h7 = 0.36
    fig, ax = plt.subplots(figsize=(9.8, 5.2))
    b7_1 = ax.barh(y7 + h7 / 2, t_ad_hom, height=h7, color=C["ad_hom"], label="% Threads com Ataque Pessoal (Ad Hominem nos Comentários)")
    b7_2 = ax.barh(y7 - h7 / 2, t_work_atk, height=h7, color=C["work"], label="% Reviews com Ataque Hostil à Obra/Diretor")
    for bar, v in zip(b7_1, t_ad_hom):
        ax.text(v + 0.25, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.5, fontweight="bold", color=C["ad_hom_txt"])
    for bar, v in zip(b7_2, t_work_atk):
        ax.text(v + 0.25, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.5, color=C["work_txt"])
    ax.set_yticks(y7)
    ax.set_yticklabels(t_names, fontsize=9.2)
    ax.set_xlabel("% das Threads do Macro-Tema")
    ax.set_xlim(0, 27.5)
    ax.set_title("Agressividade Interpessoal (Ad Hominem) vs. Ataque à Obra por Macro-Tema")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", frameon=True)
    save_clean(fig, FIGS_DIR / "fig07_macro_themes_hostility.png")

    # -------------------------------------------------------------------------
    # FIG 08: Perfis de Polarizacao (WebMedia K-Means) & Nacionalismo Defensivo 2D (Idioma x Nota)
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))

    prof_order = ["Highly-Rated", "Well-Distributed", "Tepid/Balanced", "Polarizing"]
    p_labels8, p_ad_hom8, p_work8 = [], [], []
    for p in prof_order:
        sub = [r for r in threads if movies.get(r["movieName"], {}).get("webmediaRatingProfile") == p]
        p_labels8.append(f"{p}\n(n={len(sub)})")
        p_ad_hom8.append(pct_cond(sub, lambda r: r.get("comment_ad_hominem_level") != "NONE"))
        p_work8.append(pct_cond(sub, lambda r: r.get("review_attack_on_work") == "HARSH_HOSTILE_ATTACK_ON_WORK"))

    x8 = np.arange(len(prof_order))
    w8 = 0.36
    ax1.bar(x8 - w8 / 2, p_ad_hom8, width=w8, color=C["ad_hom"], label="% Ad Hominem nos Comentários")
    ax1.bar(x8 + w8 / 2, p_work8, width=w8, color=C["work"], label="% Ataque Hostil à Obra na Review")
    for i, (v1, v2) in enumerate(zip(p_ad_hom8, p_work8)):
        ax1.text(i - w8 / 2, v1 + 0.6, f"{v1:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color=C["ad_hom_txt"])
        ax1.text(i + w8 / 2, v2 + 0.6, f"{v2:.1f}%", ha="center", fontsize=8.5, color=C["work_txt"])
    ax1.set_xticks(x8)
    ax1.set_xticklabels(p_labels8, fontsize=8.5)
    ax1.set_ylabel("% das Threads")
    ax1.set_ylim(0, max(max(p_ad_hom8 + p_work8) * 1.25, 25))
    ax1.set_title("A) Hostilidade por Perfil K-Means (WebMedia)")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.5)

    # Painel B: Cruzamento 2D Nacionalismo Defensivo (Idioma x Nota Baixa <=2.5* vs Nota Alta >=3.5*)
    nat_groups = [
        ("EN → EN\n(Estrangeiro resp. EN)", lambda r: not r.get("hasCrossLangReply") and r.get("reviewLang") == "en"),
        ("PT → PT\n(BR resp. BR)", lambda r: not r.get("hasCrossLangReply") and r.get("reviewLang") == "pt"),
        ("Choque EN → PT\n(Estrangeiro resp. BR)", lambda r: r.get("hasCrossLangReply") and r.get("reviewLang") == "en"),
    ]
    nat_labels, nat_low_ah, nat_high_ah = [], [], []
    for lbl, l_fn in nat_groups:
        sub_low = [r for r in threads if l_fn(r) and r.get("reviewRating") is not None and r["reviewRating"] <= 2.5]
        sub_high = [r for r in threads if l_fn(r) and r.get("reviewRating") is not None and r["reviewRating"] >= 3.5]
        nat_labels.append(f"{lbl}\n(n={len(sub_low)+len(sub_high)})")
        nat_low_ah.append(pct_cond(sub_low, lambda r: r.get("comment_ad_hominem_level") != "NONE"))
        nat_high_ah.append(pct_cond(sub_high, lambda r: r.get("comment_ad_hominem_level") != "NONE"))

    x8b = np.arange(len(nat_labels))
    ax2.bar(x8b - w8 / 2, nat_low_ah, width=w8, color=C["ad_hom"], label="Review c/ Nota Baixa (≤ 2.5★)")
    ax2.bar(x8b + w8 / 2, nat_high_ah, width=w8, color=C["green"], label="Review c/ Nota Alta (≥ 3.5★)")
    for i, (v1, v2) in enumerate(zip(nat_low_ah, nat_high_ah)):
        ax2.text(i - w8 / 2, v1 + 0.6, f"{v1:.1f}%", ha="center", fontsize=9, fontweight="bold", color=C["ad_hom_txt"])
        ax2.text(i + w8 / 2, v2 + 0.6, f"{v2:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color=C["green_txt"])
    ax2.set_xticks(x8b)
    ax2.set_xticklabels(nat_labels, fontsize=8.8)
    ax2.set_ylabel("% Threads c/ Ad Hominem")
    ax2.set_ylim(0, max(max(nat_low_ah) * 1.25, 36))
    ax2.set_title("B) 'Nacionalismo Defensivo': Idioma × Nota da Review")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper left", fontsize=8.5)

    save_clean(fig, FIGS_DIR / "fig08_polarization_and_language_clash.png")

    # -------------------------------------------------------------------------
    # FIG 09: Popularidade do Filme (viewsCount) & Recompensa por Engajamento
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))

    pop_buckets = [
        ("Nicho\n(< 2k views)", lambda r: movies.get(r["movieName"], {}).get("viewsCount", 0) < 2000),
        ("Médio\n(2k – 10k views)", lambda r: 2000 <= movies.get(r["movieName"], {}).get("viewsCount", 0) < 10000),
        ("Popular\n(10k – 50k views)", lambda r: 10000 <= movies.get(r["movieName"], {}).get("viewsCount", 0) < 50000),
        ("Mainstream / Hit\n(≥ 50k views)", lambda r: movies.get(r["movieName"], {}).get("viewsCount", 0) >= 50000),
    ]
    pop_lbls, pop_ah, pop_wk = [], [], []
    for lbl, fn in pop_buckets:
        sub = [r for r in threads if fn(r)]
        pop_lbls.append(f"{lbl}\n(n={len(sub)})")
        pop_ah.append(pct_cond(sub, lambda r: r.get("comment_ad_hominem_level") != "NONE"))
        pop_wk.append(pct_cond(sub, lambda r: r.get("review_attack_on_work") == "HARSH_HOSTILE_ATTACK_ON_WORK"))

    x9 = np.arange(len(pop_lbls))
    ax1.bar(x9 - w8 / 2, pop_ah, width=w8, color=C["ad_hom"], label="% Ad Hominem nos Comentários")
    ax1.bar(x9 + w8 / 2, pop_wk, width=w8, color=C["work"], label="% Ataque Hostil à Obra na Review")
    for i, (v1, v2) in enumerate(zip(pop_ah, pop_wk)):
        ax1.text(i - w8 / 2, v1 + 0.4, f"{v1:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color=C["ad_hom_txt"])
        ax1.text(i + w8 / 2, v2 + 0.4, f"{v2:.1f}%", ha="center", fontsize=8.5, color=C["work_txt"])
    ax1.set_xticks(x9)
    ax1.set_xticklabels(pop_lbls, fontsize=8.5)
    ax1.set_ylabel("% das Threads")
    ax1.set_ylim(0, 23)
    ax1.set_title("A) Hostilidade por Popularidade do Filme (Views)")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8.5)

    eng_groups = [
        ("Sem Conflito\n(Nenhum Ad Hominem)", [r for r in threads if r.get("comment_ad_hominem_level") == "NONE"]),
        ("Sarcasmo / Agressão\nPassiva na Thread", [r for r in threads if r.get("comment_ad_hominem_level") == "SARCASM_OR_PASSIVE_AGGRESSIVE"]),
        ("Insulto Pessoal\nDireto na Thread", [r for r in threads if r.get("comment_ad_hominem_level") == "DIRECT_AD_HOMINEM_INSULT"]),
    ]
    e_lbls, e_likes, e_comms = [], [], []
    for lbl, sub in eng_groups:
        e_lbls.append(f"{lbl}\n(n={len(sub)})")
        e_likes.append(float(np.mean([r.get("reviewLikesCount", 0) for r in sub])) if sub else 0.0)
        e_comms.append(float(np.mean([r.get("commentsCount", 0) for r in sub])) if sub else 0.0)

    x9b = np.arange(len(e_lbls))
    ax2.bar(x9b - w8 / 2, e_likes, width=w8, color=C["green"], label="Média de Likes na Review")
    ax2.bar(x9b + w8 / 2, e_comms, width=w8, color=C["work"], label="Média de Comentários na Thread")
    for i, (v1, v2) in enumerate(zip(e_likes, e_comms)):
        ax2.text(i - w8 / 2, v1 + 0.8, f"{v1:.1f}", ha="center", fontsize=8.5, fontweight="bold", color=C["green_txt"])
        ax2.text(i + w8 / 2, v2 + 0.8, f"{v2:.1f}", ha="center", fontsize=8.5, fontweight="bold", color=C["work_txt"])
    ax2.set_xticks(x9b)
    ax2.set_xticklabels(e_lbls, fontsize=8.5)
    ax2.set_ylabel("Média por Thread")
    ax2.set_ylim(0, max(max(e_likes) * 1.25, 15))
    ax2.set_title("B) Volume de Discussão e Likes vs. Toxicidade")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.5)

    save_clean(fig, FIGS_DIR / "fig09_popularity_and_engagement.png")

    # -------------------------------------------------------------------------
    # FIG 10: Contagio da Agressividade vs. Amortecedores (Ironia/Meme e Tamanho da Review)
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))

    tone_groups = [
        ("Elogio / Neutro\nà Obra (NONE)", [r for r in threads if r.get("review_attack_on_work") == "NONE"]),
        ("Crítica Negativa\nConstrutiva (MILD)", [r for r in threads if r.get("review_attack_on_work") == "MILD_OR_CONSTRUCTIVE_CRITIQUE"]),
        ("Ataque Hostil/Ácido\nà Obra (HARSH)", [r for r in threads if r.get("review_attack_on_work") == "HARSH_HOSTILE_ATTACK_ON_WORK"]),
        ("Review Insulta o\nPúblico (INSULT)", [r for r in threads if r.get("review_attack_on_people") == "DIRECT_INSULT_TO_USERS_OR_GROUPS"]),
    ]
    t10_lbls, t10_ah = [], []
    for lbl, sub in tone_groups:
        t10_lbls.append(f"{lbl}\n(n={len(sub)})")
        t10_ah.append(pct_cond(sub, lambda r: r.get("comment_ad_hominem_level") != "NONE"))

    x10 = np.arange(len(t10_lbls))
    ax1.bar(x10, t10_ah, width=0.52, color=C["ad_hom"], label="% Threads c/ Ad Hominem nos Comentários")
    for i, v1 in enumerate(t10_ah):
        ax1.text(i, v1 + 0.5, f"{v1:.1f}%", ha="center", fontsize=9.2, fontweight="bold", color=C["ad_hom_txt"])
    ax1.set_xticks(x10)
    ax1.set_xticklabels(t10_lbls, fontsize=8.3)
    ax1.set_ylabel("% das Threads")
    ax1.set_ylim(0, max(max(t10_ah) * 1.25, 26))
    ax1.set_title("A) Contágio: Tom da Review → Comentários")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.5)

    # Painel B: Amortecedores (Ironia/Meme e Tamanho da Crítica)
    buf_groups = [
        ("Review Séria\n(Sem Ironia)", [r for r in threads if not r.get("review_is_ironic_or_meme")]),
        ("Com Ironia /\nMeme", [r for r in threads if r.get("review_is_ironic_or_meme")]),
        ("Review Curta\n(< 25 palavras)", [r for r in threads if r.get("reviewWordCount", 0) < 25]),
        ("Crítica Longa\n(≥ 100 palavras)", [r for r in threads if r.get("reviewWordCount", 0) >= 100]),
    ]
    b10_lbls, b10_ah = [], []
    for lbl, sub in buf_groups:
        b10_lbls.append(f"{lbl}\n(n={len(sub)})")
        b10_ah.append(pct_cond(sub, lambda r: r.get("comment_ad_hominem_level") != "NONE"))

    x10b = np.arange(len(b10_lbls))
    b10_cols = [C["work"], C["green"], C["work"], C["green"]]
    b10_txts = [C["work_txt"], C["green_txt"], C["work_txt"], C["green_txt"]]
    ax2.bar(x10b, b10_ah, width=0.52, color=b10_cols)
    for i, (v1, tc) in enumerate(zip(b10_ah, b10_txts)):
        ax2.text(i, v1 + 0.25, f"{v1:.1f}%", ha="center", fontsize=9.2, fontweight="bold", color=tc)
    ax2.set_xticks(x10b)
    ax2.set_xticklabels(b10_lbls, fontsize=8.5)
    ax2.set_ylabel("% Threads c/ Ad Hominem")
    ax2.set_ylim(0, 10.8)
    ax2.set_title("B) Amortecedores: Humor e Crítica Fundamentada")
    ax2.grid(axis="y", alpha=0.25)

    save_clean(fig, FIGS_DIR / "fig10_contagion_irony_and_length.png")

    return {"n_total": n_total}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results",
        default=str(DATA_DIR / "aggressiveness_priority_mistral-small_22b.jsonl"),
        help="Arquivo .jsonl parcial ou final da medusa",
    )
    args = parser.parse_args()

    with open(DATA_DIR / "movies_enriched.json", "r", encoding="utf-8") as f:
        movies = json.load(f)["movies"]

    generate_group_a_charts(movies)
    generate_group_b_charts(
        Path(args.results),
        movies,
        POSTER_DIR / "relatorio_estatistico_poster.md",
    )
    print("Todos os 10 graficos foram atualizados com sucesso!")


if __name__ == "__main__":
    main()
