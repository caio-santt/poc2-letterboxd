#!/usr/bin/env python3
"""
Consolida estatísticas inferenciais completas (χ², Mann-Whitney U, Spearman,
Regressão Logística Multivariada, Perfil de Usuários / 'Haters Seriais',
Concordância do Piloto Multi-Modelo e Comparação Corpus Completo vs. Recorte do Pôster)
sobre os dados classificados do POC II, salvando um sumário agregado sem PII em
`poc2/data/report_stats_summary.json` e gerando as figuras em 300 DPI para o relatório
LaTeX em `poc2/relatorio/figs/`.
"""

from __future__ import annotations

import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, stats

ROOT_DIR = Path("/home/caio/UFMG/projeto_orientado")
POC2_DIR = ROOT_DIR / "poc2"
DATA_DIR = POC2_DIR / "data"
POSTER_FIGS_DIR = POC2_DIR / "poster" / "figs"
REPORT_DIR = POC2_DIR / "relatorio"
REPORT_FIGS_DIR = REPORT_DIR / "figs"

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

C = {
    "ad_hom": "#e66101",
    "ad_hom_txt": "#9a3412",
    "work": "#2b83ba",
    "work_txt": "#0369a1",
    "green": "#1b9e77",
    "green_txt": "#065f46",
    "gray": "#64748b",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.labelweight": "bold",
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "legend.fontsize": 9.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_jsonl_dedup(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            url = obj.get("reviewURL")
            if url and url not in seen:
                seen.add(url)
                records.append(obj)
    return records


def pct(num: int, den: int) -> float:
    return round(100.0 * num / den, 2) if den else 0.0


def chi2_2xk(counts_pos: list[int], counts_tot: list[int]) -> dict[str, Any]:
    table = np.array([[p, t - p] for p, t in zip(counts_pos, counts_tot)], dtype=float)
    chi2, p_val, dof, _ = stats.chi2_contingency(table)
    n = table.sum()
    cramers_v = math.sqrt(chi2 / (n * (min(table.shape) - 1))) if n > 0 else 0.0
    return {
        "chi2": round(float(chi2), 2),
        "dof": int(dof),
        "p_value": float(p_val),
        "cramers_v": round(float(cramers_v), 4),
        "n": int(n),
    }


def odds_ratio_ci(a_pos: int, a_tot: int, b_pos: int, b_tot: int) -> dict[str, Any]:
    """Odds Ratio de A relativo a B (referência), com IC 95% de Woolf."""
    a_neg = a_tot - a_pos
    b_neg = b_tot - b_pos
    # Haldane-Anscombe correction apenas se alguma célula for 0
    if min(a_pos, a_neg, b_pos, b_neg) == 0:
        a_pos_c, a_neg_c, b_pos_c, b_neg_c = a_pos + 0.5, a_neg + 0.5, b_pos + 0.5, b_neg + 0.5
    else:
        a_pos_c, a_neg_c, b_pos_c, b_neg_c = a_pos, a_neg, b_pos, b_neg
    or_val = (a_pos_c * b_neg_c) / (a_neg_c * b_pos_c)
    se = math.sqrt(1 / a_pos_c + 1 / a_neg_c + 1 / b_pos_c + 1 / b_neg_c)
    ci_low = math.exp(math.log(or_val) - 1.96 * se)
    ci_high = math.exp(math.log(or_val) + 1.96 * se)
    rr = (a_pos / a_tot) / (b_pos / b_tot) if (a_tot and b_tot and b_pos) else 0.0
    return {
        "or": round(float(or_val), 3),
        "ci95": [round(float(ci_low), 3), round(float(ci_high), 3)],
        "rr": round(float(rr), 3),
    }


def cohen_kappa(y1: list[Any], y2: list[Any]) -> float:
    n = len(y1)
    if n == 0:
        return 0.0
    labels = sorted(set(y1) | set(y2))
    po = sum(1 for a, b in zip(y1, y2) if a == b) / n
    c1 = Counter(y1)
    c2 = Counter(y2)
    pe = sum((c1[l] / n) * (c2[l] / n) for l in labels)
    if pe == 1.0:
        return 1.0
    return round((po - pe) / (1.0 - pe), 4)


def gini_coefficient(values: list[int]) -> float:
    arr = np.sort(np.array(values, dtype=float))
    if len(arr) == 0 or arr.sum() == 0:
        return 0.0
    n = len(arr)
    idx = np.arange(1, n + 1)
    return round(float((2.0 * np.sum(idx * arr)) / (n * np.sum(arr)) - (n + 1) / n), 4)


def fit_logistic_regression(X: np.ndarray, y: np.ndarray, feature_names: list[str]) -> dict[str, Any]:
    """Ajusta regressão logística MLE com regularização L2 mínima para estabilidade numérica."""
    n, k = X.shape
    X_design = np.column_stack([np.ones(n), X])
    names = ["Intercept"] + feature_names
    reg = 1e-6

    def neg_log_lik(beta: np.ndarray) -> float:
        z = np.clip(X_design @ beta, -35.0, 35.0)
        ll = np.sum(y * z - np.logaddexp(0.0, z))
        pen = 0.5 * reg * np.sum(beta[1:] ** 2)
        return float(-ll + pen)

    def grad(beta: np.ndarray) -> np.ndarray:
        z = np.clip(X_design @ beta, -35.0, 35.0)
        p = 1.0 / (1.0 + np.exp(-z))
        g = X_design.T @ (p - y)
        g[1:] += reg * beta[1:]
        return g

    def hess(beta: np.ndarray) -> np.ndarray:
        z = np.clip(X_design @ beta, -35.0, 35.0)
        p = 1.0 / (1.0 + np.exp(-z))
        w = p * (1.0 - p)
        H = (X_design.T * w) @ X_design
        H[1:, 1:] += reg * np.eye(k)
        return H

    res = optimize.minimize(
        neg_log_lik,
        np.zeros(k + 1),
        method="Newton-CG",
        jac=grad,
        hess=hess,
        options={"xtol": 1e-8, "maxiter": 200},
    )
    beta = res.x
    H = hess(beta)
    cov = np.linalg.inv(H)
    se = np.sqrt(np.diag(cov))
    z_vals = beta / se
    p_vals = 2.0 * (1.0 - stats.norm.cdf(np.abs(z_vals)))

    z_pred = np.clip(X_design @ beta, -35.0, 35.0)
    p_pred = 1.0 / (1.0 + np.exp(-z_pred))
    ll_model = float(np.sum(y * z_pred - np.logaddexp(0.0, z_pred)))
    p_bar = float(np.mean(y))
    ll_null = float(n * (p_bar * math.log(p_bar) + (1 - p_bar) * math.log(1 - p_bar)))
    mcfadden_r2 = 1.0 - (ll_model / ll_null)

    # AUC-ROC via rank (Mann-Whitney U equivalence)
    pos_scores = p_pred[y == 1]
    neg_scores = p_pred[y == 0]
    u_stat, _ = stats.mannwhitneyu(pos_scores, neg_scores, alternative="greater")
    auc = float(u_stat / (len(pos_scores) * len(neg_scores)))

    coefs = []
    for name, b, s, z, pv in zip(names, beta, se, z_vals, p_vals):
        or_val = math.exp(b)
        ci_l = math.exp(b - 1.96 * s)
        ci_h = math.exp(b + 1.96 * s)
        coefs.append({
            "feature": name,
            "beta": round(float(b), 4),
            "se": round(float(s), 4),
            "z": round(float(z), 2),
            "p_value": float(pv),
            "odds_ratio": round(float(or_val), 3),
            "ci95": [round(float(ci_l), 3), round(float(ci_h), 3)],
        })

    return {
        "converged": bool(res.success),
        "n": int(n),
        "events": int(y.sum()),
        "event_rate_pct": pct(int(y.sum()), int(n)),
        "mcfadden_r2": round(float(mcfadden_r2), 4),
        "auc_roc": round(float(auc), 4),
        "coefficients": coefs,
    }


def save_clean(fig: Any, path: Path) -> None:
    fig.tight_layout(pad=1.15)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.14, dpi=300)
    plt.close(fig)


def is_ad_hom(r: dict[str, Any]) -> bool:
    return r.get("comment_ad_hominem_level") not in (None, "NONE")


def is_direct_ad_hom(r: dict[str, Any]) -> bool:
    return r.get("comment_ad_hominem_level") == "DIRECT_AD_HOMINEM_INSULT"


def is_harsh_work(r: dict[str, Any]) -> bool:
    return r.get("review_attack_on_work") == "HARSH_HOSTILE_ATTACK_ON_WORK"


def is_mild_work(r: dict[str, Any]) -> bool:
    return r.get("review_attack_on_work") == "MILD_OR_CONSTRUCTIVE_CRITIQUE"


def compute_all_stats() -> dict[str, Any]:
    with open(DATA_DIR / "movies_enriched.json", "r", encoding="utf-8") as f:
        movies: dict[str, dict[str, Any]] = json.load(f)["movies"]

    records = load_jsonl_dedup(DATA_DIR / "aggressiveness_priority_mistral-small_22b.jsonl")
    poster_records = load_jsonl_dedup(DATA_DIR / "aggressiveness_poster_snapshot_20768.jsonl")

    # Indexar threads.jsonl para obter idiomas exatos dos comentários (ex.: confirmar resposta em PT) e usernames (anonimizados!)
    thread_meta: dict[str, dict[str, Any]] = {}
    with open(DATA_DIR / "threads.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            t = json.loads(line)
            thread_meta[t["reviewURL"]] = {
                "user": t.get("user"),
                "threadCommentsLangs": t.get("threadCommentsLangs") or {},
                "comments": t.get("comments") or [],
            }

    threads = [r for r in records if r.get("isThread")]
    standalones = [r for r in records if not r.get("isThread")]
    threads_ge2 = [r for r in threads if (r.get("commentsCount") or 0) >= 2]
    threads_eq1 = [r for r in threads if (r.get("commentsCount") or 0) == 1]

    poster_threads = [r for r in poster_records if r.get("isThread")]

    # Enriquecer em memória com threadCommentsLangs
    for r in threads:
        tm = thread_meta.get(r["reviewURL"], {})
        r["_c_langs"] = {k for k in (tm.get("threadCommentsLangs") or {}) if k != "na"}

    out: dict[str, Any] = {}

    # 1. Composição do corpus
    wave_counts = Counter(r.get("priority_wave", "UNKNOWN") for r in records)
    total_comments_covered = sum(int(r.get("commentsCount") or 0) for r in threads)
    out["corpus_composition"] = {
        "total_target_records": 71079,
        "total_classified": len(records),
        "coverage_pct": pct(len(records), 71079),
        "missing_records": 71079 - len(records),
        "movies_covered": len({r["movieName"] for r in records}),
        "threads_classified": len(threads),
        "threads_target": 35623,
        "threads_coverage_pct": pct(len(threads), 35623),
        "threads_ge2_comments": len(threads_ge2),
        "threads_eq1_comment": len(threads_eq1),
        "comments_covered": total_comments_covered,
        "comments_target": 74617,
        "comments_coverage_pct": pct(total_comments_covered, 74617),
        "standalones_classified": len(standalones),
        "standalones_target": 35456,
        "standalones_coverage_pct": pct(len(standalones), 35456),
        "wave_counts": dict(wave_counts),
        "poster_snapshot_comparison": {
            "poster_total": len(poster_records),
            "poster_threads": len(poster_threads),
            "poster_ad_hom_pct": pct(sum(1 for r in poster_threads if is_ad_hom(r)), len(poster_threads)),
            "full_threads_ge2_ad_hom_pct": pct(sum(1 for r in threads_ge2 if is_ad_hom(r)), len(threads_ge2)),
            "full_threads_eq1_ad_hom_pct": pct(sum(1 for r in threads_eq1 if is_ad_hom(r)), len(threads_eq1)),
            "full_threads_all_ad_hom_pct": pct(sum(1 for r in threads if is_ad_hom(r)), len(threads)),
        },
    }

    # 2. Panorama Geral (Threads vs Singulares + Detalhamento dos Comentários)
    def summarize_review_tone(pool: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(pool)
        mild = sum(1 for r in pool if is_mild_work(r))
        harsh = sum(1 for r in pool if is_harsh_work(r))
        any_crit = mild + harsh
        ppl_prov = sum(1 for r in pool if r.get("review_attack_on_people") == "PROVOCATION_OR_SARCASM_TO_AUDIENCE")
        ppl_ins = sum(1 for r in pool if r.get("review_attack_on_people") == "DIRECT_INSULT_TO_USERS_OR_GROUPS")
        ironic = sum(1 for r in pool if r.get("review_is_ironic_or_meme") is True)
        return {
            "n": n,
            "mild_work": {"n": mild, "pct": pct(mild, n)},
            "harsh_work": {"n": harsh, "pct": pct(harsh, n)},
            "any_work_critique": {"n": any_crit, "pct": pct(any_crit, n)},
            "people_provocation": {"n": ppl_prov, "pct": pct(ppl_prov, n)},
            "people_insult": {"n": ppl_ins, "pct": pct(ppl_ins, n)},
            "people_any": {"n": ppl_prov + ppl_ins, "pct": pct(ppl_prov + ppl_ins, n)},
            "ironic_or_meme": {"n": ironic, "pct": pct(ironic, n)},
        }

    thr_tone = summarize_review_tone(threads)
    std_tone = summarize_review_tone(standalones)
    thr_ad_any = sum(1 for r in threads if is_ad_hom(r))
    thr_ad_sarc = sum(1 for r in threads if r.get("comment_ad_hominem_level") == "SARCASM_OR_PASSIVE_AGGRESSIVE")
    thr_ad_dir = sum(1 for r in threads if is_direct_ad_hom(r))
    thr_tgt_auth = sum(1 for r in threads if r.get("ad_hominem_target") in {"REVIEW_AUTHOR", "BOTH_AUTHOR_AND_COMMENTERS"})
    thr_tgt_oth = sum(1 for r in threads if r.get("ad_hominem_target") in {"OTHER_COMMENTERS", "BOTH_AUTHOR_AND_COMMENTERS"})
    thr_tgt_both = sum(1 for r in threads if r.get("ad_hominem_target") == "BOTH_AUTHOR_AND_COMMENTERS")
    dyn_counts = Counter(r.get("thread_dynamics") for r in threads)
    total_hostile_comments_est = sum(int(r.get("hostile_comments_count") or 0) for r in threads)

    out["overview"] = {
        "threads_review_tone": thr_tone,
        "standalones_review_tone": std_tone,
        "tests_threads_vs_standalones": {
            "harsh_work": {
                **chi2_2xk([thr_tone["harsh_work"]["n"], std_tone["harsh_work"]["n"]], [len(threads), len(standalones)]),
                **odds_ratio_ci(thr_tone["harsh_work"]["n"], len(threads), std_tone["harsh_work"]["n"], len(standalones)),
            },
            "ironic_or_meme": {
                **chi2_2xk([thr_tone["ironic_or_meme"]["n"], std_tone["ironic_or_meme"]["n"]], [len(threads), len(standalones)]),
                **odds_ratio_ci(thr_tone["ironic_or_meme"]["n"], len(threads), std_tone["ironic_or_meme"]["n"], len(standalones)),
            },
            "people_any": {
                **chi2_2xk([thr_tone["people_any"]["n"], std_tone["people_any"]["n"]], [len(threads), len(standalones)]),
                **odds_ratio_ci(thr_tone["people_any"]["n"], len(threads), std_tone["people_any"]["n"], len(standalones)),
            },
        },
        "thread_comments_aggressiveness": {
            "n_threads": len(threads),
            "ad_hominem_any": {"n": thr_ad_any, "pct": pct(thr_ad_any, len(threads))},
            "sarcasm_passive": {"n": thr_ad_sarc, "pct": pct(thr_ad_sarc, len(threads))},
            "direct_insult": {"n": thr_ad_dir, "pct": pct(thr_ad_dir, len(threads))},
            "target_review_author": {"n": thr_tgt_auth, "pct": pct(thr_tgt_auth, len(threads))},
            "target_other_commenters": {"n": thr_tgt_oth, "pct": pct(thr_tgt_oth, len(threads))},
            "target_both": {"n": thr_tgt_both, "pct": pct(thr_tgt_both, len(threads))},
            "thread_dynamics": {k: {"n": v, "pct": pct(v, len(threads))} for k, v in dyn_counts.items()},
            "total_hostile_comments_count": total_hostile_comments_est,
            "hostile_comments_share_pct": pct(total_hostile_comments_est, total_comments_covered),
        },
        "threads_ge2_vs_eq1_test": {
            **chi2_2xk(
                [sum(1 for r in threads_ge2 if is_ad_hom(r)), sum(1 for r in threads_eq1 if is_ad_hom(r))],
                [len(threads_ge2), len(threads_eq1)],
            ),
            **odds_ratio_ci(
                sum(1 for r in threads_ge2 if is_ad_hom(r)), len(threads_ge2),
                sum(1 for r in threads_eq1 if is_ad_hom(r)), len(threads_eq1),
            ),
        },
    }

    # Helper para tabelas estratificadas
    def build_strata(groups: list[tuple[str, list[dict[str, Any]]]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        rows = []
        pos_list, tot_list = [], []
        for label, sub in groups:
            n = len(sub)
            ah = sum(1 for r in sub if is_ad_hom(r))
            dir_ah = sum(1 for r in sub if is_direct_ad_hom(r))
            auth_ah = sum(1 for r in sub if r.get("ad_hominem_target") in {"REVIEW_AUTHOR", "BOTH_AUTHOR_AND_COMMENTERS"})
            wk = sum(1 for r in sub if is_harsh_work(r))
            pos_list.append(ah)
            tot_list.append(n)
            rows.append({
                "label": label,
                "n": n,
                "ad_hominem_n": ah,
                "ad_hominem_pct": pct(ah, n),
                "direct_insult_n": dir_ah,
                "direct_insult_pct": pct(dir_ah, n),
                "author_target_pct": pct(auth_ah, n),
                "harsh_work_pct": pct(wk, n),
            })
        test = chi2_2xk(pos_list, tot_list)
        return rows, test

    # 3. H1: Nota do Reviewer & Efeito Isca (Divergência)
    rated_threads = [r for r in threads if r.get("reviewRating") is not None]
    r_buckets = [
        ("0.5-1.5", [r for r in rated_threads if r["reviewRating"] <= 1.5]),
        ("2.0-2.5", [r for r in rated_threads if 2.0 <= r["reviewRating"] <= 2.5]),
        ("3.0-3.5", [r for r in rated_threads if 3.0 <= r["reviewRating"] <= 3.5]),
        ("4.0-4.5", [r for r in rated_threads if 4.0 <= r["reviewRating"] <= 4.5]),
        ("5.0", [r for r in rated_threads if r["reviewRating"] == 5.0]),
    ]
    r_rows, r_chi2 = build_strata(r_buckets)
    sp_r, sp_p = stats.spearmanr(
        [r["reviewRating"] for r in rated_threads],
        [1 if is_ad_hom(r) else 0 for r in rated_threads],
    )
    r_or_low_vs_5 = odds_ratio_ci(r_rows[0]["ad_hominem_n"], r_rows[0]["n"], r_rows[-1]["ad_hominem_n"], r_rows[-1]["n"])

    div_threads = [r for r in threads if r.get("ratingDivergenceSigned") is not None]
    d_buckets = [
        ("Muito Abaixo (<= -2.0)", [r for r in div_threads if r["ratingDivergenceSigned"] <= -2.0]),
        ("Abaixo (-2.0 a -0.8]", [r for r in div_threads if -2.0 < r["ratingDivergenceSigned"] <= -0.8]),
        ("No Consenso (|Δ| < 0.8)", [r for r in div_threads if abs(r["ratingDivergenceSigned"]) < 0.8]),
        ("Acima (>= +0.8)", [r for r in div_threads if r["ratingDivergenceSigned"] >= 0.8]),
    ]
    d_rows, d_chi2 = build_strata(d_buckets)
    d_or_verylow_vs_cons = odds_ratio_ci(d_rows[0]["ad_hominem_n"], d_rows[0]["n"], d_rows[2]["ad_hominem_n"], d_rows[2]["n"])
    d_or_above_vs_cons = odds_ratio_ci(d_rows[3]["ad_hominem_n"], d_rows[3]["n"], d_rows[2]["ad_hominem_n"], d_rows[2]["n"])
    d_chi2_above_vs_cons = chi2_2xk([d_rows[3]["ad_hominem_n"], d_rows[2]["ad_hominem_n"]], [d_rows[3]["n"], d_rows[2]["n"]])

    out["h1_rating_and_bait"] = {
        "rating_buckets": r_rows,
        "rating_chi2": r_chi2,
        "rating_spearman": {"rho": round(float(sp_r), 4), "p_value": float(sp_p)},
        "rating_or_low_vs_5": r_or_low_vs_5,
        "divergence_buckets": d_rows,
        "divergence_chi2": d_chi2,
        "divergence_or_very_low_vs_consensus": d_or_verylow_vs_cons,
        "divergence_above_vs_consensus": {**d_or_above_vs_cons, **d_chi2_above_vs_cons},
    }

    # 4. H2: Macro-Temas & Perfis de Polarização (WebMedia 2025)
    theme_pool: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in threads:
        pt = movies.get(r["movieName"], {}).get("primaryMacroTheme", "DRAMA_FAMILIAR_AFETOS_COTIDIANO")
        theme_pool[pt].append(r)
    t_sorted_keys = sorted(
        theme_pool.keys(),
        key=lambda k: pct(sum(1 for r in theme_pool[k] if is_ad_hom(r)), len(theme_pool[k])),
        reverse=True,
    )
    t_rows, t_chi2 = build_strata([(THEME_LABELS_PT[k], theme_pool[k]) for k in t_sorted_keys])
    for row, k in zip(t_rows, t_sorted_keys):
        row["theme_key"] = k
        row["films_count"] = sum(1 for m in movies.values() if m.get("primaryMacroTheme") == k)

    # Política presente como primário ou secundário
    pol_any = [
        r for r in threads
        if movies.get(r["movieName"], {}).get("primaryMacroTheme") == "POLITICA_HISTORIA_JUSTICA_SOCIAL"
        or "POLITICA_HISTORIA_JUSTICA_SOCIAL" in (movies.get(r["movieName"], {}).get("secondaryMacroThemes") or [])
    ]
    pol_none = [r for r in threads if not (
        movies.get(r["movieName"], {}).get("primaryMacroTheme") == "POLITICA_HISTORIA_JUSTICA_SOCIAL"
        or "POLITICA_HISTORIA_JUSTICA_SOCIAL" in (movies.get(r["movieName"], {}).get("secondaryMacroThemes") or [])
    )]
    pol_any_ah = sum(1 for r in pol_any if is_ad_hom(r))
    pol_none_ah = sum(1 for r in pol_none if is_ad_hom(r))

    prof_order = ["Highly-Rated", "Well-Distributed", "Tepid/Balanced", "Polarizing"]
    prof_groups = [
        (p, [r for r in threads if movies.get(r["movieName"], {}).get("webmediaRatingProfile") == p])
        for p in prof_order
    ]
    p_rows, p_chi2 = build_strata(prof_groups)
    p_or_pol_vs_hr = odds_ratio_ci(p_rows[3]["ad_hominem_n"], p_rows[3]["n"], p_rows[0]["ad_hominem_n"], p_rows[0]["n"])

    # Quartis de ratingStdDev dos filmes
    stds_all = [movies[r["movieName"]]["ratingStdDev"] for r in threads if r["movieName"] in movies]
    q25, q50, q75 = np.percentile(stds_all, [25, 50, 75])
    sd_groups = [
        (f"Q1 (<= {q25:.2f})", [r for r in threads if movies[r["movieName"]]["ratingStdDev"] <= q25]),
        (f"Q2 ({q25:.2f}-{q50:.2f}]", [r for r in threads if q25 < movies[r["movieName"]]["ratingStdDev"] <= q50]),
        (f"Q3 ({q50:.2f}-{q75:.2f}]", [r for r in threads if q50 < movies[r["movieName"]]["ratingStdDev"] <= q75]),
        (f"Q4 (> {q75:.2f})", [r for r in threads if movies[r["movieName"]]["ratingStdDev"] > q75]),
    ]
    sd_rows, sd_chi2 = build_strata(sd_groups)

    out["h2_themes_and_polarization"] = {
        "macro_themes": t_rows,
        "macro_themes_chi2": t_chi2,
        "politics_any_vs_none": {
            "politics_any_n": len(pol_any),
            "politics_any_ad_hom_pct": pct(pol_any_ah, len(pol_any)),
            "politics_none_n": len(pol_none),
            "politics_none_ad_hom_pct": pct(pol_none_ah, len(pol_none)),
            **chi2_2xk([pol_any_ah, pol_none_ah], [len(pol_any), len(pol_none)]),
            **odds_ratio_ci(pol_any_ah, len(pol_any), pol_none_ah, len(pol_none)),
        },
        "webmedia_profiles": p_rows,
        "webmedia_profiles_chi2": p_chi2,
        "polarizing_vs_highly_rated_or": p_or_pol_vs_hr,
        "rating_stddev_quartiles": sd_rows,
        "rating_stddev_chi2": sd_chi2,
    }

    # 5. H3: Dinâmica Multilíngue & Nacionalismo Defensivo 2D
    lang_groups = [
        ("Monolíngue PT → PT", [r for r in threads if not r.get("hasCrossLangReply") and r.get("reviewLang") == "pt"]),
        ("Monolíngue EN → EN", [r for r in threads if not r.get("hasCrossLangReply") and r.get("reviewLang") == "en"]),
        ("Cruzado PT → EN/Outros", [r for r in threads if r.get("hasCrossLangReply") and r.get("reviewLang") == "pt"]),
        ("Choque EN → PT/Outros", [r for r in threads if r.get("hasCrossLangReply") and r.get("reviewLang") == "en"]),
        ("Choque Estrito EN → PT", [r for r in threads if r.get("hasCrossLangReply") and r.get("reviewLang") == "en" and "pt" in r.get("_c_langs", set())]),
    ]
    l_rows, l_chi2 = build_strata(lang_groups[:4])
    l_strict_row, _ = build_strata([lang_groups[4]])
    l_rows.append(l_strict_row[0])

    # Interação 2D (Nacionalismo Defensivo: Idioma × Nota <= 2.5 vs >= 3.5)
    # Usando a mesma definição do pôster (hasCrossLangReply & reviewLang == en) E também o subconjunto estrito com comentário PT
    nat_defs = [
        ("EN → EN", lambda r: not r.get("hasCrossLangReply") and r.get("reviewLang") == "en"),
        ("PT → PT", lambda r: not r.get("hasCrossLangReply") and r.get("reviewLang") == "pt"),
        ("EN → PT/Cross", lambda r: r.get("hasCrossLangReply") and r.get("reviewLang") == "en"),
        ("EN → PT (Estrito)", lambda r: r.get("hasCrossLangReply") and r.get("reviewLang") == "en" and "pt" in r.get("_c_langs", set())),
    ]
    nat_2d = []
    for lbl, fn in nat_defs:
        sub_low = [r for r in threads if fn(r) and r.get("reviewRating") is not None and r["reviewRating"] <= 2.5]
        sub_high = [r for r in threads if fn(r) and r.get("reviewRating") is not None and r["reviewRating"] >= 3.5]
        ah_low = sum(1 for r in sub_low if is_ad_hom(r))
        ah_high = sum(1 for r in sub_high if is_ad_hom(r))
        dir_low = sum(1 for r in sub_low if is_direct_ad_hom(r))
        nat_2d.append({
            "group": lbl,
            "low_rating_n": len(sub_low),
            "low_rating_ad_hom_n": ah_low,
            "low_rating_ad_hom_pct": pct(ah_low, len(sub_low)),
            "low_rating_direct_pct": pct(dir_low, len(sub_low)),
            "high_rating_n": len(sub_high),
            "high_rating_ad_hom_n": ah_high,
            "high_rating_ad_hom_pct": pct(ah_high, len(sub_high)),
        })
    # Teste EN->PT/Cross (<=2.5) vs PT->PT (<=2.5)
    nat_test_en_vs_pt_low = {
        **chi2_2xk(
            [nat_2d[2]["low_rating_ad_hom_n"], nat_2d[1]["low_rating_ad_hom_n"]],
            [nat_2d[2]["low_rating_n"], nat_2d[1]["low_rating_n"]],
        ),
        **odds_ratio_ci(
            nat_2d[2]["low_rating_ad_hom_n"], nat_2d[2]["low_rating_n"],
            nat_2d[1]["low_rating_ad_hom_n"], nat_2d[1]["low_rating_n"],
        ),
    }
    nat_test_strict_vs_pt_low = {
        **chi2_2xk(
            [nat_2d[3]["low_rating_ad_hom_n"], nat_2d[1]["low_rating_ad_hom_n"]],
            [nat_2d[3]["low_rating_n"], nat_2d[1]["low_rating_n"]],
        ),
        **odds_ratio_ci(
            nat_2d[3]["low_rating_ad_hom_n"], nat_2d[3]["low_rating_n"],
            nat_2d[1]["low_rating_ad_hom_n"], nat_2d[1]["low_rating_n"],
        ),
    }

    out["h3_language_and_nationalism"] = {
        "language_groups": l_rows,
        "language_chi2_4groups": l_chi2,
        "defensive_nationalism_2d": nat_2d,
        "test_en_cross_low_vs_pt_low": nat_test_en_vs_pt_low,
        "test_en_pt_strict_low_vs_pt_low": nat_test_strict_vs_pt_low,
    }

    # 6. H4: Contágio do Tom e Amortecedores (Ironia/Meme e Extensão)
    tone_groups = [
        ("Elogio / Neutro (NONE)", [r for r in threads if r.get("review_attack_on_work") == "NONE"]),
        ("Crítica Construtiva (MILD)", [r for r in threads if is_mild_work(r)]),
        ("Ataque Hostil à Obra (HARSH)", [r for r in threads if is_harsh_work(r)]),
    ]
    tone_rows, tone_chi2 = build_strata(tone_groups)
    ppl_ins_group = [r for r in threads if r.get("review_attack_on_people") == "DIRECT_INSULT_TO_USERS_OR_GROUPS"]
    ppl_prov_group = [r for r in threads if r.get("review_attack_on_people") == "PROVOCATION_OR_SARCASM_TO_AUDIENCE"]
    ppl_rows, _ = build_strata([
        ("Review Provoca Audiência", ppl_prov_group),
        ("Review Insulta Audiência", ppl_ins_group),
    ])

    irony_groups = [
        ("Review Séria (False)", [r for r in threads if not r.get("review_is_ironic_or_meme")]),
        ("Com Ironia / Meme (True)", [r for r in threads if r.get("review_is_ironic_or_meme") is True]),
    ]
    irony_rows, irony_chi2 = build_strata(irony_groups)
    irony_or = odds_ratio_ci(irony_rows[1]["ad_hominem_n"], irony_rows[1]["n"], irony_rows[0]["ad_hominem_n"], irony_rows[0]["n"])

    len_groups = [
        ("Curta (< 25 palavras)", [r for r in threads if (r.get("reviewWordCount") or 0) < 25]),
        ("Média (25–99 palavras)", [r for r in threads if 25 <= (r.get("reviewWordCount") or 0) < 100]),
        ("Longa (>= 100 palavras)", [r for r in threads if (r.get("reviewWordCount") or 0) >= 100]),
    ]
    len_rows, len_chi2 = build_strata(len_groups)
    len_or = odds_ratio_ci(len_rows[2]["ad_hominem_n"], len_rows[2]["n"], len_rows[0]["ad_hominem_n"], len_rows[0]["n"])

    out["h4_contagion_and_buffers"] = {
        "work_tone_groups": tone_rows,
        "work_tone_chi2": tone_chi2,
        "harsh_vs_mild_or": odds_ratio_ci(tone_rows[2]["ad_hominem_n"], tone_rows[2]["n"], tone_rows[1]["ad_hominem_n"], tone_rows[1]["n"]),
        "review_attacks_people_groups": ppl_rows,
        "irony_groups": irony_rows,
        "irony_chi2": irony_chi2,
        "irony_or": irony_or,
        "length_groups": len_rows,
        "length_chi2": len_chi2,
        "length_long_vs_short_or": len_or,
    }

    # 7. Popularidade & Engajamento
    pop_groups = [
        ("Nicho (< 2k views)", [r for r in threads if movies.get(r["movieName"], {}).get("viewsCount", 0) < 2000]),
        ("Médio (2k–10k views)", [r for r in threads if 2000 <= movies.get(r["movieName"], {}).get("viewsCount", 0) < 10000]),
        ("Popular (10k–50k views)", [r for r in threads if 10000 <= movies.get(r["movieName"], {}).get("viewsCount", 0) < 50000]),
        ("Mainstream (>= 50k views)", [r for r in threads if movies.get(r["movieName"], {}).get("viewsCount", 0) >= 50000]),
    ]
    pop_rows, pop_chi2 = build_strata(pop_groups)
    pop_or_main_vs_niche = odds_ratio_ci(pop_rows[3]["ad_hominem_n"], pop_rows[3]["n"], pop_rows[0]["ad_hominem_n"], pop_rows[0]["n"])

    eng_none = [r for r in threads if r.get("comment_ad_hominem_level") == "NONE"]
    eng_sarc = [r for r in threads if r.get("comment_ad_hominem_level") == "SARCASM_OR_PASSIVE_AGGRESSIVE"]
    eng_dir = [r for r in threads if is_direct_ad_hom(r)]
    eng_any = [r for r in threads if is_ad_hom(r)]

    def eng_summary(sub: list[dict[str, Any]]) -> dict[str, Any]:
        likes = np.array([int(r.get("reviewLikesCount") or 0) for r in sub], dtype=float)
        comms = np.array([int(r.get("commentsCount") or 0) for r in sub], dtype=float)
        return {
            "n": len(sub),
            "likes_mean": round(float(np.mean(likes)), 2),
            "likes_median": round(float(np.median(likes)), 1),
            "likes_iqr": [round(float(np.percentile(likes, 25)), 1), round(float(np.percentile(likes, 75)), 1)],
            "comments_mean": round(float(np.mean(comms)), 2),
            "comments_median": round(float(np.median(comms)), 1),
            "comments_iqr": [round(float(np.percentile(comms, 25)), 1), round(float(np.percentile(comms, 75)), 1)],
        }

    mw_likes_dir = stats.mannwhitneyu(
        [int(r.get("reviewLikesCount") or 0) for r in eng_dir],
        [int(r.get("reviewLikesCount") or 0) for r in eng_none],
        alternative="two-sided",
    )
    mw_comms_dir = stats.mannwhitneyu(
        [int(r.get("commentsCount") or 0) for r in eng_dir],
        [int(r.get("commentsCount") or 0) for r in eng_none],
        alternative="two-sided",
    )
    mw_comms_any = stats.mannwhitneyu(
        [int(r.get("commentsCount") or 0) for r in eng_any],
        [int(r.get("commentsCount") or 0) for r in eng_none],
        alternative="two-sided",
    )

    out["popularity_and_engagement"] = {
        "popularity_buckets": pop_rows,
        "popularity_chi2": pop_chi2,
        "mainstream_vs_niche_or": pop_or_main_vs_niche,
        "engagement_groups": {
            "none": eng_summary(eng_none),
            "sarcasm_passive": eng_summary(eng_sarc),
            "direct_insult": eng_summary(eng_dir),
            "any_ad_hominem": eng_summary(eng_any),
        },
        "mann_whitney_direct_vs_none_likes": {"u": float(mw_likes_dir.statistic), "p_value": float(mw_likes_dir.pvalue)},
        "mann_whitney_direct_vs_none_comments": {"u": float(mw_comms_dir.statistic), "p_value": float(mw_comms_dir.pvalue)},
        "mann_whitney_any_vs_none_comments": {"u": float(mw_comms_any.statistic), "p_value": float(mw_comms_any.pvalue)},
    }

    # 8. Perfil de Usuários ("Haters Seriais" vs. Fenômeno Orgânico) — 100% Anonimizado!
    all_commenters_threads: Counter[str] = Counter()
    hostile_commenters_threads: Counter[str] = Counter()
    direct_commenters_threads: Counter[str] = Counter()
    hostile_authors: Counter[str] = Counter()

    for r in threads:
        tm = thread_meta.get(r["reviewURL"], {})
        author = tm.get("user")
        # Comentadores distintos (excluindo o próprio autor da review para medir terceiros)
        third_party_users = {
            c.get("username") for c in (tm.get("comments") or [])
            if c.get("username") and c.get("username") != author
        }
        for u in third_party_users:
            all_commenters_threads[u] += 1
        if is_ad_hom(r):
            if author:
                hostile_authors[author] += 1
            for u in third_party_users:
                hostile_commenters_threads[u] += 1
        if is_direct_ad_hom(r):
            for u in third_party_users:
                direct_commenters_threads[u] += 1

    def concentration_stats(counter: Counter[str]) -> dict[str, Any]:
        vals = sorted(counter.values(), reverse=True)
        n_users = len(vals)
        total_occ = sum(vals)
        if n_users == 0:
            return {}
        top1_k = max(1, int(round(0.01 * n_users)))
        top5_k = max(1, int(round(0.05 * n_users)))
        return {
            "unique_users": n_users,
            "total_participations": total_occ,
            "single_occurrence_users": sum(1 for v in vals if v == 1),
            "single_occurrence_pct": pct(sum(1 for v in vals if v == 1), n_users),
            "ge2_users": sum(1 for v in vals if v >= 2),
            "ge2_pct": pct(sum(1 for v in vals if v >= 2), n_users),
            "ge3_users": sum(1 for v in vals if v >= 3),
            "ge3_pct": pct(sum(1 for v in vals if v >= 3), n_users),
            "ge5_users": sum(1 for v in vals if v >= 5),
            "ge5_pct": pct(sum(1 for v in vals if v >= 5), n_users),
            "max_threads_single_user": vals[0],
            "top1_pct_share": pct(sum(vals[:top1_k]), total_occ),
            "top5_pct_share": pct(sum(vals[:top5_k]), total_occ),
            "gini": gini_coefficient(vals),
        }

    out["user_profile_serial_haters"] = {
        "all_threads_commenters": concentration_stats(all_commenters_threads),
        "ad_hominem_threads_commenters": concentration_stats(hostile_commenters_threads),
        "direct_insult_threads_commenters": concentration_stats(direct_commenters_threads),
        "targeted_review_authors": concentration_stats(hostile_authors),
    }

    # 9. Regressão Logística Multivariada (controlando inclusive por ln(1 + commentsCount)!)
    reg_pool = [r for r in threads if r.get("ratingDivergenceSigned") is not None and r["movieName"] in movies]
    feat_names = [
        "Divergência Muito Abaixo (Δ ≤ -2,0★)",
        "Divergência Abaixo (-2,0 < Δ ≤ -0,8★)",
        "Ataque Hostil à Obra (HARSH)",
        "Crítica Construtiva à Obra (MILD)",
        "Review Provoca/Insulta Público",
        "Review com Ironia/Meme",
        "Crítica Longa (≥ 100 palavras)",
        "Choque Idiomático (EN → PT/Cross)",
        "Perfil K-Means Polarizing",
        "Macro-Tema Política/História",
        "Popularidade (log10 Views)",
        "Controle: Exposição (ln(1 + Comentários))",
    ]
    X_rows = []
    y_rows = []
    for r in reg_pool:
        m = movies[r["movieName"]]
        div = r["ratingDivergenceSigned"]
        X_rows.append([
            1.0 if div <= -2.0 else 0.0,
            1.0 if (-2.0 < div <= -0.8) else 0.0,
            1.0 if is_harsh_work(r) else 0.0,
            1.0 if is_mild_work(r) else 0.0,
            1.0 if r.get("review_attack_on_people") not in (None, "NONE") else 0.0,
            1.0 if r.get("review_is_ironic_or_meme") is True else 0.0,
            1.0 if (r.get("reviewWordCount") or 0) >= 100 else 0.0,
            1.0 if (r.get("hasCrossLangReply") and r.get("reviewLang") == "en") else 0.0,
            1.0 if m.get("webmediaRatingProfile") == "Polarizing" else 0.0,
            1.0 if m.get("primaryMacroTheme") == "POLITICA_HISTORIA_JUSTICA_SOCIAL" else 0.0,
            math.log10(max(int(m.get("viewsCount") or 1), 1)),
            math.log1p(int(r.get("commentsCount") or 0)),
        ])
        y_rows.append(1.0 if is_ad_hom(r) else 0.0)

    out["multivariate_logistic_regression"] = fit_logistic_regression(
        np.array(X_rows, dtype=float),
        np.array(y_rows, dtype=float),
        feat_names,
    )

    # 10. Piloto Multi-Modelo de Agressividade (N=20: mistral-small:22b vs olmo-3.1:32b-instruct)
    pilot_m = {r["reviewURL"]: r for r in load_jsonl_dedup(DATA_DIR / "pilot_reviews/aggressiveness_pilot_mistral-small_22b.jsonl")}
    pilot_o = {r["reviewURL"]: r for r in load_jsonl_dedup(DATA_DIR / "pilot_reviews/aggressiveness_pilot_olmo-3.1_32b-instruct.jsonl")}
    common_urls = sorted(set(pilot_m) & set(pilot_o))
    common_thr = [u for u in common_urls if pilot_m[u].get("isThread")]

    def pilot_agree(urls: list[str], field: str, binarize_non_none: bool = False) -> dict[str, Any]:
        y1 = [(pilot_m[u].get(field) != "NONE") if binarize_non_none else pilot_m[u].get(field) for u in urls]
        y2 = [(pilot_o[u].get(field) != "NONE") if binarize_non_none else pilot_o[u].get(field) for u in urls]
        acc = pct(sum(1 for a, b in zip(y1, y2) if a == b), len(urls))
        return {"n": len(urls), "agreement_pct": acc, "cohen_kappa": cohen_kappa(y1, y2)}

    out["pilot_multimodel_agreement"] = {
        "n_total": len(common_urls),
        "n_threads": len(common_thr),
        "review_attack_on_work_3class": pilot_agree(common_urls, "review_attack_on_work", False),
        "review_attack_on_work_binary": pilot_agree(common_urls, "review_attack_on_work", True),
        "review_is_ironic_or_meme": pilot_agree(common_urls, "review_is_ironic_or_meme", False),
        "comment_ad_hominem_3class": pilot_agree(common_thr, "comment_ad_hominem_level", False),
        "comment_ad_hominem_binary": pilot_agree(common_thr, "comment_ad_hominem_level", True),
    }

    # 11. Top Filmes por Taxa (>= 50 threads) e por Volume de Ad Hominem
    by_film: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in threads:
        by_film[r["movieName"]].append(r)

    film_stats = []
    for slug, sub in by_film.items():
        m = movies.get(slug, {})
        ah = sum(1 for r in sub if is_ad_hom(r))
        dir_ah = sum(1 for r in sub if is_direct_ad_hom(r))
        film_stats.append({
            "slug": slug,
            "name": m.get("originalName") or m.get("name") or slug,
            "year": m.get("releaseYear"),
            "profile": m.get("webmediaRatingProfile"),
            "theme": THEME_LABELS_PT.get(m.get("primaryMacroTheme", ""), ""),
            "threads": len(sub),
            "ad_hominem_n": ah,
            "ad_hominem_pct": pct(ah, len(sub)),
            "direct_insult_pct": pct(dir_ah, len(sub)),
            "views": m.get("viewsCount", 0),
        })

    out["top_films"] = {
        "by_rate_min50_threads": sorted(
            [f for f in film_stats if f["threads"] >= 50],
            key=lambda x: (-x["ad_hominem_pct"], -x["ad_hominem_n"]),
        )[:12],
        "by_volume": sorted(
            film_stats,
            key=lambda x: (-x["ad_hominem_n"], -x["ad_hominem_pct"]),
        )[:12],
    }

    # Salvar JSON agregado (sem PII)
    out_path = DATA_DIR / "report_stats_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # Gerar figuras do relatório em poc2/relatorio/figs/
    generate_report_figures(out, movies, threads, standalones)

    return out


def generate_report_figures(
    stats_out: dict[str, Any],
    movies: dict[str, dict[str, Any]],
    threads: list[dict[str, Any]],
    standalones: list[dict[str, Any]],
) -> None:
    REPORT_FIGS_DIR.mkdir(parents=True, exist_ok=True)

    # Copiar figuras do Grupo A que dependem apenas dos 660 filmes / 145.696 textos (já idênticos)
    for fname in [
        "fig00_webmedia_profiles.png",
        "fig01_pareto_concentration.png",
        "fig02_macro_themes_distribution.png",
        "fig03_language_dynamics.png",
    ]:
        src = POSTER_FIGS_DIR / fname
        if src.exists():
            shutil.copy2(src, REPORT_FIGS_DIR / fname)

    # FIG 05: Panorama Geral (Corpus Completo N=70.920)
    ov = stats_out["overview"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    cats = ["Crítica\nConstrutiva\nà Obra", "Ataque Ácido/\nHostil à Obra", "Review Ataca/\nProvoca\nPessoas", "Uso de\nIronia ou\nMeme"]
    t_vals = [
        ov["threads_review_tone"]["mild_work"]["pct"],
        ov["threads_review_tone"]["harsh_work"]["pct"],
        ov["threads_review_tone"]["people_any"]["pct"],
        ov["threads_review_tone"]["ironic_or_meme"]["pct"],
    ]
    s_vals = [
        ov["standalones_review_tone"]["mild_work"]["pct"],
        ov["standalones_review_tone"]["harsh_work"]["pct"],
        ov["standalones_review_tone"]["people_any"]["pct"],
        ov["standalones_review_tone"]["ironic_or_meme"]["pct"],
    ]
    x = np.arange(len(cats))
    w = 0.36
    ax1.bar(x - w / 2, t_vals, width=w, color=C["ad_hom"], label=f"Threads (N={len(threads):,})")
    ax1.bar(x + w / 2, s_vals, width=w, color=C["work"], label=f"Singulares (N={len(standalones):,})")
    for i, (tv, sv) in enumerate(zip(t_vals, s_vals)):
        ax1.text(i - w / 2, tv + 0.8, f"{tv:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color=C["ad_hom_txt"])
        ax1.text(i + w / 2, sv + 0.8, f"{sv:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color=C["work_txt"])
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.8)
    ax1.set_ylabel("% das Reviews")
    ax1.set_ylim(0, max(t_vals + s_vals) * 1.25)
    ax1.set_title("A) Tom da Review Original (Threads vs. Singulares)")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right")

    tc = ov["thread_comments_aggressiveness"]
    c_cats = [
        "Qualquer Ataque\nInterpessoal (Ad Hominem)",
        "Insulto Direto /\nHumilhação",
        "Sarcasmo / Agressão\nPassiva",
        "Alvo: Autor da\nReview Original",
        "Alvo: Outros\nComentadores",
    ]
    c_vals = [
        tc["ad_hominem_any"]["pct"],
        tc["direct_insult"]["pct"],
        tc["sarcasm_passive"]["pct"],
        tc["target_review_author"]["pct"],
        tc["target_other_commenters"]["pct"],
    ]
    c_ns = [
        tc["ad_hominem_any"]["n"],
        tc["direct_insult"]["n"],
        tc["sarcasm_passive"]["n"],
        tc["target_review_author"]["n"],
        tc["target_other_commenters"]["n"],
    ]
    c_cols = [C["ad_hom"], "#b91c1c", "#f59e0b", "#ea580c", C["work"]]
    y5 = np.arange(len(c_cats))
    b5 = ax2.barh(y5, c_vals, color=c_cols, height=0.55)
    for bar, v, cn in zip(b5, c_vals, c_ns):
        ax2.text(v + 0.18, bar.get_y() + bar.get_height() / 2, f"{v:.2f}% ({cn:,})", va="center", fontsize=8.8, fontweight="bold")
    ax2.set_yticks(y5)
    ax2.set_yticklabels(c_cats, fontsize=8.8)
    ax2.set_xlabel(f"% das Threads de Discussão (N = {len(threads):,})")
    ax2.set_xlim(0, max(c_vals) * 1.48)
    ax2.set_title("B) Agressividade Interpessoal nos Comentários")
    ax2.grid(axis="x", alpha=0.25)
    save_clean(fig, REPORT_FIGS_DIR / "fig05_work_vs_people_overview.png")

    # FIG 06: Nota do Reviewer & Efeito Isca (H1)
    h1 = stats_out["h1_rating_and_bait"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    r_rows = h1["rating_buckets"]
    r_lbls = [f"{r['label']}★\n(n={r['n']:,})" for r in r_rows]
    r_ah = [r["ad_hominem_pct"] for r in r_rows]
    r_dir = [r["direct_insult_pct"] for r in r_rows]
    x6 = np.arange(len(r_lbls))
    ax1.plot(x6, r_ah, marker="o", linewidth=2.6, markersize=7, color=C["ad_hom"], label="Qualquer Ad Hominem")
    ax1.plot(x6, r_dir, marker="s", linewidth=2.0, markersize=6, linestyle="--", color="#b91c1c", label="Insulto Direto")
    ax1.fill_between(x6, r_ah, alpha=0.12, color=C["ad_hom"])
    for i, (v1, v2) in enumerate(zip(r_ah, r_dir)):
        ax1.text(i, v1 + 0.65, f"{v1:.1f}%", ha="center", fontsize=8.8, fontweight="bold", color=C["ad_hom_txt"])
    ax1.set_xticks(x6)
    ax1.set_xticklabels(r_lbls, fontsize=8.4)
    ax1.set_xlim(-0.35, len(r_lbls) - 0.65)
    ax1.set_ylabel("% das Threads na Faixa")
    ax1.set_ylim(0, max(r_ah) * 1.28)
    ax1.set_title("A) Nota Dada pelo Reviewer vs. Ad Hominem")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper right")

    d_rows = h1["divergence_buckets"]
    d_lbls = [
        f"Muito Abaixo\n(Δ ≤ -2,0★)\n(n={d_rows[0]['n']:,})",
        f"Abaixo\n(-2,0 < Δ ≤ -0,8★)\n(n={d_rows[1]['n']:,})",
        f"No Consenso\n(|Δ| < 0,8★)\n(n={d_rows[2]['n']:,})",
        f"Acima\n(Δ ≥ +0,8★)\n(n={d_rows[3]['n']:,})",
    ]
    d_ah = [r["ad_hominem_pct"] for r in d_rows]
    d_dir = [r["direct_insult_pct"] for r in d_rows]
    x6b = np.arange(len(d_lbls))
    ax2.bar(x6b - w / 2, d_ah, width=w, color=C["ad_hom"], label="Qualquer Ad Hominem")
    ax2.bar(x6b + w / 2, d_dir, width=w, color="#b91c1c", label="Insulto Direto")
    for i, (v1, v2) in enumerate(zip(d_ah, d_dir)):
        ax2.text(i - w / 2, v1 + 0.5, f"{v1:.1f}%", ha="center", fontsize=8.6, fontweight="bold", color=C["ad_hom_txt"])
        ax2.text(i + w / 2, v2 + 0.5, f"{v2:.1f}%", ha="center", fontsize=8.3, fontweight="bold", color="#991b1b")
    ax2.set_xticks(x6b)
    ax2.set_xticklabels(d_lbls, fontsize=8.2)
    ax2.set_ylabel("% das Threads")
    ax2.set_ylim(0, max(d_ah) * 1.25)
    ax2.set_title("B) Assimetria do 'Efeito Isca' (Δ = Nota − Média do Filme)")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right")
    save_clean(fig, REPORT_FIGS_DIR / "fig06_reviewer_rating_and_bait.png")

    # FIG 07: Hostilidade por Macro-Tema (H2)
    t_rows = list(reversed(stats_out["h2_themes_and_polarization"]["macro_themes"]))
    y7 = np.arange(len(t_rows))
    h7 = 0.36
    fig, ax = plt.subplots(figsize=(9.8, 5.0))
    t_ah = [r["ad_hominem_pct"] for r in t_rows]
    t_wk = [r["harsh_work_pct"] for r in t_rows]
    b1 = ax.barh(y7 + h7 / 2, t_ah, height=h7, color=C["ad_hom"], label="% Threads com Ataque Pessoal (Ad Hominem nos Comentários)")
    b2 = ax.barh(y7 - h7 / 2, t_wk, height=h7, color=C["work"], label="% Reviews com Ataque Hostil à Obra/Diretor")
    for bar, v in zip(b1, t_ah):
        ax.text(v + 0.25, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.5, fontweight="bold", color=C["ad_hom_txt"])
    for bar, v in zip(b2, t_wk):
        ax.text(v + 0.25, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.5, color=C["work_txt"])
    ax.set_yticks(y7)
    ax.set_yticklabels([f"{r['label']} (n={r['n']:,})" for r in t_rows], fontsize=9.0)
    ax.set_xlabel("% das Threads do Macro-Tema")
    ax.set_xlim(0, max(t_ah + t_wk) * 1.18)
    ax.set_title(f"Agressividade Interpessoal (Ad Hominem) vs. Ataque à Obra por Macro-Tema (N = {len(threads):,})", pad=26)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)
    save_clean(fig, REPORT_FIGS_DIR / "fig07_macro_themes_hostility.png")

    # FIG 08: Perfis K-Means WebMedia & Nacionalismo Defensivo 2D (H2 & H3)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    p_rows = stats_out["h2_themes_and_polarization"]["webmedia_profiles"]
    x8 = np.arange(len(p_rows))
    p_ah = [r["ad_hominem_pct"] for r in p_rows]
    p_wk = [r["harsh_work_pct"] for r in p_rows]
    ax1.bar(x8 - w / 2, p_ah, width=w, color=C["ad_hom"], label="% Ad Hominem nos Comentários")
    ax1.bar(x8 + w / 2, p_wk, width=w, color=C["work"], label="% Ataque Hostil à Obra na Review")
    for i, (v1, v2) in enumerate(zip(p_ah, p_wk)):
        ax1.text(i - w / 2, v1 + 0.6, f"{v1:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color=C["ad_hom_txt"])
        ax1.text(i + w / 2, v2 + 0.6, f"{v2:.1f}%", ha="center", fontsize=8.5, color=C["work_txt"])
    ax1.set_xticks(x8)
    ax1.set_xticklabels([f"{r['label']}\n(n={r['n']:,})" for r in p_rows], fontsize=8.5)
    ax1.set_ylabel("% das Threads")
    ax1.set_ylim(0, max(p_ah + p_wk) * 1.25)
    ax1.set_title("A) Hostilidade por Perfil K-Means (WebMedia'2025)")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper left")

    nat = stats_out["h3_language_and_nationalism"]["defensive_nationalism_2d"][:3]
    x8b = np.arange(len(nat))
    n_low = [r["low_rating_ad_hom_pct"] for r in nat]
    n_high = [r["high_rating_ad_hom_pct"] for r in nat]
    ax2.bar(x8b - w / 2, n_low, width=w, color=C["ad_hom"], label="Review c/ Nota Baixa (≤ 2,5★)")
    ax2.bar(x8b + w / 2, n_high, width=w, color=C["green"], label="Review c/ Nota Alta (≥ 3,5★)")
    for i, (v1, v2) in enumerate(zip(n_low, n_high)):
        ax2.text(i - w / 2, v1 + 0.6, f"{v1:.1f}%", ha="center", fontsize=8.8, fontweight="bold", color=C["ad_hom_txt"])
        ax2.text(i + w / 2, v2 + 0.6, f"{v2:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color=C["green_txt"])
    ax2.set_xticks(x8b)
    ax2.set_xticklabels([
        f"EN → EN\n(n={nat[0]['low_rating_n']+nat[0]['high_rating_n']:,})",
        f"PT → PT\n(n={nat[1]['low_rating_n']+nat[1]['high_rating_n']:,})",
        f"Choque EN → PT\n(n={nat[2]['low_rating_n']+nat[2]['high_rating_n']:,})",
    ], fontsize=8.6)
    ax2.set_ylabel("% Threads c/ Ad Hominem")
    ax2.set_ylim(0, max(n_low) * 1.28)
    ax2.set_title("B) 'Nacionalismo Defensivo': Idioma × Nota da Review")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper left")
    save_clean(fig, REPORT_FIGS_DIR / "fig08_polarization_and_language_clash.png")

    # FIG 09: Popularidade & Engajamento
    pe = stats_out["popularity_and_engagement"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    pop_rows = pe["popularity_buckets"]
    x9 = np.arange(len(pop_rows))
    p_ah9 = [r["ad_hominem_pct"] for r in pop_rows]
    p_wk9 = [r["harsh_work_pct"] for r in pop_rows]
    ax1.bar(x9 - w / 2, p_ah9, width=w, color=C["ad_hom"], label="% Ad Hominem nos Comentários")
    ax1.bar(x9 + w / 2, p_wk9, width=w, color=C["work"], label="% Ataque Hostil à Obra na Review")
    for i, (v1, v2) in enumerate(zip(p_ah9, p_wk9)):
        ax1.text(i - w / 2, v1 + 0.35, f"{v1:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color=C["ad_hom_txt"])
        ax1.text(i + w / 2, v2 + 0.35, f"{v2:.1f}%", ha="center", fontsize=8.5, color=C["work_txt"])
    ax1.set_xticks(x9)
    ax1.set_xticklabels([f"{r['label'].replace(' (', chr(10)+'(')}\n(n={r['n']:,})" for r in pop_rows], fontsize=8.2)
    ax1.set_ylabel("% das Threads")
    ax1.set_ylim(0, max(p_ah9 + p_wk9) * 1.28)
    ax1.set_title("A) Hostilidade por Popularidade do Filme (Views)")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right")

    eg = pe["engagement_groups"]
    e_keys = [("Sem Conflito", eg["none"]), ("Sarcasmo /\nPassivo-Agressivo", eg["sarcasm_passive"]), ("Insulto Pessoal\nDireto", eg["direct_insult"])]
    x9b = np.arange(len(e_keys))
    e_likes = [v["likes_mean"] for _, v in e_keys]
    e_comms = [v["comments_mean"] for _, v in e_keys]
    ax2.bar(x9b - w / 2, e_likes, width=w, color=C["green"], label="Média de Likes na Review")
    ax2.bar(x9b + w / 2, e_comms, width=w, color=C["work"], label="Média de Comentários na Thread")
    for i, (v1, v2) in enumerate(zip(e_likes, e_comms)):
        ax2.text(i - w / 2, v1 + 0.7, f"{v1:.1f}", ha="center", fontsize=8.5, fontweight="bold", color=C["green_txt"])
        ax2.text(i + w / 2, v2 + 0.7, f"{v2:.1f}", ha="center", fontsize=8.5, fontweight="bold", color=C["work_txt"])
    ax2.set_xticks(x9b)
    ax2.set_xticklabels([f"{k}\n(n={v['n']:,})" for k, v in e_keys], fontsize=8.4)
    ax2.set_ylabel("Média por Thread")
    ax2.set_ylim(0, max(e_likes) * 1.28)
    ax2.set_title("B) Volume de Comentários e Likes vs. Toxicidade")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right")
    save_clean(fig, REPORT_FIGS_DIR / "fig09_popularity_and_engagement.png")

    # FIG 10: Contágio e Amortecedores (H4)
    h4 = stats_out["h4_contagion_and_buffers"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    t_all = h4["work_tone_groups"] + [h4["review_attacks_people_groups"][1]]
    x10 = np.arange(len(t_all))
    v10 = [r["ad_hominem_pct"] for r in t_all]
    ax1.bar(x10, v10, width=0.52, color=C["ad_hom"], label="% Threads c/ Ad Hominem")
    for i, v in enumerate(v10):
        ax1.text(i, v + 0.45, f"{v:.1f}%", ha="center", fontsize=8.8, fontweight="bold", color=C["ad_hom_txt"])
    ax1.set_xticks(x10)
    ax1.set_xticklabels([
        f"Elogio / Neutro\n(n={t_all[0]['n']:,})",
        f"Crítica Construtiva\n(n={t_all[1]['n']:,})",
        f"Ataque Hostil\nà Obra\n(n={t_all[2]['n']:,})",
        f"Review Insulta\no Público\n(n={t_all[3]['n']:,})",
    ], fontsize=8.2)
    ax1.set_ylabel("% das Threads")
    ax1.set_ylim(0, max(v10) * 1.25)
    ax1.set_title("A) Contágio: Tom da Review → Comentários")
    ax1.grid(axis="y", alpha=0.25)

    ir = h4["irony_groups"]
    lg = h4["length_groups"]
    buf_items = [
        (f"Review Séria\n(n={ir[0]['n']:,})", ir[0]["ad_hominem_pct"], C["work"], C["work_txt"]),
        (f"Ironia / Meme\n(n={ir[1]['n']:,})", ir[1]["ad_hominem_pct"], C["green"], C["green_txt"]),
        (f"Curta (<25 pal.)\n(n={lg[0]['n']:,})", lg[0]["ad_hominem_pct"], C["work"], C["work_txt"]),
        (f"Longa (≥100 pal.)\n(n={lg[2]['n']:,})", lg[2]["ad_hominem_pct"], C["green"], C["green_txt"]),
    ]
    x10b = np.arange(len(buf_items))
    ax2.bar(x10b, [b[1] for b in buf_items], width=0.52, color=[b[2] for b in buf_items])
    for i, (_, v, _, tc) in enumerate(buf_items):
        ax2.text(i, v + 0.2, f"{v:.1f}%", ha="center", fontsize=8.8, fontweight="bold", color=tc)
    ax2.set_xticks(x10b)
    ax2.set_xticklabels([b[0] for b in buf_items], fontsize=8.4)
    ax2.set_ylabel("% Threads c/ Ad Hominem")
    ax2.set_ylim(0, max(b[1] for b in buf_items) * 1.28)
    ax2.set_title("B) Amortecedores: Humor e Crítica Fundamentada")
    ax2.grid(axis="y", alpha=0.25)
    save_clean(fig, REPORT_FIGS_DIR / "fig10_contagion_irony_and_length.png")


if __name__ == "__main__":
    res = compute_all_stats()
    print(json.dumps(res["corpus_composition"], indent=2, ensure_ascii=False))
    print("\n--- OVERVIEW ---")
    print(json.dumps(res["overview"], indent=2, ensure_ascii=False))
    print("\n--- MULTIVARIATE LOGISTIC REGRESSION ---")
    print(json.dumps(res["multivariate_logistic_regression"], indent=2, ensure_ascii=False))
    print("\n--- SERIAL HATERS ---")
    print(json.dumps(res["user_profile_serial_haters"], indent=2, ensure_ascii=False))
    print("\n--- PILOT AGREEMENT ---")
    print(json.dumps(res["pilot_multimodel_agreement"], indent=2, ensure_ascii=False))
