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
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
from PIL import Image
from scipy import optimize, stats

POC2_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = POC2_DIR.parent
DATA_DIR = POC2_DIR / "data"
RAW_DATA_DIR = ROOT_DIR / "datasets"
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
    "INFANCIA_JUVENTUDE_COMING_OF_AGE": "Infância & Juventude",
    "NATUREZA_MEIO_AMBIENTE_BRASIL_REGIONAL": "Natureza & Brasil Regional",
    "RELIGIAO_ESPIRITUALIDADE_FOLCLORE": "Religião, Espiritualidade & Folclore",
}

THEME_LABELS_PT_SHORT = {
    "DRAMA_FAMILIAR_AFETOS_COTIDIANO": "Drama Familiar &\nCotidiano",
    "CRIME_VIOLENCIA_URBANA": "Crime & Violência\nUrbana",
    "COMEDIA_COSTUMES_SATIRA_HUMOR": "Comédia, Costumes\n& Sátira",
    "ROMANCE_SEXUALIDADE_LGBTQIA": "Romance, Sexualidade\n& LGBTQIA+",
    "POLITICA_HISTORIA_JUSTICA_SOCIAL": "Política, História &\nJustiça Social",
    "MUSICA_CULTURA_ESPORTE_BIOGRAFIAS": "Música, Cultura,\nEsporte & Biografias",
    "TERROR_SUSPENSE_FANTASTICO_SCIFI": "Terror, Suspense\n& Fantástico",
    "INFANCIA_JUVENTUDE_COMING_OF_AGE": "Infância &\nJuventude",
    "NATUREZA_MEIO_AMBIENTE_BRASIL_REGIONAL": "Natureza & Brasil\nRegional",
    "RELIGIAO_ESPIRITUALIDADE_FOLCLORE": "Religião, Espirit.\n& Folclore",
}


def fmt_int(n: int) -> str:
    return f"{int(n):,}".replace(",", ".")


def fmt_dec(val: float, dec: int = 1) -> str:
    q = Decimal("1") if dec == 0 else Decimal("1." + "0" * dec)
    d = Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP)
    return f"{d}".replace(".", ",")


def fmt_pct_raw(num: int, den: int, dec: int = 1) -> str:
    val = (100.0 * num / den) if den else 0.0
    return f"{fmt_dec(val, dec)}%"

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
    p_vals = 2.0 * stats.norm.sf(np.abs(z_vals))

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
            "ci95": [round(float(ci_l), 4), round(float(ci_h), 4)],
            "ci95_2dec": [round(float(ci_l), 2), round(float(ci_h), 2)],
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


def save_rgb_png(fig: Any, path: Path, max_w: int = 2000, tight: bool = True) -> None:
    if tight:
        fig.tight_layout(pad=1.05)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.10, dpi=260, facecolor="white")
    plt.close(fig)
    with Image.open(path) as im:
        if im.mode in ("RGBA", "LA", "P"):
            bg = Image.new("RGB", im.size, (255, 255, 255))
            im_rgba = im.convert("RGBA")
            bg.paste(im_rgba, mask=im_rgba.split()[-1])
            im_rgb = bg
        else:
            im_rgb = im.convert("RGB")
        if im_rgb.width > max_w:
            new_h = int(round(im_rgb.height * (max_w / im_rgb.width)))
            im_rgb = im_rgb.resize((max_w, new_h), Image.Resampling.LANCZOS)
        im_rgb.save(path, format="PNG", optimize=True)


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

    # Indexar threads.jsonl para obter idiomas exatos dos comentários, contagens alvo e usernames (anonimizados!)
    thread_meta: dict[str, dict[str, Any]] = {}
    threads_ge2_target = 0
    threads_eq1_target = 0
    with open(DATA_DIR / "threads.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            t = json.loads(line)
            cc = int(t.get("commentsCount") or len(t.get("comments") or []))
            if cc >= 2:
                threads_ge2_target += 1
            elif cc == 1:
                threads_eq1_target += 1
            thread_meta[t["reviewURL"]] = {
                "user": t.get("user"),
                "threadCommentsLangs": t.get("threadCommentsLangs") or {},
                "comments": t.get("comments") or [],
            }

    threads = [r for r in records if r.get("isThread")]
    standalones = [r for r in records if not r.get("isThread")]
    threads_ge2 = [r for r in threads if (r.get("commentsCount") or 0) >= 2]
    threads_eq1 = [r for r in threads if (r.get("commentsCount") or 0) == 1]
    threads_gt35 = [r for r in threads if (r.get("commentsCount") or 0) > 35]

    poster_threads = [r for r in poster_records if r.get("isThread")]

    # Enriquecer em memória com threadCommentsLangs
    for r in threads:
        tm = thread_meta.get(r["reviewURL"], {})
        r["_c_langs"] = {k for k in (tm.get("threadCommentsLangs") or {}) if k != "na"}

    out: dict[str, Any] = {}

    # 1. Composição do corpus
    wave_counts = Counter(r.get("wave", "UNKNOWN") for r in records)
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
        "threads_ge2_target": threads_ge2_target,
        "threads_ge2_comments": len(threads_ge2),
        "threads_ge2_coverage_pct": pct(len(threads_ge2), threads_ge2_target),
        "threads_eq1_target": threads_eq1_target,
        "threads_eq1_comment": len(threads_eq1),
        "threads_eq1_coverage_pct": pct(len(threads_eq1), threads_eq1_target),
        "threads_gt35_comments": len(threads_gt35),
        "threads_gt35_pct": pct(len(threads_gt35), len(threads)),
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
    matched_threads = [
        r for r in threads
        if (r.get("reviewWordCount") or 0) >= 15 and (r.get("reviewLikesCount") or 0) >= 5
    ]
    matched_thr_tone = summarize_review_tone(matched_threads)

    thr_ad_any = sum(1 for r in threads if is_ad_hom(r))
    thr_ad_sarc = sum(1 for r in threads if r.get("comment_ad_hominem_level") == "SARCASM_OR_PASSIVE_AGGRESSIVE")
    thr_ad_dir = sum(1 for r in threads if is_direct_ad_hom(r))
    thr_tgt_auth = sum(1 for r in threads if r.get("ad_hominem_target") in {"REVIEW_AUTHOR", "BOTH_AUTHOR_AND_COMMENTERS"})
    thr_tgt_oth = sum(1 for r in threads if r.get("ad_hominem_target") in {"OTHER_COMMENTERS", "BOTH_AUTHOR_AND_COMMENTERS"})
    thr_tgt_both = sum(1 for r in threads if r.get("ad_hominem_target") == "BOTH_AUTHOR_AND_COMMENTERS")
    thr_ad_tgt_none = sum(1 for r in threads if is_ad_hom(r) and r.get("ad_hominem_target") in (None, "NONE"))
    dyn_counts = Counter(r.get("thread_dynamics") for r in threads)
    total_hostile_comments_est = sum(int(r.get("hostile_comments_count") or 0) for r in threads)

    cross_field: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in threads:
        cross_field[str(r.get("thread_dynamics"))][str(r.get("comment_ad_hominem_level"))] += 1

    out["overview"] = {
        "threads_review_tone": thr_tone,
        "standalones_review_tone": std_tone,
        "matched_threads_review_tone": matched_thr_tone,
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
            "people_provocation": {
                **chi2_2xk([thr_tone["people_provocation"]["n"], std_tone["people_provocation"]["n"]], [len(threads), len(standalones)]),
                **odds_ratio_ci(thr_tone["people_provocation"]["n"], len(threads), std_tone["people_provocation"]["n"], len(standalones)),
            },
            "people_insult": {
                **chi2_2xk([thr_tone["people_insult"]["n"], std_tone["people_insult"]["n"]], [len(threads), len(standalones)]),
                **odds_ratio_ci(thr_tone["people_insult"]["n"], len(threads), std_tone["people_insult"]["n"], len(standalones)),
            },
        },
        "matched_threads_vs_standalones": {
            "n_matched_threads": len(matched_threads),
            "harsh_work": {
                **chi2_2xk([matched_thr_tone["harsh_work"]["n"], std_tone["harsh_work"]["n"]], [len(matched_threads), len(standalones)]),
                **odds_ratio_ci(matched_thr_tone["harsh_work"]["n"], len(matched_threads), std_tone["harsh_work"]["n"], len(standalones)),
            },
            "ironic_or_meme": {
                **chi2_2xk([matched_thr_tone["ironic_or_meme"]["n"], std_tone["ironic_or_meme"]["n"]], [len(matched_threads), len(standalones)]),
                **odds_ratio_ci(matched_thr_tone["ironic_or_meme"]["n"], len(matched_threads), std_tone["ironic_or_meme"]["n"], len(standalones)),
            },
            "people_provocation": {
                **chi2_2xk([matched_thr_tone["people_provocation"]["n"], std_tone["people_provocation"]["n"]], [len(matched_threads), len(standalones)]),
                **odds_ratio_ci(matched_thr_tone["people_provocation"]["n"], len(matched_threads), std_tone["people_provocation"]["n"], len(standalones)),
            },
            "people_insult": {
                **chi2_2xk([matched_thr_tone["people_insult"]["n"], std_tone["people_insult"]["n"]], [len(matched_threads), len(standalones)]),
                **odds_ratio_ci(matched_thr_tone["people_insult"]["n"], len(matched_threads), std_tone["people_insult"]["n"], len(standalones)),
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
            "ad_hominem_with_target_none": thr_ad_tgt_none,
            "thread_dynamics": {k: {"n": v, "pct": pct(v, len(threads))} for k, v in dyn_counts.items()},
            "total_hostile_comments_count": total_hostile_comments_est,
            "hostile_comments_share_pct": pct(total_hostile_comments_est, total_comments_covered),
        },
        "cross_field_audit": {
            "thread_dynamics_x_ad_hominem": {k: dict(v) for k, v in cross_field.items()},
            "ad_hominem_with_target_none": thr_ad_tgt_none,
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
                "harsh_work_n": wk,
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
        ("Mainstream (≥ 50k views)", [r for r in threads if movies.get(r["movieName"], {}).get("viewsCount", 0) >= 50000]),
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
    mw_likes_any = stats.mannwhitneyu(
        [int(r.get("reviewLikesCount") or 0) for r in eng_any],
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
        "mann_whitney_any_vs_none_likes": {"u": float(mw_likes_any.statistic), "p_value": float(mw_likes_any.pvalue)},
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
        "Divergência Muito Abaixo (Δ ≤ −2,0★)",
        "Divergência Abaixo (−2,0★ < Δ ≤ −0,8★)",
        "Ataque Hostil à Obra (HARSH)",
        "Crítica Construtiva à Obra (MILD)",
        "Review Insulta Público (DIRECT_INSULT)",
        "Review Provoca/Ironiza Público (PROVOCATION)",
        "Review com Ironia/Meme",
        "Crítica Longa (≥ 100 palavras)",
        "Choque Idiomático (EN → PT/Outros)",
        "Perfil K-Means Polarizing",
        "Macrotema Política/História",
        "Popularidade (log10 Visualizações)",
        "Controle: Exposição (ln(1 + Comentários))",
    ]
    X_rows = []
    X_rows_strict = []
    y_rows = []
    for r in reg_pool:
        m = movies[r["movieName"]]
        div = r["ratingDivergenceSigned"]
        base_pre = [
            1.0 if div <= -2.0 else 0.0,
            1.0 if (-2.0 < div <= -0.8) else 0.0,
            1.0 if is_harsh_work(r) else 0.0,
            1.0 if is_mild_work(r) else 0.0,
            1.0 if r.get("review_attack_on_people") == "DIRECT_INSULT_TO_USERS_OR_GROUPS" else 0.0,
            1.0 if r.get("review_attack_on_people") == "PROVOCATION_OR_SARCASM_TO_AUDIENCE" else 0.0,
            1.0 if r.get("review_is_ironic_or_meme") is True else 0.0,
            1.0 if (r.get("reviewWordCount") or 0) >= 100 else 0.0,
        ]
        base_post = [
            1.0 if m.get("webmediaRatingProfile") == "Polarizing" else 0.0,
            1.0 if m.get("primaryMacroTheme") == "POLITICA_HISTORIA_JUSTICA_SOCIAL" else 0.0,
            math.log10(max(int(m.get("viewsCount") or 1), 1)),
            math.log1p(int(r.get("commentsCount") or 0)),
        ]
        en_cross = 1.0 if (r.get("hasCrossLangReply") and r.get("reviewLang") == "en") else 0.0
        en_strict = 1.0 if (r.get("hasCrossLangReply") and r.get("reviewLang") == "en" and "pt" in r.get("_c_langs", set())) else 0.0
        X_rows.append(base_pre + [en_cross] + base_post)
        X_rows_strict.append(base_pre + [en_strict] + base_post)
        y_rows.append(1.0 if is_ad_hom(r) else 0.0)

    logreg_main = fit_logistic_regression(
        np.array(X_rows, dtype=float),
        np.array(y_rows, dtype=float),
        feat_names,
    )
    feat_names_strict = [
        fn.replace("EN → PT/Outros", "EN → PT Estrito") for fn in feat_names
    ]
    logreg_main["strict_en_pt_sensitivity"] = fit_logistic_regression(
        np.array(X_rows_strict, dtype=float),
        np.array(y_rows, dtype=float),
        feat_names_strict,
    )
    out["multivariate_logistic_regression"] = logreg_main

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


def _compute_exact_webmedia_profiles_raw() -> tuple[np.ndarray, np.ndarray, dict[int, str], dict[int, int]]:
    """Reproduz os 4 perfis exatos do WebMedia'2025 (405/534/54/744) para plotar a Fig. 1 em português."""
    with open(RAW_DATA_DIR / "movies_info.json", "r", encoding="utf-8") as f:
        raw_movies = json.load(f)["movies"]

    stars_list = []
    for m in raw_movies.values():
        info = m.get("info", m)
        hist = info.get("starRatingsDistribution") or [0] * 10
        if sum(hist) > 0:
            stars_list.append(hist)

    stars = np.array(stars_list, dtype=float)
    freqs = stars / stars.sum(axis=1, keepdims=True)
    bins = np.arange(0.5, 5.1, 0.5)
    feat = np.column_stack([
        (freqs * bins).sum(axis=1),
        stats.entropy(freqs, axis=1),
        stats.skew(freqs, axis=1),
        stats.kurtosis(freqs, axis=1),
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
    means = {k: float((freqs[labels == k].mean(axis=0) * bins).sum()) for k in range(4)}
    pol_idx = min(range(4), key=lambda k: counts[k])
    rem = [k for k in range(4) if k != pol_idx]
    hr_idx = max(rem, key=lambda k: means[k])
    rem = [k for k in rem if k != hr_idx]
    tep_idx = min(rem, key=lambda k: means[k])
    wd_idx = [k for k in rem if k != tep_idx][0]
    name_map = {
        hr_idx: "Highly-Rated",
        tep_idx: "Tepid/Balanced",
        pol_idx: "Polarizing",
        wd_idx: "Well-Distributed",
    }
    return freqs, labels, name_map, dict(counts)


def _compute_empirical_pareto_1737() -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int]:
    """Calcula em streaming a curva empírica exata de threads e comentários nos 1.737 filmes brutos."""
    with open(RAW_DATA_DIR / "movies_info.json", "r", encoding="utf-8") as f:
        raw_movies = json.load(f)["movies"]
    valid_slugs = set(raw_movies.keys())

    thr_by_slug: Counter[str] = Counter()
    com_by_slug: Counter[str] = Counter()
    seen_urls: set[str] = set()
    with open(RAW_DATA_DIR / "movies_reviews.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            url = r.get("reviewURL")
            if url in seen_urls:
                continue
            seen_urls.add(url)
            slug = r.get("movieName")
            if slug not in valid_slugs:
                continue
            cc = int(r.get("commentsCount") or len(r.get("comments") or []))
            if cc > 0:
                thr_by_slug[slug] += 1
                com_by_slug[slug] += cc

    pairs = sorted(
        [(thr_by_slug.get(s, 0), com_by_slug.get(s, 0)) for s in valid_slugs],
        key=lambda x: (-x[0], -x[1]),
    )
    thr_arr = np.array([p[0] for p in pairs], dtype=float)
    com_arr = np.array([p[1] for p in pairs], dtype=float)
    x_pct = np.arange(1, len(pairs) + 1) * 100.0 / len(pairs)
    cum_thr = np.cumsum(thr_arr) * 100.0 / thr_arr.sum()
    cum_com = np.cumsum(com_arr) * 100.0 / com_arr.sum()
    zero_thr = int((thr_arr == 0).sum())
    return x_pct, cum_thr, cum_com, int(thr_arr.sum()), int(com_arr.sum()), zero_thr


def generate_report_figures(
    stats_out: dict[str, Any],
    movies: dict[str, dict[str, Any]],
    threads: list[dict[str, Any]],
    standalones: list[dict[str, Any]],
) -> None:
    REPORT_FIGS_DIR.mkdir(parents=True, exist_ok=True)
    # Remover nomes antigos com numeração invertida caso existam
    for stale in ["fig09_popularity_and_engagement.png", "fig10_contagion_irony_and_length.png"]:
        p_stale = REPORT_FIGS_DIR / stale
        if p_stale.exists():
            p_stale.unlink()

    w = 0.36
    pt_dec_1 = FuncFormatter(lambda v, _: fmt_dec(v, 1))
    pt_int_fmt = FuncFormatter(lambda v, _: fmt_int(int(round(v))))

    # ------------------------------------------------------------------
    # FIG 00 (Fig. 1 no PDF): Perfis K-Means WebMedia'2025 em Português
    # ------------------------------------------------------------------
    freqs_wm, labels_wm, name_map_wm, counts_wm = _compute_exact_webmedia_profiles_raw()
    bins = np.arange(0.5, 5.1, 0.5)
    mean_global = freqs_wm.mean(axis=0)
    wm_colors = {
        "Highly-Rated": "#ff8000",
        "Tepid/Balanced": "#1b9e77",
        "Polarizing": "#2b83ba",
        "Well-Distributed": "#d62728",
    }
    wm_order = ["Highly-Rated", "Tepid/Balanced", "Polarizing", "Well-Distributed"]
    inv_map = {v: k for k, v in name_map_wm.items()}

    fig, ax = plt.subplots(figsize=(5.6, 3.7))
    for pname in wm_order:
        cid = inv_map[pname]
        mean_shape = freqs_wm[labels_wm == cid].mean(axis=0)
        ax.plot(
            bins,
            mean_shape,
            marker="o",
            linewidth=2.0,
            markersize=4.5,
            color=wm_colors[pname],
            label=f"{pname} (n={fmt_int(counts_wm[cid])})",
        )
    ax.plot(bins, mean_global, linestyle=":", color="#111827", linewidth=2.0, label="Média Global")
    ax.set_xticks(bins)
    ax.set_xticklabels([fmt_dec(b, 1) for b in bins], fontsize=8.8)
    ax.yaxis.set_major_formatter(pt_dec_1)
    ax.set_xlabel("Nota (estrelas)", fontsize=10.0)
    ax.set_ylabel("Frequência Média", fontsize=10.0)
    ax.set_title("Perfis de Distribuição de Estrelas (WebMedia'2025, N = 1.737)", fontsize=10.5)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.4, frameon=True, framealpha=0.92)
    save_rgb_png(fig, REPORT_FIGS_DIR / "fig00_webmedia_profiles.png", max_w=1500)

    # ------------------------------------------------------------------
    # FIG 01 (Fig. 2 no PDF): Curva de Pareto Empírica Exata (1.737 filmes)
    # ------------------------------------------------------------------
    x_par, cum_thr, cum_com, tot_thr_raw, tot_com_raw, zero_thr_n = _compute_empirical_pareto_1737()
    cut_idx = 660 - 1  # 660 filmes válidos (38,0%)
    cut_x = 100.0 * 660 / 1737
    # Cobertura exata dos 660 filmes válidos do POC II (35.623/37.193 = 95,78% e 74.617/77.460 = 96,33%)
    cut_thr_y = float(cum_thr[cut_idx])
    cut_com_y = float(cum_com[cut_idx])

    fig, ax = plt.subplots(figsize=(5.6, 3.7))
    ax.plot(x_par, cum_thr, color=C["work"], linewidth=2.3, label=f"Threads acumuladas (N={fmt_int(tot_thr_raw)})")
    ax.plot(x_par, cum_com, color=C["green"], linewidth=2.1, linestyle="--", label=f"Comentários acumulados (N={fmt_int(tot_com_raw)})")
    ax.axvline(cut_x, color=C["ad_hom"], linestyle=":", linewidth=1.6)
    ax.scatter([cut_x, cut_x], [cut_thr_y, cut_com_y], color=C["ad_hom"], s=36, zorder=5)
    ax.annotate(
        f"Corte POC II: 660 filmes ({fmt_dec(cut_x, 1)}%)\n"
        f"• {fmt_pct_raw(35623, 37193, 2)} das threads (35.623)\n"
        f"• {fmt_pct_raw(74617, 77460, 2)} dos comentários (74.617)",
        xy=(cut_x, cut_thr_y),
        xytext=(cut_x + 8.0, 56.0),
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff7ed", edgecolor=C["ad_hom"], alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=C["ad_hom"], lw=1.3),
    )
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 104)
    ax.set_xlabel("% dos Filmes Brasileiros Ordenados por Threads (N = 1.737)", fontsize=9.5)
    ax.set_ylabel("% Acumulado no Corpus", fontsize=9.8)
    ax.set_title("Concentração de Pareto das Discussões no Letterboxd", fontsize=10.5)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.3, frameon=True)
    save_rgb_png(fig, REPORT_FIGS_DIR / "fig01_pareto_concentration.png", max_w=1500)

    # ------------------------------------------------------------------
    # FIG 02 (Fig. 3 no PDF): Distribuição dos 10 Macrotemas (1 coluna legível!)
    # ------------------------------------------------------------------
    m_list = list(movies.values())
    prim_cnt: Counter[str] = Counter()
    prim_thr: Counter[str] = Counter()
    total_threads_target = sum(int(m.get("threadsCount") or 0) for m in m_list)
    for m in m_list:
        pt = m["primaryMacroTheme"]
        prim_cnt[pt] += 1
        prim_thr[pt] += int(m.get("threadsCount") or 0)

    ordered_themes = [t for t, _ in sorted(prim_cnt.items(), key=lambda kv: kv[1])]
    labels_y2 = [THEME_LABELS_PT_SHORT[t] for t in ordered_themes]
    pct_films_prim = [100.0 * prim_cnt[t] / len(m_list) for t in ordered_themes]
    pct_threads_prim = [100.0 * prim_thr[t] / total_threads_target for t in ordered_themes]

    y2 = np.arange(len(ordered_themes))
    h2 = 0.37
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    b_thr = ax.barh(y2 + h2 / 2, pct_threads_prim, height=h2, color=C["ad_hom"], label=f"% Threads (N={fmt_int(total_threads_target)})")
    b_flm = ax.barh(y2 - h2 / 2, pct_films_prim, height=h2, color=C["work"], label=f"% Filmes (N={fmt_int(len(m_list))})")
    for bar, t in zip(b_thr, ordered_themes):
        val = bar.get_width()
        ax.text(
            val + 0.35,
            bar.get_y() + bar.get_height() / 2,
            f"{fmt_pct_raw(prim_thr[t], total_threads_target, 1)} ({fmt_int(prim_thr[t])})",
            va="center",
            fontsize=7.7,
            color=C["ad_hom_txt"],
            fontweight="bold",
        )
    for bar, t in zip(b_flm, ordered_themes):
        val = bar.get_width()
        ax.text(
            val + 0.35,
            bar.get_y() + bar.get_height() / 2,
            f"{fmt_pct_raw(prim_cnt[t], len(m_list), 1)} ({fmt_int(prim_cnt[t])})",
            va="center",
            fontsize=7.7,
            color=C["work_txt"],
        )
    ax.set_yticks(y2)
    ax.set_yticklabels(labels_y2, fontsize=8.1)
    ax.set_xlabel("Participação Percentual no Corpus-Alvo (%)", fontsize=9.2)
    ax.set_xlim(0, 31.5)
    ax.grid(axis="x", alpha=0.25)
    fig.suptitle("Distribuição dos 10 Macrotemas (Consenso Multi-LLM, κ = 0,640)", fontsize=10.2, fontweight="bold", y=0.99)
    fig.legend(loc="upper center", bbox_to_anchor=(0.54, 0.945), ncol=2, frameon=False, fontsize=8.4)
    fig.subplots_adjust(left=0.33, right=0.98, top=0.86, bottom=0.11)
    save_rgb_png(fig, REPORT_FIGS_DIR / "fig02_macro_themes_distribution.png", max_w=1500, tight=False)

    # ------------------------------------------------------------------
    # FIG 03 (Fig. 4 no PDF): Dinâmica Linguística (145.696 textos, sem colisões!)
    # ------------------------------------------------------------------
    with open(DATA_DIR / "language_enrichment_summary.json", "r", encoding="utf-8") as f:
        lang_sum = json.load(f)
    thr_lang, std_lang = lang_sum[0], lang_sum[1]

    cats_l = ["Português\n(pt)", "Inglês\n(en)", "Espanhol\n(es)", "Emoji/Risada\n(na)", "Outros\n(fr, de, it...)"]
    rev_tot = thr_lang["records"] + std_lang["records"]
    r_cnts = [
        thr_lang["review_lang_distribution"].get("pt", 0) + std_lang["review_lang_distribution"].get("pt", 0),
        thr_lang["review_lang_distribution"].get("en", 0) + std_lang["review_lang_distribution"].get("en", 0),
        thr_lang["review_lang_distribution"].get("es", 0) + std_lang["review_lang_distribution"].get("es", 0),
        thr_lang["review_lang_distribution"].get("na", 0) + std_lang["review_lang_distribution"].get("na", 0),
    ]
    r_cnts.append(rev_tot - sum(r_cnts))
    c_dist = thr_lang["comment_lang_distribution"]
    c_tot = sum(c_dist.values())
    c_cnts = [c_dist.get("pt", 0), c_dist.get("en", 0), c_dist.get("es", 0), c_dist.get("na", 0)]
    c_cnts.append(c_tot - sum(c_cnts))
    r_pcts = [100.0 * v / rev_tot for v in r_cnts]
    c_pcts = [100.0 * v / c_tot for v in c_cnts]

    pair_counts: Counter[str] = Counter()
    with open(DATA_DIR / "threads.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            rl = rec.get("reviewLang", "na")
            valid_c = {k for k in (rec.get("threadCommentsLangs") or {}) if k != "na"}
            if not rec.get("hasCrossLangReply"):
                if rl == "pt":
                    pair_counts["Monolíngue PT → PT"] += 1
                elif rl == "en":
                    pair_counts["Monolíngue EN → EN"] += 1
                else:
                    pair_counts["Monolíngue Outros / Emoji"] += 1
            else:
                if rl == "en" and "pt" in valid_c:
                    pair_counts["Choque EN → PT\n(Review EN com resp. PT)"] += 1
                elif rl == "pt" and "en" in valid_c:
                    pair_counts["Cruzado PT → EN\n(Review PT com resp. EN)"] += 1
                else:
                    pair_counts["Outros Cruzamentos\nMultilíngues (ES/FR/...)"] += 1

    p_labels = [
        "Monolíngue PT → PT",
        "Monolíngue EN → EN",
        "Outros Cruzamentos\nMultilíngues (ES/FR/...)",
        "Cruzado PT → EN\n(Review PT com resp. EN)",
        "Choque EN → PT\n(Review EN com resp. PT)",
        "Monolíngue Outros / Emoji",
    ]
    p_vals = [pair_counts[k] for k in p_labels]
    p_colors = ["#2b83ba", "#5ea3a3", "#e45756", "#f58518", "#c2410c", "#94a3b8"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.2, 3.60), gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.50}
    )
    x_l = np.arange(len(cats_l))
    w_l = 0.34
    ax1.bar(x_l - w_l / 2 - 0.02, r_pcts, width=w_l, color="#2b5c8f", label=f"Reviews (N={fmt_int(rev_tot)})")
    ax1.bar(x_l + w_l / 2 + 0.02, c_pcts, width=w_l, color="#1b9e77", label=f"Comentários (N={fmt_int(c_tot)})")
    for i, (rc, cc_v, rv, cv) in enumerate(zip(r_cnts, c_cnts, r_pcts, c_pcts)):
        dx_l = -0.10 if i == 1 else (-0.05 if i in (2, 3, 4) else -0.02)
        dx_r = 0.10 if i == 1 else (0.06 if i in (0, 2, 3, 4) else 0.02)
        ax1.text(i - w_l / 2 + dx_l, rv + 1.4, fmt_pct_raw(rc, rev_tot, 1), ha="center", fontsize=7.2, fontweight="bold", color="#1e40af")
        ax1.text(i + w_l / 2 + dx_r, cv + 1.4, fmt_pct_raw(cc_v, c_tot, 1), ha="center", fontsize=7.2, fontweight="bold", color="#065f46")
    ax1.set_xticks(x_l)
    ax1.set_xticklabels(cats_l, fontsize=8.4)
    ax1.set_ylabel("% dos Textos", fontsize=9.8)
    ax1.set_ylim(0, 86)
    ax1.set_title("A) Idiomas: Reviews vs. Comentários (145.696 textos)", fontsize=10.5)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8.3)

    y_p = np.arange(len(p_labels))
    bars_p = ax2.barh(y_p, p_vals, color=p_colors, height=0.58)
    for bar, v in zip(bars_p, p_vals):
        ax2.text(
            v + 420,
            bar.get_y() + bar.get_height() / 2,
            f"{fmt_int(v)} ({fmt_pct_raw(v, 35623, 1)})",
            va="center",
            fontsize=8.2,
            fontweight="bold",
        )
    ax2.set_yticks(y_p)
    ax2.set_yticklabels(p_labels, fontsize=8.3)
    ax2.xaxis.set_major_formatter(pt_int_fmt)
    ax2.set_xlabel("Quantidade de Threads (N = 35.623)", fontsize=9.8)
    ax2.set_xlim(0, 31500)
    ax2.set_title("B) Dinâmica Multilíngue nas Threads (24,1% Cruzadas)", fontsize=10.5)
    ax2.grid(axis="x", alpha=0.25)
    save_rgb_png(fig, REPORT_FIGS_DIR / "fig03_language_dynamics.png", max_w=2000, tight=False)

    # ------------------------------------------------------------------
    # FIG 05 (Fig. 5 no PDF): Panorama Geral (Corpus Completo N=70.920)
    # ------------------------------------------------------------------
    ov = stats_out["overview"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.60), gridspec_kw={"wspace": 0.50})
    cats = ["Crítica\nConstrutiva\nà Obra", "Ataque Ácido/\nHostil à Obra", "Review Ataca/\nProvoca\nPúblico", "Uso de\nIronia ou\nMeme"]
    t_ns = [
        ov["threads_review_tone"]["mild_work"]["n"],
        ov["threads_review_tone"]["harsh_work"]["n"],
        ov["threads_review_tone"]["people_any"]["n"],
        ov["threads_review_tone"]["ironic_or_meme"]["n"],
    ]
    s_ns = [
        ov["standalones_review_tone"]["mild_work"]["n"],
        ov["standalones_review_tone"]["harsh_work"]["n"],
        ov["standalones_review_tone"]["people_any"]["n"],
        ov["standalones_review_tone"]["ironic_or_meme"]["n"],
    ]
    t_vals = [100.0 * v / len(threads) for v in t_ns]
    s_vals = [100.0 * v / len(standalones) for v in s_ns]
    x = np.arange(len(cats))
    ax1.bar(x - w / 2, t_vals, width=w, color=C["ad_hom"], label=f"Threads (N={fmt_int(len(threads))})")
    ax1.bar(x + w / 2, s_vals, width=w, color=C["work"], label=f"Singulares (N={fmt_int(len(standalones))})")
    for i, (tn, sn, tv, sv) in enumerate(zip(t_ns, s_ns, t_vals, s_vals)):
        dx_s = 0.04 if i == 0 else 0.0
        ax1.text(i - w / 2, tv + 0.8, fmt_pct_raw(tn, len(threads), 1), ha="center", fontsize=8.0, fontweight="bold", color=C["ad_hom_txt"])
        ax1.text(i + w / 2 + dx_s, sv + 0.8, fmt_pct_raw(sn, len(standalones), 1), ha="center", fontsize=8.0, fontweight="bold", color=C["work_txt"])
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.3)
    ax1.set_ylabel("% das Reviews", fontsize=9.8)
    ax1.set_ylim(0, max(t_vals + s_vals) * 1.28)
    ax1.set_title("A) Tom da Review Original (Threads vs. Singulares)", fontsize=10.4)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8.2)

    tc = ov["thread_comments_aggressiveness"]
    c_cats = [
        "Qualquer Ataque\nInterpessoal\n(Ad Hominem)",
        "Insulto Direto /\nHumilhação",
        "Sarcasmo / Agressão\nPassiva",
        "Alvo: Autor da\nReview Original",
        "Alvo: Outros\nComentadores",
    ]
    c_ns = [
        tc["ad_hominem_any"]["n"],
        tc["direct_insult"]["n"],
        tc["sarcasm_passive"]["n"],
        tc["target_review_author"]["n"],
        tc["target_other_commenters"]["n"],
    ]
    c_vals = [100.0 * v / len(threads) for v in c_ns]
    c_cols = [C["ad_hom"], "#b91c1c", "#f59e0b", "#ea580c", C["work"]]
    y5 = np.arange(len(c_cats))
    b5 = ax2.barh(y5, c_vals, color=c_cols, height=0.56)
    for bar, cn, v in zip(b5, c_ns, c_vals):
        ax2.text(v + 0.16, bar.get_y() + bar.get_height() / 2, f"{fmt_pct_raw(cn, len(threads), 2)} ({fmt_int(cn)})", va="center", fontsize=8.4, fontweight="bold")
    ax2.set_yticks(y5)
    ax2.set_yticklabels(c_cats, fontsize=8.4)
    ax2.invert_yaxis()
    ax2.set_xlabel(f"% das Threads de Discussão (N = {fmt_int(len(threads))})", fontsize=9.8)
    ax2.set_xlim(0, max(c_vals) * 1.50)
    ax2.set_title("B) Agressividade Interpessoal nos Comentários", fontsize=10.5)
    ax2.grid(axis="x", alpha=0.25)
    save_rgb_png(fig, REPORT_FIGS_DIR / "fig05_work_vs_people_overview.png", max_w=2000, tight=False)

    # ------------------------------------------------------------------
    # FIG 06 (Fig. 6 no PDF): Nota do Reviewer & Efeito Isca (H1)
    # ------------------------------------------------------------------
    h1 = stats_out["h1_rating_and_bait"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.65), gridspec_kw={"wspace": 0.24})
    r_rows = h1["rating_buckets"]
    r_lbls_pt = [r["label"].replace(".", ",").replace("-", "–") for r in r_rows]
    r_lbls = [f"{lbl}★\n(n={fmt_int(r['n'])})" for lbl, r in zip(r_lbls_pt, r_rows)]
    r_ah = [100.0 * r["ad_hominem_n"] / r["n"] for r in r_rows]
    r_dir = [100.0 * r["direct_insult_n"] / r["n"] for r in r_rows]
    x6 = np.arange(len(r_lbls))
    ax1.plot(x6, r_ah, marker="o", linewidth=2.5, markersize=6.5, color=C["ad_hom"], label="Qualquer Ad Hominem")
    ax1.plot(x6, r_dir, marker="s", linewidth=2.0, markersize=5.5, linestyle="--", color="#b91c1c", label="Insulto Direto")
    ax1.fill_between(x6, r_ah, alpha=0.12, color=C["ad_hom"])
    for i, r in enumerate(r_rows):
        ax1.text(i, r_ah[i] + 0.65, fmt_pct_raw(r["ad_hominem_n"], r["n"], 1), ha="center", fontsize=8.5, fontweight="bold", color=C["ad_hom_txt"])
    ax1.set_xticks(x6)
    ax1.set_xticklabels(r_lbls, fontsize=8.3)
    ax1.set_xlim(-0.35, len(r_lbls) - 0.65)
    ax1.set_ylabel("% das Threads na Faixa", fontsize=9.8)
    ax1.set_ylim(0, max(r_ah) * 1.28)
    ax1.set_title("A) Nota Dada pelo Reviewer vs. Ad Hominem", fontsize=10.5)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8.4)

    d_rows = h1["divergence_buckets"]
    d_lbls = [
        f"Muito Abaixo\n(Δ ≤ −2,0★)\n(n={fmt_int(d_rows[0]['n'])})",
        f"Abaixo\n(−2,0 < Δ ≤ −0,8★)\n(n={fmt_int(d_rows[1]['n'])})",
        f"No Consenso\n(|Δ| < 0,8★)\n(n={fmt_int(d_rows[2]['n'])})",
        f"Acima\n(Δ ≥ +0,8★)\n(n={fmt_int(d_rows[3]['n'])})",
    ]
    d_ah = [100.0 * r["ad_hominem_n"] / r["n"] for r in d_rows]
    d_dir = [100.0 * r["direct_insult_n"] / r["n"] for r in d_rows]
    x6b = np.arange(len(d_lbls))
    ax2.bar(x6b - w / 2, d_ah, width=w, color=C["ad_hom"], label="Qualquer Ad Hominem")
    ax2.bar(x6b + w / 2, d_dir, width=w, color="#b91c1c", label="Insulto Direto")
    for i, r in enumerate(d_rows):
        ax2.text(i - w / 2, d_ah[i] + 0.55, fmt_pct_raw(r["ad_hominem_n"], r["n"], 1), ha="center", fontsize=8.4, fontweight="bold", color=C["ad_hom_txt"])
        ax2.text(i + w / 2, d_dir[i] + 0.55, fmt_pct_raw(r["direct_insult_n"], r["n"], 1), ha="center", fontsize=8.2, fontweight="bold", color="#991b1b")
    ax2.set_xticks(x6b)
    ax2.set_xticklabels(d_lbls, fontsize=8.1)
    ax2.set_ylabel("% das Threads", fontsize=9.8)
    ax2.set_ylim(0, max(d_ah) * 1.25)
    ax2.set_title("B) Assimetria do “Efeito Isca” (Δ = Nota − Média Real)", fontsize=10.5)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.4)
    save_rgb_png(fig, REPORT_FIGS_DIR / "fig06_reviewer_rating_and_bait.png", max_w=2000, tight=False)

    # ------------------------------------------------------------------
    # FIG 07 (Fig. 7 no PDF): Hostilidade por Macrotema (1 coluna legível!)
    # ------------------------------------------------------------------
    t_rows = list(reversed(stats_out["h2_themes_and_polarization"]["macro_themes"]))
    y7 = np.arange(len(t_rows))
    h7 = 0.37
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    t_ah = [100.0 * r["ad_hominem_n"] / r["n"] for r in t_rows]
    t_wk = [100.0 * r["harsh_work_n"] / r["n"] for r in t_rows]
    b1 = ax.barh(y7 + h7 / 2, t_ah, height=h7, color=C["ad_hom"], label="% Ad Hominem (Comentários)")
    b2 = ax.barh(y7 - h7 / 2, t_wk, height=h7, color=C["work"], label="% Ataque Hostil à Obra")
    for bar, r, v in zip(b1, t_rows, t_ah):
        ax.text(v + 0.35, bar.get_y() + bar.get_height() / 2, fmt_pct_raw(r["ad_hominem_n"], r["n"], 1), va="center", fontsize=7.9, fontweight="bold", color=C["ad_hom_txt"])
    for bar, r, v in zip(b2, t_rows, t_wk):
        ax.text(v + 0.35, bar.get_y() + bar.get_height() / 2, fmt_pct_raw(r["harsh_work_n"], r["n"], 1), va="center", fontsize=7.9, color=C["work_txt"])
    ax.set_yticks(y7)
    ax.set_yticklabels([f"{THEME_LABELS_PT_SHORT[r['theme_key']]} (n={fmt_int(r['n'])})" for r in t_rows], fontsize=7.8)
    ax.set_xlabel("% das Threads do Macrotema", fontsize=9.2)
    ax.set_xlim(0, max(t_ah + t_wk) * 1.24)
    ax.grid(axis="x", alpha=0.25)
    fig.suptitle(f"Ad Hominem vs. Ataque à Obra por Macrotema (N = {fmt_int(len(threads))})", fontsize=10.1, fontweight="bold", y=0.99)
    fig.legend(loc="upper center", bbox_to_anchor=(0.54, 0.945), ncol=2, frameon=False, fontsize=8.3)
    fig.subplots_adjust(left=0.38, right=0.98, top=0.86, bottom=0.11)
    save_rgb_png(fig, REPORT_FIGS_DIR / "fig07_macro_themes_hostility.png", max_w=1500, tight=False)

    # ------------------------------------------------------------------
    # FIG 08 (Fig. 8 no PDF): Perfis K-Means WebMedia Exatos & Nacionalismo 2D (4 grupos!)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.7), gridspec_kw={"wspace": 0.25})
    p_rows = stats_out["h2_themes_and_polarization"]["webmedia_profiles"]
    x8 = np.arange(len(p_rows))
    p_ah = [100.0 * r["ad_hominem_n"] / r["n"] for r in p_rows]
    p_wk = [100.0 * r["harsh_work_n"] / r["n"] for r in p_rows]
    ax1.bar(x8 - w / 2, p_ah, width=w, color=C["ad_hom"], label="% Ad Hominem nos Comentários")
    ax1.bar(x8 + w / 2, p_wk, width=w, color=C["work"], label="% Ataque Hostil à Obra na Review")
    for i, r in enumerate(p_rows):
        ax1.text(i - w / 2, p_ah[i] + 0.65, fmt_pct_raw(r["ad_hominem_n"], r["n"], 1), ha="center", fontsize=8.4, fontweight="bold", color=C["ad_hom_txt"])
        ax1.text(i + w / 2, p_wk[i] + 0.65, fmt_pct_raw(r["harsh_work_n"], r["n"], 1), ha="center", fontsize=8.4, color=C["work_txt"])
    ax1.set_xticks(x8)
    ax1.set_xticklabels([f"{r['label']}\n(n={fmt_int(r['n'])})" for r in p_rows], fontsize=8.3)
    ax1.set_ylabel("% das Threads", fontsize=9.8)
    ax1.set_ylim(0, max(p_ah + p_wk) * 1.26)
    ax1.set_title("A) Hostilidade por Perfil K-Means (WebMedia'2025)", fontsize=10.5)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.3)

    nat = stats_out["h3_language_and_nationalism"]["defensive_nationalism_2d"]
    x8b = np.arange(len(nat))
    n_low = [100.0 * r["low_rating_ad_hom_n"] / r["low_rating_n"] for r in nat]
    n_high = [100.0 * r["high_rating_ad_hom_n"] / r["high_rating_n"] for r in nat]
    ax2.bar(x8b - w / 2, n_low, width=w, color=C["ad_hom"], label="Review com Nota Baixa (≤ 2,5★)")
    ax2.bar(x8b + w / 2, n_high, width=w, color=C["green"], label="Review com Nota Alta (≥ 3,5★)")
    for i, r in enumerate(nat):
        ax2.text(i - w / 2, n_low[i] + 0.85, fmt_pct_raw(r["low_rating_ad_hom_n"], r["low_rating_n"], 1), ha="center", fontsize=8.4, fontweight="bold", color=C["ad_hom_txt"])
        ax2.text(i + w / 2, n_high[i] + 0.85, fmt_pct_raw(r["high_rating_ad_hom_n"], r["high_rating_n"], 1), ha="center", fontsize=8.2, fontweight="bold", color=C["green_txt"])
    ax2.set_xticks(x8b)
    ax2.set_xticklabels([
        f"EN → EN\n(n={fmt_int(nat[0]['low_rating_n'] + nat[0]['high_rating_n'])})",
        f"PT → PT\n(n={fmt_int(nat[1]['low_rating_n'] + nat[1]['high_rating_n'])})",
        f"EN → PT/Outros\n(n={fmt_int(nat[2]['low_rating_n'] + nat[2]['high_rating_n'])})",
        f"EN → PT (Estrito)\n(n={fmt_int(nat[3]['low_rating_n'] + nat[3]['high_rating_n'])})",
    ], fontsize=8.0)
    ax2.set_ylabel("% Threads com Ad Hominem", fontsize=9.8)
    ax2.set_ylim(0, max(n_low) * 1.24)
    ax2.set_title("B) “Nacionalismo Defensivo”: Idioma × Nota da Review", fontsize=10.5)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper left", fontsize=8.3)
    save_rgb_png(fig, REPORT_FIGS_DIR / "fig08_polarization_and_language_clash.png", max_w=2000, tight=False)

    # ------------------------------------------------------------------
    # FIG 09 (Fig. 9 no PDF): Contágio e Amortecedores (H4)
    # ------------------------------------------------------------------
    h4 = stats_out["h4_contagion_and_buffers"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.65), gridspec_kw={"wspace": 0.25})
    t_all = h4["work_tone_groups"] + [h4["review_attacks_people_groups"][1]]
    x9 = np.arange(len(t_all))
    v9 = [100.0 * r["ad_hominem_n"] / r["n"] for r in t_all]
    ax1.bar(x9, v9, width=0.52, color=C["ad_hom"])
    for i, r in enumerate(t_all):
        ax1.text(i, v9[i] + 0.5, fmt_pct_raw(r["ad_hominem_n"], r["n"], 1), ha="center", fontsize=8.6, fontweight="bold", color=C["ad_hom_txt"])
    ax1.set_xticks(x9)
    ax1.set_xticklabels([
        f"Elogio / Neutro\n(n={fmt_int(t_all[0]['n'])})",
        f"Crítica Construtiva\n(n={fmt_int(t_all[1]['n'])})",
        f"Ataque Hostil\nà Obra\n(n={fmt_int(t_all[2]['n'])})",
        f"Insulto Direto\nao Público\n(n={fmt_int(t_all[3]['n'])})",
    ], fontsize=8.1)
    ax1.set_ylabel("% Threads com Ad Hominem", fontsize=9.8)
    ax1.set_ylim(0, max(v9) * 1.25)
    ax1.set_title("A) Contágio: Tom da Review → Comentários", fontsize=10.5)
    ax1.grid(axis="y", alpha=0.25)

    ir = h4["irony_groups"]
    lg = h4["length_groups"]
    buf_items = [
        (f"Review\nSéria\n(n={fmt_int(ir[0]['n'])})", ir[0]["ad_hominem_n"], ir[0]["n"], C["work"], C["work_txt"]),
        (f"Ironia /\nMeme\n(n={fmt_int(ir[1]['n'])})", ir[1]["ad_hominem_n"], ir[1]["n"], C["green"], C["green_txt"]),
        (f"Curta\n(<25 pal.)\n(n={fmt_int(lg[0]['n'])})", lg[0]["ad_hominem_n"], lg[0]["n"], C["work"], C["work_txt"]),
        (f"Longa\n(≥100 pal.)\n(n={fmt_int(lg[2]['n'])})", lg[2]["ad_hominem_n"], lg[2]["n"], C["green"], C["green_txt"]),
    ]
    x9b = np.arange(len(buf_items))
    b_vals = [100.0 * b[1] / b[2] for b in buf_items]
    ax2.bar(x9b, b_vals, width=0.52, color=[b[3] for b in buf_items])
    for i, (_, num_b, den_b, _, tc_col) in enumerate(buf_items):
        ax2.text(i, b_vals[i] + 0.22, fmt_pct_raw(num_b, den_b, 1), ha="center", fontsize=8.6, fontweight="bold", color=tc_col)
    ax2.axvline(1.5, color="#94a3b8", linestyle="--", linewidth=1.1)
    ymax_b = max(b_vals) * 1.32
    ax2.text(0.5, ymax_b * 0.91, "Humor / Ironia", ha="center", fontsize=8.4, fontweight="bold", color="#334155")
    ax2.text(2.5, ymax_b * 0.91, "Extensão Textual", ha="center", fontsize=8.4, fontweight="bold", color="#334155")
    ax2.set_xticks(x9b)
    ax2.set_xticklabels([b[0] for b in buf_items], fontsize=8.2)
    ax2.set_ylabel("% Threads com Ad Hominem", fontsize=9.8)
    ax2.set_ylim(0, ymax_b)
    ax2.set_title("B) Amortecedores: Humor e Crítica Fundamentada", fontsize=10.5)
    ax2.grid(axis="y", alpha=0.25)
    save_rgb_png(fig, REPORT_FIGS_DIR / "fig09_contagion_irony_and_length.png", max_w=2000, tight=False)

    # ------------------------------------------------------------------
    # FIG 10 (Fig. 10 no PDF): Popularidade & Engajamento (H5 — Eixo Duplo!)
    # ------------------------------------------------------------------
    pe = stats_out["popularity_and_engagement"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.65), gridspec_kw={"wspace": 0.30})
    pop_rows = pe["popularity_buckets"]
    x10 = np.arange(len(pop_rows))
    p_ah10 = [100.0 * r["ad_hominem_n"] / r["n"] for r in pop_rows]
    p_wk10 = [100.0 * r["harsh_work_n"] / r["n"] for r in pop_rows]
    ax1.bar(x10 - w / 2, p_ah10, width=w, color=C["ad_hom"], label="% Ad Hominem nos Comentários")
    ax1.bar(x10 + w / 2, p_wk10, width=w, color=C["work"], label="% Ataque Hostil à Obra na Review")
    for i, r in enumerate(pop_rows):
        ax1.text(i - w / 2, p_ah10[i] + 0.4, fmt_pct_raw(r["ad_hominem_n"], r["n"], 1), ha="center", fontsize=8.4, fontweight="bold", color=C["ad_hom_txt"])
        ax1.text(i + w / 2, p_wk10[i] + 0.4, fmt_pct_raw(r["harsh_work_n"], r["n"], 1), ha="center", fontsize=8.4, color=C["work_txt"])
    ax1.set_xticks(x10)
    ax1.set_xticklabels([f"{r['label'].replace(' (', chr(10) + '(')}\n(n={fmt_int(r['n'])})" for r in pop_rows], fontsize=8.0)
    ax1.set_ylabel("% das Threads", fontsize=9.8)
    ax1.set_ylim(0, max(p_ah10 + p_wk10) * 1.28)
    ax1.set_title("A) Hostilidade por Popularidade do Filme (Visualizações)", fontsize=10.5)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8.3)

    eg = pe["engagement_groups"]
    e_keys = [
        ("Sem Conflito", eg["none"]),
        ("Sarcasmo /\nPassivo-Agressivo", eg["sarcasm_passive"]),
        ("Insulto Pessoal\nDireto", eg["direct_insult"]),
    ]
    x10b = np.arange(len(e_keys))
    e_likes_med = [v["likes_median"] for _, v in e_keys]
    e_comms_mean = [v["comments_mean"] for _, v in e_keys]

    b_lik = ax2.bar(x10b - w / 2, e_likes_med, width=w, color=C["green"], label="Mediana de Curtidas na Review")
    ax2.set_ylabel("Mediana de Curtidas", fontsize=9.5, color=C["green_txt"])
    ax2.tick_params(axis="y", labelcolor=C["green_txt"])
    ax2.yaxis.set_major_formatter(pt_dec_1)
    ax2.set_ylim(0, 4.3)
    ax2.grid(axis="y", alpha=0.25)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_visible(True)
    ax2_r.spines["right"].set_color(C["work_txt"])
    b_com = ax2_r.bar(x10b + w / 2, e_comms_mean, width=w, color=C["work"], label="Média de Comentários na Thread")
    ax2_r.set_ylabel("Média de Comentários", fontsize=9.5, color=C["work_txt"])
    ax2_r.tick_params(axis="y", labelcolor=C["work_txt"])
    ax2_r.yaxis.set_major_formatter(pt_dec_1)
    ax2_r.set_ylim(0, 5.2)

    for i, (vl, vc) in enumerate(zip(e_likes_med, e_comms_mean)):
        ax2.text(i - w / 2, vl + 0.12, fmt_dec(vl, 1), ha="center", fontsize=8.5, fontweight="bold", color=C["green_txt"])
        ax2_r.text(i + w / 2, vc + 0.14, fmt_dec(vc, 2), ha="center", fontsize=8.5, fontweight="bold", color=C["work_txt"])

    ax2.set_xticks(x10b)
    ax2.set_xticklabels([f"{k}\n(n={fmt_int(v['n'])})" for k, v in e_keys], fontsize=8.3)
    ax2.set_title("B) Curtidas (Mediana) e Comentários (Média) vs. Toxicidade", fontsize=10.2)
    h_l, l_l = ax2.get_legend_handles_labels()
    h_r, l_r = ax2_r.get_legend_handles_labels()
    ax2.legend(h_l + h_r, l_l + l_r, loc="upper left", fontsize=8.1, frameon=True, framealpha=0.92)
    save_rgb_png(fig, REPORT_FIGS_DIR / "fig10_popularity_and_engagement.png", max_w=2000, tight=False)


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
