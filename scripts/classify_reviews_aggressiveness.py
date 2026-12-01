#!/usr/bin/env python3
"""
Classificacao Cega via LLM (Ollama Structured Outputs) de Agressividade à Obra vs.
Agressividade Interpessoal (Ad Hominem) em Reviews e Threads de Comentarios do Letterboxd.

Usa apenas a biblioteca padrao do Python para rodar diretamente na medusa sem dependencias externas.
Suporta:
  - Modo Piloto (--mode pilot): 20 entradas estratificadas (10 threads + 10 reviews singulares).
  - Modo Fila de Prioridade em Ondas (--mode priority): ordena as 71.079 entradas em ondas
    estrategicas para garantir resultados estatisticamente representativos em todos os 660 filmes
    ja na primeira hora (Onda 1A: ~2.600 itens), o core analitico completo em ~6h (Onda 1B: ~15.500 itens)
    e o restante do dataset continuamente (Ondas 2 e 3).
"""

import argparse
import concurrent.futures
import json
import re
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

REVIEW_ATTACK_WORK_ENUM = [
    "NONE",
    "MILD_OR_CONSTRUCTIVE_CRITIQUE",
    "HARSH_HOSTILE_ATTACK_ON_WORK",
]

REVIEW_ATTACK_PEOPLE_ENUM = [
    "NONE",
    "PROVOCATION_OR_SARCASM_TO_AUDIENCE",
    "DIRECT_INSULT_TO_USERS_OR_GROUPS",
]

THREAD_DYNAMICS_ENUM = [
    "AGREEMENT_OR_FRIENDLY",
    "CIVIL_DEBATE",
    "HOSTILE_TO_WORK_ONLY",
    "INTERPERSONAL_CONFLICT",
]

COMMENT_AD_HOMINEM_ENUM = [
    "NONE",
    "SARCASM_OR_PASSIVE_AGGRESSIVE",
    "DIRECT_AD_HOMINEM_INSULT",
]

AD_HOMINEM_TARGET_ENUM = [
    "NONE",
    "REVIEW_AUTHOR",
    "OTHER_COMMENTERS",
    "BOTH_AUTHOR_AND_COMMENTERS",
]

STANDALONE_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "review_attack_on_work": {
            "type": "string",
            "enum": REVIEW_ATTACK_WORK_ENUM,
        },
        "review_attack_on_people": {
            "type": "string",
            "enum": REVIEW_ATTACK_PEOPLE_ENUM,
        },
        "review_is_ironic_or_meme": {
            "type": "boolean",
        },
    },
    "required": [
        "review_attack_on_work",
        "review_attack_on_people",
        "review_is_ironic_or_meme",
    ],
}

THREAD_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        **STANDALONE_JSON_SCHEMA["properties"],
        "thread_dynamics": {
            "type": "string",
            "enum": THREAD_DYNAMICS_ENUM,
        },
        "comment_ad_hominem_level": {
            "type": "string",
            "enum": COMMENT_AD_HOMINEM_ENUM,
        },
        "ad_hominem_target": {
            "type": "string",
            "enum": AD_HOMINEM_TARGET_ENUM,
        },
        "hostile_comments_count": {
            "type": "integer",
            "minimum": 0,
        },
    },
    "required": [
        "review_attack_on_work",
        "review_attack_on_people",
        "review_is_ironic_or_meme",
        "thread_dynamics",
        "comment_ad_hominem_level",
        "ad_hominem_target",
        "hostile_comments_count",
    ],
}

SYSTEM_PROMPT_THREAD = (
    "Voce e um pesquisador de computacao social analisando interacoes na plataforma de cinema Letterboxd.\n"
    "Sua tarefa principal e distinguir:\n"
    "  (A) CRITICA OU ATAQUE A OBRA CULTURAL (filme, roteiro, diretor, atores ou personagens do enredo)\n"
    "  de\n"
    "  (B) AGRESSIVIDADE INTERPESSOAL / ATAQUE PESSOAL (AD HOMINEM) ENTRE USUARIOS.\n\n"
    "DEFINICOES DOS CAMPOS:\n"
    "1. 'review_attack_on_work' (sobre o texto da REVIEW original em relacao ao filme/diretor/elenco):\n"
    "   - NONE: Elogio, neutro, piada inofensiva ou descricao do enredo sem critica negativa.\n"
    "   - MILD_OR_CONSTRUCTIVE_CRITIQUE: Critica negativa ou mista educada/argumentada sobre defeitos do filme.\n"
    "   - HARSH_HOSTILE_ATTACK_ON_WORK: Ataque acido, agressivo, xingamento ou desprezo visceral direcionado ao filme, diretor ou elenco (ex.: 'lixo inassistivel', 'diretor mediocre').\n"
    "2. 'review_attack_on_people' (se o texto da REVIEW original ataca outros espectadores/usuarios):\n"
    "   - NONE: Foca apenas no filme ou na experiencia pessoal do autor.\n"
    "   - PROVOCATION_OR_SARCASM_TO_AUDIENCE: Ironia, deboche ou provocacao contra o publico/criticos que gostaram ou odiaram o filme.\n"
    "   - DIRECT_INSULT_TO_USERS_OR_GROUPS: Ofensa direta, xingamento ou desqualificacao intelectual/moral contra quem tem outra opiniao ou contra grupos sociais.\n"
    "3. 'review_is_ironic_or_meme': true se a review usa sarcasmo, ironia ou formato de piada/meme tipico do Letterboxd.\n"
    "4. 'thread_dynamics' (clima geral nos COMENTARIOS da thread):\n"
    "   - AGREEMENT_OR_FRIENDLY: Concordancia, elogios a review, risadas ou conversa amigavel.\n"
    "   - CIVIL_DEBATE: Discordancia ou debate sobre o filme mantendo respeito pessoal.\n"
    "   - HOSTILE_TO_WORK_ONLY: Comentadores xingando ou atacando duramente o FILME/DIRETOR/ELENCO, mas sem atacar outros usuarios.\n"
    "   - INTERPERSONAL_CONFLICT: Conflito, deboche hostil, discussao acalorada ou ataques pessoais entre usuarios.\n"
    "5. 'comment_ad_hominem_level' (nivel maximo de ataque interpessoal nos COMENTARIOS):\n"
    "   - NONE: Nenhum ataque pessoal ou deboche hostil contra o autor da review ou comentadores.\n"
    "   - SARCASM_OR_PASSIVE_AGGRESSIVE: Ironia acida, condescendencia, deboche ou provocacao pessoal contra outro usuario.\n"
    "   - DIRECT_AD_HOMINEM_INSULT: Insulto direto, xingamento, humilhacao, desqualificacao intelectual/moral ('burro', 'nao sabe ver filme') ou assedio contra outro usuario.\n"
    "6. 'ad_hominem_target': Quem sofre o ataque interpessoal nos comentarios (NONE, REVIEW_AUTHOR, OTHER_COMMENTERS ou BOTH_AUTHOR_AND_COMMENTERS).\n"
    "7. 'hostile_comments_count': Quantidade exata de comentarios da thread que contem ataque interpessoal (SARCASM_OR_PASSIVE_AGGRESSIVE ou DIRECT_AD_HOMINEM_INSULT) contra outro usuario.\n\n"
    "ATENCAO: Referencias a violencia do proprio enredo do filme (crime, tortura, terror) ou ataques ao diretor/atores da obra NAO sao ad hominem entre usuarios.\n"
    "Responda estritamente em JSON."
)

SYSTEM_PROMPT_STANDALONE = (
    "Voce e um pesquisador de computacao social analisando resenhas (reviews) na plataforma de cinema Letterboxd.\n"
    "Sua tarefa e distinguir:\n"
    "  (A) CRITICA OU ATAQUE A OBRA CULTURAL (filme, roteiro, diretor, atores ou personagens do enredo)\n"
    "  de\n"
    "  (B) ATAQUE OU PROVOCACAO A OUTROS ESPECTADORES/USUARIOS.\n\n"
    "DEFINICOES DOS CAMPOS:\n"
    "1. 'review_attack_on_work' (sobre o texto da REVIEW em relacao ao filme/diretor/elenco):\n"
    "   - NONE: Elogio, neutro, piada inofensiva ou descricao do enredo sem critica negativa.\n"
    "   - MILD_OR_CONSTRUCTIVE_CRITIQUE: Critica negativa ou mista educada/argumentada sobre defeitos do filme.\n"
    "   - HARSH_HOSTILE_ATTACK_ON_WORK: Ataque acido, agressivo, xingamento ou desprezo visceral direcionado ao filme, diretor ou elenco (ex.: 'lixo inassistivel', 'diretor mediocre').\n"
    "2. 'review_attack_on_people' (se o texto da REVIEW ataca outros espectadores/usuarios):\n"
    "   - NONE: Foca apenas no filme ou na experiencia pessoal do autor.\n"
    "   - PROVOCATION_OR_SARCASM_TO_AUDIENCE: Ironia, deboche ou provocacao contra o publico/criticos que gostaram ou odiaram o filme.\n"
    "   - DIRECT_INSULT_TO_USERS_OR_GROUPS: Ofensa direta, xingamento ou desqualificacao intelectual/moral contra quem tem outra opiniao ou contra grupos sociais.\n"
    "3. 'review_is_ironic_or_meme': true se a review usa sarcasmo, ironia ou formato de piada/meme tipico do Letterboxd.\n\n"
    "ATENCAO: Referencias a violencia do proprio enredo do filme NAO contam como ataque.\n"
    "Responda estritamente em JSON."
)


def build_movie_context_header(movie: dict[str, Any]) -> str:
    """
    Cabecalho cego (sem notas, generos, macro-temas ou cast/crew para evitar vies e bloat).
    Inclui apenas Titulo, Ano e Sinopse curta para desambiguar mencoes ao enredo do filme.
    """
    orig = movie.get("originalName") or movie.get("name", "")
    name = movie.get("name", "")
    year = movie.get("releaseYear", "")
    synopsis = (movie.get("synopsis") or "")[:320]
    if len(movie.get("synopsis") or "") > 320:
        synopsis += "..."

    return (
        f"=== CONTEXTO DO FILME ===\n"
        f"Filme: {orig} / {name} ({year})\n"
        f"Sinopse curta: {synopsis}\n"
    )


def build_entry_prompt(entry: dict[str, Any], movie_header: str, is_thread: bool) -> str:
    """
    Monta o prompt cego da review e dos comentarios (sem expor nota dada, likes ou tag de idioma).
    """
    user = entry.get("user", "anon")
    rev_text = (entry.get("reviewText") or "").strip()
    if len(rev_text) > 2500:
        rev_text = rev_text[:2500] + "... [truncado]"

    lines = [
        movie_header,
        "=== REVIEW ORIGINAL ===",
        f"Autor: @{user}",
        f"Texto da Review: {rev_text}",
    ]

    if is_thread:
        comments = entry.get("comments") or []
        lines.append(f"\n=== COMENTARIOS DA THREAD ({len(comments)} comentarios) ===")
        shown_comments = comments[:35]
        for idx, c in enumerate(shown_comments, 1):
            c_user = c.get("username", "anon")
            c_text = (c.get("commentText") or "").strip()
            if len(c_text) > 600:
                c_text = c_text[:600] + "..."
            role_tag = " [AUTOR DA REVIEW]" if c_user == user else ""
            lines.append(f"[{idx}] @{c_user}{role_tag}: {c_text}")
        if len(comments) > 35:
            lines.append(f"... (+{len(comments) - 35} comentarios adicionais omitidos por tamanho)")

    return "\n".join(lines)


def classify_entry(
    entry: dict[str, Any],
    movie: dict[str, Any],
    movie_header: str,
    model: str,
    ollama_url: str,
    timeout: int = 300,
) -> dict[str, Any]:
    comments_cnt = entry.get("commentsCount", 0)
    is_thread = comments_cnt > 0
    sys_prompt = SYSTEM_PROMPT_THREAD if is_thread else SYSTEM_PROMPT_STANDALONE
    schema = THREAD_JSON_SCHEMA if is_thread else STANDALONE_JSON_SCHEMA
    user_prompt = build_entry_prompt(entry, movie_header, is_thread=is_thread)

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "format": schema,
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_ctx": 4096,
            "num_predict": 240 if is_thread else 120,
        },
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{ollama_url.rstrip('/')}/api/chat",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0

    content = raw.get("message", {}).get("content", "{}")
    parsed = json.loads(content)

    if not is_thread:
        parsed["thread_dynamics"] = "NONE"
        parsed["comment_ad_hominem_level"] = "NONE"
        parsed["ad_hominem_target"] = "NONE"
        parsed["hostile_comments_count"] = 0
    else:
        h_cnt = int(parsed.get("hostile_comments_count") or 0)
        h_cnt = max(0, min(h_cnt, comments_cnt))
        if parsed.get("comment_ad_hominem_level") == "NONE":
            h_cnt = 0
            parsed["ad_hominem_target"] = "NONE"
        elif h_cnt == 0:
            h_cnt = 1
        parsed["hostile_comments_count"] = h_cnt

    rating = entry.get("reviewRating")
    true_avg = movie.get("trueRatingAvg")
    rating_div = round(abs(rating - true_avg), 4) if (rating is not None and true_avg is not None) else None
    signed_div = round(rating - true_avg, 4) if (rating is not None and true_avg is not None) else None

    return {
        "reviewURL": entry["reviewURL"],
        "movieName": entry["movieName"],
        "user": entry.get("user"),
        "wave": entry.get("_wave", "DEFAULT"),
        "isThread": is_thread,
        "commentsCount": comments_cnt,
        "reviewLikesCount": entry.get("reviewLikesCount", 0),
        "reviewRating": rating,
        "userLikedMovie": entry.get("userLikedMovie", False),
        "hasSpoilers": entry.get("hasSpoilers", False),
        "isRewatch": entry.get("isRewatch", False),
        "movieTrueRatingAvg": true_avg,
        "ratingDivergenceAbs": rating_div,
        "ratingDivergenceSigned": signed_div,
        "reviewLang": entry.get("reviewLang"),
        "primaryCommentsLang": entry.get("primaryCommentsLang"),
        "hasCrossLangReply": entry.get("hasCrossLangReply", False),
        "reviewWordCount": entry.get("reviewWordCount", 0),
        "totalCommentWords": entry.get("totalCommentWords", 0),
        "model": model,
        "elapsed_sec": round(elapsed, 3),
        "eval_count": raw.get("eval_count"),
        "prompt_eval_count": raw.get("prompt_eval_count"),
        **parsed,
    }


def build_priority_wave_queue(
    threads_path: Path,
    standalone_path: Path,
) -> list[dict[str, Any]]:
    """
    Ordena as 71.079 entradas em Ondas de Prioridade para garantir resultados estratificados
    em todos os 660 filmes ja na primeira hora e o core analitico completo durante a madrugada:
      - ONDA 1A (~2.640 itens, ~1.5h): 3 threads + 1 standalone de CADA um dos 660 filmes
        (priorizando threads com >=3 comentarios, cross-lang e notas variadas).
      - ONDA 1B (~12.900 itens, ~5.5h):
          * 100% das threads restantes com commentsCount >= 3 (totalizando todas as 6.519 threads >=3c)
          * + 5.000 threads com commentsCount == 2 ou hasCrossLangReply (ordenadas por engajamento/round-robin)
          * + 3.340 reviews singulares estratificadas pelos 660 filmes (totalizando 4.000 singulares na Onda 1)
      - ONDA 2 (~20.100 itens): Todas as threads restantes de 2 e 1 comentarios.
      - ONDA 3 (~31.456 itens): Todas as reviews singulares restantes.
    """
    threads_by_movie: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with open(threads_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                threads_by_movie[obj["movieName"]].append(obj)

    standalones_by_movie: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with open(standalone_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                standalones_by_movie[obj["movieName"]].append(obj)

    # Ordena as threads dentro de cada filme por riqueza de discussao:
    # (commentsCount >= 3, hasCrossLangReply, commentsCount, reviewLikesCount)
    for slug, t_list in threads_by_movie.items():
        t_list.sort(
            key=lambda r: (
                1 if r.get("commentsCount", 0) >= 3 else 0,
                1 if r.get("hasCrossLangReply") else 0,
                r.get("commentsCount", 0),
                r.get("reviewLikesCount", 0),
            ),
            reverse=True,
        )

    # Ordena standalones de cada filme intercalando notas baixas/altas e likes
    for slug, s_list in standalones_by_movie.items():
        s_list.sort(
            key=lambda r: (
                1 if (r.get("reviewRating") is not None and r["reviewRating"] <= 2.0) else 0,
                r.get("reviewLikesCount", 0),
            ),
            reverse=True,
        )

    used_urls: set[str] = set()
    queue: list[dict[str, Any]] = []

    def push(item: dict[str, Any], wave_label: str) -> None:
        url = item["reviewURL"]
        if url not in used_urls:
            used_urls.add(url)
            item["_wave"] = wave_label
            queue.append(item)

    all_slugs = sorted(threads_by_movie.keys())

    # --- ONDA 1A: 3 threads + 1 standalone por filme (cobertura imediata dos 660 filmes em ~1.5h) ---
    for round_idx in range(3):
        for slug in all_slugs:
            t_list = threads_by_movie[slug]
            if round_idx < len(t_list):
                push(t_list[round_idx], "1A_FAST_STRATIFIED")
    for slug in all_slugs:
        s_list = standalones_by_movie.get(slug, [])
        if s_list:
            push(s_list[0], "1A_FAST_STRATIFIED")

    # --- ONDA 1B: 100% das threads com commentsCount >= 3 + 5.000 threads c=2/cross-lang + 3.340 standalones ---
    # 1B.1: Todas as threads com commentsCount >= 3 restantes
    for slug in all_slugs:
        for r in threads_by_movie[slug]:
            if r.get("commentsCount", 0) >= 3:
                push(r, "1B_CORE_THREADS_GE3")

    # 1B.2: 5.000 threads ricas de 1-2 comentarios (em round-robin pelos 660 filmes)
    added_1b_threads = 0
    round_idx = 3
    while added_1b_threads < 5000:
        any_in_round = False
        for slug in all_slugs:
            t_list = threads_by_movie[slug]
            if round_idx < len(t_list):
                any_in_round = True
                cand = t_list[round_idx]
                if cand["reviewURL"] not in used_urls:
                    push(cand, "1B_CORE_THREADS_STRAT")
                    added_1b_threads += 1
                    if added_1b_threads >= 5000:
                        break
        if not any_in_round:
            break
        round_idx += 1

    # 1B.3: +3.340 standalones em round-robin pelos 660 filmes (fechando ~4.000 standalones na Onda 1)
    added_1b_std = 0
    s_round_idx = 1
    while added_1b_std < 3340:
        any_in_round = False
        for slug in all_slugs:
            s_list = standalones_by_movie.get(slug, [])
            if s_round_idx < len(s_list):
                any_in_round = True
                cand = s_list[s_round_idx]
                if cand["reviewURL"] not in used_urls:
                    push(cand, "1B_CORE_STANDALONE_STRAT")
                    added_1b_std += 1
                    if added_1b_std >= 3340:
                        break
        if not any_in_round:
            break
        s_round_idx += 1

    # --- ONDA 2: Todas as threads restantes (priorizando commentsCount == 2 antes de commentsCount == 1) ---
    remaining_threads = []
    for slug in all_slugs:
        for r in threads_by_movie[slug]:
            if r["reviewURL"] not in used_urls:
                remaining_threads.append(r)
    remaining_threads.sort(
        key=lambda r: (r.get("commentsCount", 0), 1 if r.get("hasCrossLangReply") else 0, r.get("reviewLikesCount", 0)),
        reverse=True,
    )
    for r in remaining_threads:
        push(r, "2_REMAINING_THREADS")

    # --- ONDA 3: Todas as reviews singulares restantes ---
    for slug in all_slugs:
        for r in standalones_by_movie.get(slug, []):
            if r["reviewURL"] not in used_urls:
                push(r, "3_REMAINING_STANDALONE")

    return queue


def select_pilot_entries(
    threads_path: Path,
    standalone_path: Path,
    movies: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    threads = []
    with open(threads_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                threads.append(json.loads(line))

    standalones = []
    with open(standalone_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                standalones.append(json.loads(line))

    chosen_threads: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    seen_movies_thr: set[str] = set()

    def add_matching(
        pool: list[dict[str, Any]],
        target_list: list[dict[str, Any]],
        limit: int,
        seen_movies: set[str],
        cond: Any,
    ) -> None:
        for item in pool:
            if len(target_list) >= limit:
                break
            url = item["reviewURL"]
            m_slug = item["movieName"]
            if url not in seen_urls and m_slug not in seen_movies and cond(item, movies[m_slug]):
                seen_urls.add(url)
                seen_movies.add(m_slug)
                target_list.append(item)

    add_matching(
        threads, chosen_threads, 3, seen_movies_thr,
        lambda r, m: (r.get("reviewLang") == "pt" and r.get("reviewRating") is not None and r["reviewRating"] <= 1.5 and m.get("trueRatingAvg", 0) >= 3.8 and r.get("commentsCount", 0) >= 4 and r.get("reviewWordCount", 0) >= 15)
    )
    add_matching(
        threads, chosen_threads, 5, seen_movies_thr,
        lambda r, m: (r.get("reviewLang") == "en" and r.get("reviewRating") is not None and r["reviewRating"] <= 2.0 and r.get("commentsCount", 0) >= 4 and r.get("reviewWordCount", 0) >= 20)
    )
    add_matching(
        threads, chosen_threads, 8, seen_movies_thr,
        lambda r, m: (r.get("reviewLang") == "pt" and m.get("primaryMacroTheme") in {"POLITICA_HISTORIA_JUSTICA_SOCIAL", "CRIME_VIOLENCIA_URBANA"} and r.get("commentsCount", 0) >= 6 and r.get("reviewWordCount", 0) >= 20)
    )
    add_matching(
        threads, chosen_threads, 10, seen_movies_thr,
        lambda r, m: (r.get("reviewLang") == "pt" and m.get("primaryMacroTheme") in {"COMEDIA_COSTUMES_SATIRA_HUMOR", "DRAMA_FAMILIAR_AFETOS_COTIDIANO"} and 2 <= r.get("commentsCount", 0) <= 3 and r.get("reviewWordCount", 0) >= 15)
    )

    chosen_standalones: list[dict[str, Any]] = []
    seen_movies_std: set[str] = set()
    add_matching(
        standalones, chosen_standalones, 4, seen_movies_std,
        lambda r, m: (r.get("reviewLang") == "pt" and r.get("reviewRating") is not None and r["reviewRating"] <= 1.5 and r.get("reviewWordCount", 0) >= 25)
    )
    add_matching(
        standalones, chosen_standalones, 6, seen_movies_std,
        lambda r, m: (r.get("reviewLang") == "en" and r.get("reviewWordCount", 0) >= 25)
    )
    add_matching(
        standalones, chosen_standalones, 10, seen_movies_std,
        lambda r, m: (r.get("reviewLang") == "pt" and r.get("reviewRating") in {3.0, 5.0} and r.get("reviewWordCount", 0) >= 25)
    )

    return chosen_threads + chosen_standalones


def sanitize_model_name(model: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", model)


def log_print(msg: str, log_f: Any = None) -> None:
    print(msg, flush=True)
    if log_f is not None:
        log_f.write(msg + "\n")
        log_f.flush()


def run_model_on_entries(
    model: str,
    entries: list[dict[str, Any]],
    movies: dict[str, dict[str, Any]],
    movie_headers: dict[str, str],
    out_path: Path,
    ollama_url: str,
    workers: int,
    pilot: bool,
    log_f: Any,
) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_urls: set[str] = set()
    if out_path.exists() and not pilot:
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        done_urls.add(json.loads(line)["reviewURL"])
                    except Exception:
                        pass

    todo = [e for e in entries if e["reviewURL"] not in done_urls]
    log_print(
        f"\n============================================================\n"
        f"[{model}] Alvo: {len(entries)} | Ja feitos: {len(done_urls)} | Restantes: {len(todo)} | Workers: {workers}\n"
        f"============================================================",
        log_f,
    )
    if not todo:
        return {"model": model, "rate_ips": 0.0, "total_sec": 0.0}

    first = todo[0]
    m0 = movies[first["movieName"]]
    h0 = movie_headers[first["movieName"]]
    log_print(f"[{model}] Aquecendo GPU com '{first['reviewURL']}' ({first['movieName']})...", log_f)
    t_warm = time.perf_counter()
    first_res = classify_entry(first, m0, h0, model, ollama_url, timeout=300)
    warm_sec = time.perf_counter() - t_warm
    log_print(
        f"[{model}] Warmup: {warm_sec:.2f}s (out_tokens: {first_res.get('eval_count')}) -> "
        f"work={first_res['review_attack_on_work']} | people={first_res['review_attack_on_people']} | "
        f"ad_hominem={first_res['comment_ad_hominem_level']} (cnt={first_res['hostile_comments_count']})",
        log_f,
    )

    mode = "w" if pilot else "a"
    t_batch = time.perf_counter()
    completed = 1
    with open(out_path, mode, encoding="utf-8") as out_f:
        out_f.write(json.dumps(first_res, ensure_ascii=False) + "\n")
        out_f.flush()

        remaining = todo[1:]
        if remaining:
            # Submete em janelas (chunks de 500) para preservar estritamente a ordem das Ondas de Prioridade!
            chunk_size = 20 if pilot else 400
            step_log = 1 if pilot else 100
            for start_idx in range(0, len(remaining), chunk_size):
                chunk = remaining[start_idx : start_idx + chunk_size]
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                    future_to_entry = {
                        ex.submit(
                            classify_entry,
                            e,
                            movies[e["movieName"]],
                            movie_headers[e["movieName"]],
                            model,
                            ollama_url,
                        ): e
                        for e in chunk
                    }
                    for fut in concurrent.futures.as_completed(future_to_entry):
                        e = future_to_entry[fut]
                        try:
                            res = fut.result()
                            out_f.write(json.dumps(res, ensure_ascii=False) + "\n")
                            out_f.flush()
                            completed += 1
                            if completed % step_log == 0 or completed == len(todo):
                                elapsed_total = time.perf_counter() - t_batch
                                rate = (completed - 1) / elapsed_total if elapsed_total > 0 else 0
                                eta_1a_hr = max(0, (2540 - completed) / rate) / 3600 if rate > 0 else 0
                                eta_1b_hr = max(0, (17150 - completed) / rate) / 3600 if rate > 0 else 0
                                log_print(
                                    f"[{model}] ({completed}/{len(todo)} | {res['wave']}) {res['movieName']} [c={res['commentsCount']}]: "
                                    f"work={res['review_attack_on_work']} | ad_hom={res['comment_ad_hominem_level']}({res['hostile_comments_count']}) "
                                    f"({rate:.2f} it/s | ETA Onda1A: {eta_1a_hr:.2f}h | ETA Onda1B: {eta_1b_hr:.2f}h)",
                                    log_f,
                                )
                        except Exception as exc:
                            log_print(f"[{model}] ERRO em {e['reviewURL']}: {exc}", log_f)

    total_after_warm = time.perf_counter() - t_batch
    avg_rate = (len(todo) - 1) / total_after_warm if total_after_warm > 0 else 0
    return {
        "model": model,
        "warmup_sec": round(warm_sec, 2),
        "batch_sec": round(total_after_warm, 2),
        "rate_ips": round(avg_rate, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--movies", required=True, help="Caminho para movies_enriched.json")
    parser.add_argument("--threads", required=True, help="Caminho para threads.jsonl")
    parser.add_argument("--standalone", required=True, help="Caminho para standalone_reviews.jsonl")
    parser.add_argument("--output-dir", required=True, help="Diretorio de saida")
    parser.add_argument("--models", nargs="+", required=True, help="Lista de modelos no Ollama")
    parser.add_argument(
        "--mode",
        choices=["pilot", "priority", "threads", "standalone", "both"],
        default="priority",
    )
    parser.add_argument("--limit", type=int, default=0, help="Limite opcional de itens da fila")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    with open(args.movies, "r", encoding="utf-8") as f:
        movies = json.load(f)["movies"]
    movie_headers = {slug: build_movie_context_header(m) for slug, m in movies.items()}

    pilot = args.mode == "pilot"
    if pilot:
        entries = select_pilot_entries(Path(args.threads), Path(args.standalone), movies)
    elif args.mode == "priority":
        entries = build_priority_wave_queue(Path(args.threads), Path(args.standalone))
    else:
        entries = []
        if args.mode in {"threads", "both"}:
            with open(args.threads, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        entries.append(json.loads(line))
        if args.mode in {"standalone", "both"}:
            with open(args.standalone, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        entries.append(json.loads(line))

    if args.limit > 0:
        entries = entries[: args.limit]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"aggressiveness_{args.mode}"
    log_path = out_dir / f"{prefix}_run.log"

    with open(log_path, "a", encoding="utf-8") as log_f:
        stats = []
        for model in args.models:
            safe = sanitize_model_name(model)
            out_path = out_dir / f"{prefix}_{safe}.jsonl"
            st = run_model_on_entries(
                model, entries, movies, movie_headers, out_path, args.ollama_url, args.workers, pilot, log_f
            )
            stats.append(st)

        summary_path = out_dir / f"{prefix}_benchmark_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
