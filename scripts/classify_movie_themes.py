#!/usr/bin/env python3
"""
Classificacao de Macro-Temas dos 660 filmes brasileiros via Ollama (Structured Outputs).
Usa apenas biblioteca padrao do Python para rodar direto na maquina remota (medusa) sem dependencias externas.
Suporta rodar multiplos modelos em sequencia, salvar logs persistentes e gerar relatorio de concordancia.
"""

import argparse
import concurrent.futures
import json
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

MACRO_THEMES = {
    "CRIME_VIOLENCIA_URBANA": (
        "Crime, Violencia Urbana e Seguranca Publica: trafico de drogas, favelas, policia, "
        "sistema prisional, assaltos, gangues, vinganca, true crime ou justica pelas proprias maos."
    ),
    "POLITICA_HISTORIA_JUSTICA_SOCIAL": (
        "Politica, Historia, Ditadura e Justica Social: regime militar, movimentos sociais, "
        "desigualdade de classe, racismo, direitos humanos, conflitos historicos, corrupcao ou democracia."
    ),
    "DRAMA_FAMILIAR_AFETOS_COTIDIANO": (
        "Drama Familiar, Afetos e Cotidiano: relacoes entre pais, maes e filhos, luto, "
        "envelhecimento, crise conjugal, amizade, solidao e dilemas intimos/existenciais."
    ),
    "ROMANCE_SEXUALIDADE_LGBTQIA": (
        "Romance, Sexualidade e LGBTQIA+: paixao, relacionamentos amorosos, descoberta sexual, "
        "identidade de genero/LGBTQIA+, desejo e erotismo."
    ),
    "INFANCIA_JUVENTUDE_COMING_OF_AGE": (
        "Infancia, Juventude e Coming-of-Age: universo infantil, aventura para a familia, "
        "adolescencia, vida escolar/universitaria e amadurecimento."
    ),
    "COMEDIA_COSTUMES_SATIRA_HUMOR": (
        "Comedia de Costumes, Satira e Humor Popular: farsas, comedias romanticas ou pastelao, "
        "parodias, satira social/cotidiana e humor de situacao."
    ),
    "MUSICA_CULTURA_ESPORTE_BIOGRAFIAS": (
        "Musica, Cultura, Esporte e Biografias: shows musicais, documentarios sobre bandas/artistas, "
        "cinebiografias de personalidades, futebol/esportes, carnaval e fazer artistico/cinema."
    ),
    "RELIGIAO_ESPIRITUALIDADE_FOLCLORE": (
        "Religiao, Espiritualidade e Folclore: fe crista, catolicismo popular, espiritismo/kardecismo, "
        "religioes de matriz africana, misticismo, milagres e lendas folcloricas."
    ),
    "TERROR_SUSPENSE_FANTASTICO_SCIFI": (
        "Terror, Suspense Psicologico e Fantastico/Sci-Fi: horror, sobrenatural, gore, "
        "misterio policial/psicologico, realismo magico sombrio, distopia e ficcao cientifica."
    ),
    "NATUREZA_MEIO_AMBIENTE_BRASIL_REGIONAL": (
        "Natureza, Meio Ambiente e Brasil Regional/Rural: Amazonia, sertao, povos indigenas, "
        "vida rural/interiorana, ecologia e jornada pelo territorio brasileiro (road movie)."
    ),
}

THEME_KEYS = list(MACRO_THEMES.keys())

FAST_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "primary_theme": {
            "type": "string",
            "enum": THEME_KEYS,
            "description": "O macro-tema principal e mais central do filme.",
        },
        "secondary_themes": {
            "type": "array",
            "items": {"type": "string", "enum": THEME_KEYS},
            "maxItems": 2,
            "description": "Ate 2 macro-temas secundarios relevantes em ordem de importancia (nao repetir o primary_theme).",
        },
    },
    "required": ["primary_theme", "secondary_themes"],
}

PILOT_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        **FAST_JSON_SCHEMA["properties"],
        "fits_well": {"type": "boolean"},
        "suggested_other_theme": {"type": ["string", "null"]},
        "reasoning_short": {"type": "string"},
    },
    "required": [
        "primary_theme",
        "secondary_themes",
        "fits_well",
        "suggested_other_theme",
        "reasoning_short",
    ],
}

SYSTEM_PROMPT = (
    "Voce e um pesquisador especialista em cinema brasileiro. "
    "Sua tarefa e classificar filmes brasileiros na taxonomia de 10 Macro-Temas abaixo, "
    "baseando-se nos metadados fornecidos (titulo, ano, direcao, elenco, generos, temas nativos e sinopse) "
    "e no seu conhecimento enciclopedico sobre a obra.\n\n"
    "TAXONOMIA DE 10 MACRO-TEMAS:\n"
    + "\n".join(f"- {k}: {v}" for k, v in MACRO_THEMES.items())
    + "\n\nREGRAS:\n"
    "1. Escolha exatamente 1 'primary_theme' (o tema mais central da obra).\n"
    "2. Escolha de 0 a 2 'secondary_themes' (em ordem de relevancia, sem repetir o 'primary_theme').\n"
    "3. Responda estritamente no formato JSON solicitado."
)


def build_user_prompt(movie: dict[str, Any]) -> str:
    slug = movie.get("slug", "")
    name = movie.get("name", "")
    orig_name = movie.get("originalName") or name
    year = movie.get("releaseYear", "")
    duration = movie.get("durationMin", "")
    directors = ", ".join(movie.get("directors") or [])
    cast = ", ".join((movie.get("cast") or [])[:6])
    genres = ", ".join(movie.get("genres") or [])
    native_themes = ", ".join(movie.get("themes") or [])
    tagline = movie.get("tagline") or ""
    synopsis = movie.get("synopsis") or "(Sem sinopse disponivel)"

    lines = [
        f"Filme: {orig_name} / {name} ({year}) [slug: {slug}]",
        f"Duracao: {duration} min | Direcao: {directors}",
        f"Elenco principal: {cast}",
        f"Generos (Letterboxd): {genres}",
    ]
    if native_themes:
        lines.append(f"Themes nativos (Letterboxd): {native_themes}")
    if tagline:
        lines.append(f"Tagline: {tagline}")
    lines.append(f"Sinopse: {synopsis}")
    return "\n".join(lines)


def select_pilot_sample(movies: list[dict[str, Any]]) -> list[dict[str, Any]]:
    target_slugs = [
        "city-of-god",
        "im-still-here-2024",
        "a-dogs-will",
        "the-way-he-looks",
        "my-mom-is-a-character",
        "bingo-the-king-of-the-mornings",
        "the-girl-who-killed-her-parents",
        "brainstorm-2000",
        "marighella",
        "emicida-amarelo-its-all-for-yesterday",
        "jao-superturne-ao-vivo",
        "monica-and-friends-bonds",
        "at-midnight-ill-take-your-soul",
        "central-station",
        "bacurau",
    ]
    by_slug = {m["slug"]: m for m in movies}
    sample = [by_slug[s] for s in target_slugs if s in by_slug]
    for m in movies:
        if len(sample) >= 15:
            break
        if m not in sample:
            sample.append(m)
    return sample


def classify_one(
    movie: dict[str, Any],
    model: str,
    ollama_url: str,
    pilot: bool = False,
    timeout: int = 300,
) -> dict[str, Any]:
    schema = PILOT_JSON_SCHEMA if pilot else FAST_JSON_SCHEMA
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(movie)},
        ],
        "format": schema,
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_ctx": 4096,
            "num_predict": 300 if pilot else 100,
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
    prim = parsed.get("primary_theme")
    sec = []
    for s in parsed.get("secondary_themes") or []:
        if s != prim and s not in sec:
            sec.append(s)
    parsed["secondary_themes"] = sec[:2]

    return {
        "slug": movie["slug"],
        "name": movie.get("originalName") or movie.get("name"),
        "releaseYear": movie.get("releaseYear"),
        "model": model,
        "elapsed_sec": round(elapsed, 3),
        "eval_count": raw.get("eval_count"),
        "prompt_eval_count": raw.get("prompt_eval_count"),
        **parsed,
    }


def sanitize_model_name(model: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", model)


def log_print(msg: str, log_f: Any = None) -> None:
    print(msg, flush=True)
    if log_f is not None:
        log_f.write(msg + "\n")
        log_f.flush()


def run_model_on_movies(
    model: str,
    movies: list[dict[str, Any]],
    out_path: Path,
    ollama_url: str,
    workers: int,
    pilot: bool,
    log_f: Any,
) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_slugs: set[str] = set()
    if out_path.exists() and not pilot:
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        done_slugs.add(json.loads(line)["slug"])
                    except Exception:
                        pass

    todo = [m for m in movies if m["slug"] not in done_slugs]
    log_print(
        f"\n============================================================\n"
        f"[{model}] Alvo: {len(movies)} | Ja feitos: {len(done_slugs)} | Restantes: {len(todo)} | Workers: {workers}\n"
        f"============================================================",
        log_f,
    )
    if not todo:
        return {"model": model, "rate_fps": 0.0, "total_sec": 0.0}

    log_print(f"[{model}] Aquecendo modelo na GPU com '{todo[0]['slug']}'...", log_f)
    t_warm = time.perf_counter()
    first_res = classify_one(todo[0], model, ollama_url, pilot=pilot, timeout=300)
    warm_sec = time.perf_counter() - t_warm
    log_print(
        f"[{model}] Warmup: {warm_sec:.2f}s (inferencia: {first_res['elapsed_sec']:.2f}s | out_tokens: {first_res.get('eval_count')}) -> {first_res['primary_theme']} + {first_res['secondary_themes']}",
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
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                future_to_movie = {
                    ex.submit(classify_one, m, model, ollama_url, pilot): m
                    for m in remaining
                }
                for fut in concurrent.futures.as_completed(future_to_movie):
                    m = future_to_movie[fut]
                    try:
                        res = fut.result()
                        out_f.write(json.dumps(res, ensure_ascii=False) + "\n")
                        out_f.flush()
                        completed += 1
                        if pilot or completed % 20 == 0 or completed == len(todo):
                            elapsed_total = time.perf_counter() - t_batch
                            rate = (completed - 1) / elapsed_total if elapsed_total > 0 else 0
                            eta_min = ((len(todo) - completed) / rate) / 60 if rate > 0 else 0
                            log_print(
                                f"[{model}] ({completed}/{len(todo)}) {res['slug']}: {res['primary_theme']} {res['secondary_themes']} ({res['elapsed_sec']:.2f}s | {rate:.2f} filmes/s | ETA: {eta_min:.1f}m)",
                                log_f,
                            )
                    except Exception as e:
                        log_print(f"[{model}] ERRO em {m['slug']}: {e}", log_f)

    total_after_warm = time.perf_counter() - t_batch
    avg_rate = (len(todo) - 1) / total_after_warm if total_after_warm > 0 else 0
    est_660_min = (660 / avg_rate) / 60 if avg_rate > 0 else 0
    log_print(
        f"[{model}] Concluido! {len(todo) - 1} filmes pos-warmup em {total_after_warm:.2f}s "
        f"({avg_rate:.2f} filmes/s | 660 filmes ~ {est_660_min:.1f} min).",
        log_f,
    )
    return {
        "model": model,
        "warmup_sec": round(warm_sec, 2),
        "batch_sec": round(total_after_warm, 2),
        "rate_fps": round(avg_rate, 3),
        "est_660_min": round(est_660_min, 2),
    }


def compute_agreement_report(out_dir: Path, models: list[str], prefix: str, log_f: Any) -> None:
    by_model: dict[str, dict[str, dict[str, Any]]] = {}
    for m in models:
        p = out_dir / f"{prefix}_{sanitize_model_name(m)}.jsonl"
        if not p.exists():
            continue
        records = {}
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    records[obj["slug"]] = obj
        by_model[m] = records

    if len(by_model) < 2:
        return

    m_list = list(by_model.keys())
    common_slugs = set.intersection(*(set(by_model[m].keys()) for m in m_list))
    if not common_slugs:
        return

    exact_primary_match = 0
    any_overlap = 0
    primary_in_other_all = 0
    consensus_records = {}

    for slug in sorted(common_slugs):
        prim_votes = [by_model[m][slug]["primary_theme"] for m in m_list]
        all_sets = [
            {by_model[m][slug]["primary_theme"], *by_model[m][slug].get("secondary_themes", [])}
            for m in m_list
        ]
        if len(set(prim_votes)) == 1:
            exact_primary_match += 1
        if set.intersection(*all_sets):
            any_overlap += 1
        if prim_votes[0] in all_sets[1] or prim_votes[1] in all_sets[0]:
            primary_in_other_all += 1

        # Consenso: primary_theme do primeiro modelo se houver acordo, ou mais votado em todos os temas
        all_themes_counter = Counter()
        for idx, m in enumerate(m_list):
            # Peso 2 para primary, peso 1 para secondary
            p_t = by_model[m][slug]["primary_theme"]
            all_themes_counter[p_t] += 2
            for s_t in by_model[m][slug].get("secondary_themes", []):
                all_themes_counter[s_t] += 1

        ranked = [t for t, _ in all_themes_counter.most_common(3)]
        consensus_records[slug] = {
            "slug": slug,
            "name": by_model[m_list[0]][slug]["name"],
            "releaseYear": by_model[m_list[0]][slug]["releaseYear"],
            "consensus_primary_theme": ranked[0],
            "consensus_secondary_themes": ranked[1:3],
            "exact_primary_match": len(set(prim_votes)) == 1,
            "per_model": {
                m: {
                    "primary_theme": by_model[m][slug]["primary_theme"],
                    "secondary_themes": by_model[m][slug].get("secondary_themes", []),
                }
                for m in m_list
            },
        }

    n = len(common_slugs)
    report = {
        "models_compared": m_list,
        "common_films_count": n,
        "exact_primary_theme_agreement_count": exact_primary_match,
        "exact_primary_theme_agreement_pct": round(100.0 * exact_primary_match / n, 2),
        "primary_in_other_top3_count": primary_in_other_all,
        "primary_in_other_top3_pct": round(100.0 * primary_in_other_all / n, 2),
        "any_theme_overlap_count": any_overlap,
        "any_theme_overlap_pct": round(100.0 * any_overlap / n, 2),
        "consensus_by_slug": consensus_records,
    }
    report_path = out_dir / f"{prefix}_consensus_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    log_print(
        f"\n=== RELATORIO DE CONCORDANCIA ({n} filmes) ===\n"
        f"  Acordo exato no primary_theme: {exact_primary_match}/{n} ({report['exact_primary_theme_agreement_pct']}%)\n"
        f"  Primary de um modelo no Top-3 do outro: {primary_in_other_all}/{n} ({report['primary_in_other_top3_pct']}%)\n"
        f"  Intersecao em pelo menos 1 tema: {any_overlap}/{n} ({report['any_theme_overlap_pct']}%)\n"
        f"  Salvo em: {report_path}",
        log_f,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Caminho para movies_enriched.json")
    parser.add_argument("--output-dir", required=True, help="Diretorio de saida para os .jsonl")
    parser.add_argument("--models", nargs="+", required=True, help="Lista de modelos no Ollama")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--pilot", action="store_true", help="Roda apenas nos 15 filmes de benchmark")
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        movies_dict = json.load(f)["movies"]
    movies = list(movies_dict.values())

    if args.pilot:
        movies = select_pilot_sample(movies)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = "pilot" if args.pilot else "themes_660"
    log_path = out_dir / f"{prefix}_run.log"

    with open(log_path, "a", encoding="utf-8") as log_f:
        stats = []
        for model in args.models:
            safe = sanitize_model_name(model)
            out_path = out_dir / f"{prefix}_{safe}.jsonl"
            st = run_model_on_movies(model, movies, out_path, args.ollama_url, args.workers, args.pilot, log_f)
            stats.append(st)

        summary_path = out_dir / f"{prefix}_benchmark_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
        log_print("\n=== RESUMO DE VELOCIDADE ===", log_f)
        for st in stats:
            log_print(
                f"  {st['model']:25s} | {st.get('rate_fps', 0):.2f} filmes/s | 660 filmes ~ {st.get('est_660_min', 0):.1f} min",
                log_f,
            )

        compute_agreement_report(out_dir, args.models, prefix, log_f)


if __name__ == "__main__":
    main()
