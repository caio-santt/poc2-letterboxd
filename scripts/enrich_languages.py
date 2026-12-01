#!/usr/bin/env python3
"""
Enriquecimento e Higienizacao de Idioma Ultra-Rapido (Multi-Core Rust via Lingua)
para todas as 71.079 reviews e 74.617 comentarios do dataset do POC II
(threads.jsonl, standalone_reviews.jsonl e reviews_filtered.jsonl).

Pipeline Hibrido Vetorizado em 3 Camadas:
  1. Filtro Deterministico de 'na' (Nao Aplicavel / Emojis / Risadas / Numeros / Pontuacao)
     e Marcadores Exclusivos do Portugues (diacriticos ã/õ/ç e padroes morfologicos).
  2. Lexico Curado de Girias e Textos Curtos de Letterboxd (PT / EN / ES).
  3. Processamento em Lote Paralelo em Rust (detector.detect_languages_in_parallel_of)
     com deduplicacao de textos unicos, usando todos os nucleos da CPU simultaneamente.
"""

import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from lingua import Language, LanguageDetectorBuilder

DATA_DIR = Path("/home/caio/UFMG/projeto_orientado/poc2/data")

ALPHA_WORD_RE = re.compile(r"[a-zA-ZÀ-ÿ\u0400-\u04FF\u0600-\u06FF\u0590-\u05FF\u3040-\u30FF\u4E00-\u9FFF]+")

NOISE_EXACT_TOKENS = {
    "lol", "lmao", "lmfao", "rofl", "omg", "wtf", "wow", "uau", "rip", "f", "hm", "hmm", "hmmm", "uh", "oh", "ah", "eh", "mm", "mmm"
}


def is_laugh_or_noise_token(w: str) -> bool:
    """Checagem O(N) sem backtracking exponencial de regex para risadas/onomatopeias."""
    if len(w) <= 1:
        return w != "é"
    if w in NOISE_EXACT_TOKENS:
        return True
    # 'kkkkkk', 'rsrsrs', 'hahaha', 'hehehe', 'hihihi', 'jajaja', 'jejeje'
    if set(w) <= {"k"} or set(w) <= {"r", "s"}:
        return True
    if len(w) <= 40 and set(w) <= {"h", "a", "e", "i", "u", "j", "s", "k"}:
        # Se for combinacao exclusiva de caracteres de risada sem formar palavra real
        if w not in {"ha", "he", "hi", "as", "es", "se", "sa", "ja", "je"} and any(
            sub in w for sub in ("kk", "ha", "he", "hi", "hu", "ja", "je", "rs")
        ):
            return True
    return False

PT_DIACRITIC_OR_MORPH_RE = re.compile(
    r"[ãõç]|(?:\b(?:não|nao|você|voce|também|tambem|então|entao|irmão|irmao|coração|coracao|atuação|atuacao|direção|direcao|filme|filmao|filmão|muito|ótimo|otimo|péssimo|pessimo|incrível|incrivel|maravilhoso|maravilhosa)\b)",
    re.IGNORECASE,
)

PT_SHORT_MARKERS = {
    "filme", "filmao", "filmão", "cinema", "cinemao", "cinemão", "muito", "bom", "boa", "otimo", "ótimo",
    "otima", "ótima", "excelente", "perfeito", "perfeita", "maravilhoso", "maravilhosa", "incrivel", "incrível",
    "lindo", "linda", "foda", "fodaa", "fodaaa", "brabo", "braba", "pica", "demais", "dms", "tudo", "nada",
    "melhor", "pior", "ruim", "horrivel", "horrível", "pessimo", "péssimo", "lixo", "chato", "cansativo",
    "obra", "prima", "nacional", "brasileiro", "brasileira", "brasil", "nostalgia", "infancia", "infância",
    "chorei", "chorando", "amor", "vida", "deus", "cara", "mano", "vei", "véi", "gente", "esse", "essa",
    "isso", "aqui", "como", "para", "pra", "com", "sem", "nao", "não", "sim", "mais", "menos", "quero",
    "amo", "amei", "odeio", "odiei", "gostei", "assisti", "assistir", "ver", "rever", "simplesmente",
    "absolutamente", "elenco", "atuacao", "atuação", "roteiro", "direcao", "direção", "fotografia",
    "trilha", "final", "cena", "historia", "história", "verdade", "real", "triste", "pesado", "engraçado",
    "engracado", "divertido", "classico", "clássico", "fernanda", "torres", "montenegro", "selton",
    "mello", "wagner", "moura", "salles", "padilha", "kleber", "mendonca", "mendonça", "bacurau",
    "compadecida", "chicó", "chico", "joao", "joão", "grilo", "ze", "zé", "pequeno", "buscape", "buscapé",
    "capitao", "capitão", "nascimento", "bope", "favela", "sertao", "sertão", "ditadura", "golpe",
    "caralho", "porra", "merda", "puta", "cacete", "bosta", "fuder", "foder", "fudeu", "pariu", "pqp",
    "mds", "pdc", "tbm", "tb", "vc", "vcs", "pq", "q", "eh", "é", "ta", "tá", "to", "tô", "ne", "né",
    "so", "só", "ja", "já", "ate", "até", "ai", "aí", "la", "lá", "ca", "cá", "voce", "você", "voces",
    "vocês", "nos", "nós", "eles", "elas", "meu", "minha", "seu", "sua", "nosso", "nossa", "um", "uma",
    "uns", "umas", "do", "da", "dos", "das", "no", "na", "nos", "nas", "pelo", "pela", "num", "numa",
    "que", "quem", "qual", "quando", "onde", "porque", "porquê", "mas", "porém", "entao", "então",
    "obrigado", "obrigada", "parabens", "parabéns", "saudades", "saudade", "orgulho", "vergonha",
    "medo", "raiva", "odio", "ódio", "coracao", "coração", "alma", "olhos", "lagrimas", "lágrimas",
    "concordo", "discordo", "exatamente", "exato", "certeza", "verdade", "mentira", " genial", "genial",
}

EN_SHORT_MARKERS = {
    "movie", "film", "cinema", "masterpiece", "amazing", "great", "good", "bad", "worst", "best",
    "ever", "seen", "watch", "watched", "watching", "rewatch", "love", "loved", "hate", "hated",
    "like", "liked", "boring", "beautiful", "stunning", "incredible", "awesome", "terrible",
    "horrible", "awful", "trash", "garbage", "mid", "peak", "goat", "kino", "cringe", "based",
    "woke", "acab", "fuck", "fucking", "shit", "bullshit", "ass", "damn", "hell", "bitch", "wtf",
    "bruh", "bro", "dude", "man", "guy", "guys", "people", "world", "life", "death", "god", "city",
    "story", "plot", "acting", "actor", "actors", "director", "directing", "cinematography",
    "editing", "script", "ending", "scene", "scenes", "character", "characters", "feel", "felt",
    "feeling", "feelings", "cry", "cried", "crying", "tears", "heart", "soul", "mind", "eyes",
    "time", "first", "last", "never", "always", "still", "just", "only", "really", "very", "much",
    "many", "more", "most", "less", "least", "well", "better", "worse", "nothing", "everything",
    "something", "anything", "someone", "anyone", "everyone", "nobody", "the", "and", "for", "with",
    "without", "this", "that", "these", "those", "from", "into", "about", "after", "before",
    "between", "through", "during", "under", "over", "again", "here", "there", "where", "when",
    "why", "how", "what", "which", "who", "whom", "whose", "you", "your", "yours", "they", "them",
    "their", "theirs", "his", "her", "hers", "its", "our", "ours", "was", "were", "been", "being",
    "have", "has", "had", "having", "does", "did", "doing", "will", "would", "shall", "should",
    "can", "could", "may", "might", "must", "not", "don", "doesn", "didn", "won", "wouldn",
    "cannot", "isn", "aren", "wasn", "weren", "haven", "hasn", "hadn", "yes", "yeah", "yep", "nope",
    "nah", "wow", "woof", "ouch", "gosh", "true", "real", "same", "agreed", "agree", "disagree",
}

ES_SHORT_MARKERS = {
    "pelicula", "película", "cine", "muy", "buena", "bueno", "buenisima", "buenísima", "mala", "malo",
    "peor", "mejor", "hermosa", "increible", "increíble", "maestra", "encanto", "encantó",
    "gusto", "gustó", "todos", "algo", "pero", "una", "uno", "unos", "unas", "los", "las", "del",
    "más", "este", "esta", "esto", "eso", "esa", "ese", "aquí", "sólo", "también", "siempre",
    "nunca", "ciudad", "escena", "actuacion", "actuación", "guion", "guión", "llore", "lloré",
    "corazón", "mierda", "joder", "coño", "cabron", "cabrón", "verga", "pinche", "chingon", "chingón",
}

SUPPORTED_LANGUAGES = [
    Language.PORTUGUESE,
    Language.ENGLISH,
    Language.SPANISH,
    Language.FRENCH,
    Language.ITALIAN,
    Language.GERMAN,
    Language.RUSSIAN,
    Language.ARABIC,
    Language.TURKISH,
    Language.INDONESIAN,
    Language.DUTCH,
    Language.HEBREW,
    Language.SWEDISH,
    Language.POLISH,
    Language.JAPANESE,
    Language.KOREAN,
    Language.CHINESE,
    Language.GREEK,
    Language.HINDI,
]


def build_detector():
    return (
        LanguageDetectorBuilder.from_languages(*SUPPORTED_LANGUAGES)
        .with_low_accuracy_mode()
        .with_preloaded_language_models()
        .build()
    )


def fast_pre_classify(text: str | None) -> str | None:
    """
    Retorna o codigo ISO ('pt', 'en', 'es', 'na') se puder ser resolvido deterministicamente
    em microssegundos, ou None se precisar ir para o lote paralelo em Rust (Lingua).
    """
    if not text:
        return "na"
    cleaned = text.strip()
    if not cleaned:
        return "na"

    words = ALPHA_WORD_RE.findall(cleaned)
    if not words:
        return "na"

    lower_words = [w.lower() for w in words]
    non_noise_words = [w for w in lower_words if not is_laugh_or_noise_token(w)]
    if not non_noise_words:
        if "é" in lower_words:
            return "pt"
        return "na"

    # Diacriticos e palavras exclusivas do portugues
    if PT_DIACRITIC_OR_MORPH_RE.search(cleaned):
        return "pt"

    if len(non_noise_words) <= 6:
        pt_hits = sum(1 for w in lower_words if w in PT_SHORT_MARKERS)
        en_hits = sum(1 for w in lower_words if w in EN_SHORT_MARKERS)
        es_hits = sum(1 for w in lower_words if w in ES_SHORT_MARKERS)

        if pt_hits > en_hits and pt_hits >= es_hits and pt_hits > 0:
            return "pt"
        if en_hits > pt_hits and en_hits > es_hits and en_hits > 0:
            return "en"
        if es_hits > pt_hits and es_hits > en_hits and es_hits > 0:
            return "es"

        if len(non_noise_words) == 1 and len(non_noise_words[0]) <= 3:
            return "na"

    return None


def main() -> None:
    t_start = time.perf_counter()
    print("1. Carregando Lingua (Low-Accuracy / Fast Multi-Core Rust Mode)...", flush=True)
    detector = build_detector()
    print(f"   Modelo carregado em {time.perf_counter() - t_start:.2f}s", flush=True)

    # Lemos threads.jsonl e standalone_reviews.jsonl uma unica vez, coletamos todos os textos
    # que nao sao resolvidos pelas regras rapidas, rodamos em paralelo no Rust e gravamos tudo!
    files_data: dict[str, list[dict[str, Any]]] = {}
    for fname in ["threads.jsonl", "standalone_reviews.jsonl"]:
        fpath = DATA_DIR / fname
        records = []
        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        files_data[fname] = records

    # Coleta textos unicos que precisam do detector estatistico em Rust
    unresolved_texts_set: set[str] = set()
    pre_cache: dict[str, str] = {}

    total_texts = 0
    for records in files_data.values():
        for rec in records:
            r_txt = (rec.get("reviewText") or "").strip()
            total_texts += 1
            if r_txt not in pre_cache and r_txt not in unresolved_texts_set:
                ans = fast_pre_classify(r_txt)
                if ans is not None:
                    pre_cache[r_txt] = ans
                else:
                    unresolved_texts_set.add(r_txt)

            for c in rec.get("comments") or []:
                c_txt = (c.get("commentText") or "").strip()
                total_texts += 1
                if c_txt not in pre_cache and c_txt not in unresolved_texts_set:
                    ans = fast_pre_classify(c_txt)
                    if ans is not None:
                        pre_cache[c_txt] = ans
                    else:
                        unresolved_texts_set.add(c_txt)

    unresolved_list = list(unresolved_texts_set)
    print(
        f"2. Total de textos (reviews + comentarios): {total_texts} | "
        f"Resolvidos instantaneamente (PT/girias/emojis): {len(pre_cache)} unicos | "
        f"Enviando para Lingua Parallel Rust: {len(unresolved_list)} unicos...",
        flush=True,
    )

    t_rust = time.perf_counter()
    if unresolved_list:
        rust_results = detector.detect_languages_in_parallel_of(unresolved_list)
        for txt, lang_obj in zip(unresolved_list, rust_results):
            if lang_obj is None:
                pre_cache[txt] = "na"
            else:
                pre_cache[txt] = lang_obj.iso_code_639_1.name.lower()
    print(f"   Lote Rust concluido em {time.perf_counter() - t_rust:.2f}s!", flush=True)

    # Atualiza todos os registros e salva atomicamente
    summaries = []
    by_url_enriched: dict[str, dict[str, Any]] = {}

    for fname, records in files_data.items():
        rev_lang_counts = Counter()
        comment_lang_counts = Counter()
        raw_vs_new_changes = 0
        cross_lang_threads = 0
        en_rev_pt_comment_threads = 0
        pt_rev_en_comment_threads = 0

        for rec in records:
            old_lang = rec.get("reviewLang")
            if "reviewLangRawV1" not in rec:
                rec["reviewLangRawV1"] = old_lang

            r_txt = (rec.get("reviewText") or "").strip()
            new_rev_lang = pre_cache.get(r_txt, "na")
            rec["reviewLang"] = new_rev_lang
            rev_lang_counts[new_rev_lang] += 1
            if new_rev_lang != old_lang:
                raw_vs_new_changes += 1

            comments = rec.get("comments") or []
            c_langs = Counter()
            for c in comments:
                c_txt = (c.get("commentText") or "").strip()
                c_lang = pre_cache.get(c_txt, "na")
                c["commentLang"] = c_lang
                c_langs[c_lang] += 1
                comment_lang_counts[c_lang] += 1

            rec["threadCommentsLangs"] = dict(c_langs)
            valid_c_langs = {k: v for k, v in c_langs.items() if k != "na"}
            if valid_c_langs:
                primary_c_lang = max(valid_c_langs.items(), key=lambda kv: kv[1])[0]
            elif c_langs:
                primary_c_lang = "na"
            else:
                primary_c_lang = None
            rec["primaryCommentsLang"] = primary_c_lang

            if new_rev_lang != "na" and valid_c_langs:
                other_langs = {k for k in valid_c_langs if k != new_rev_lang}
                has_cross = len(other_langs) > 0
            else:
                has_cross = False
            rec["hasCrossLangReply"] = has_cross

            if has_cross:
                cross_lang_threads += 1
                if new_rev_lang == "en" and "pt" in valid_c_langs:
                    en_rev_pt_comment_threads += 1
                elif new_rev_lang == "pt" and "en" in valid_c_langs:
                    pt_rev_en_comment_threads += 1

            by_url_enriched[rec["reviewURL"]] = rec

        fpath = DATA_DIR / fname
        tmp_path = fpath.with_suffix(".jsonl.tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        tmp_path.replace(fpath)

        st = {
            "file": fname,
            "records": len(records),
            "review_lang_changes_from_v1": raw_vs_new_changes,
            "review_lang_distribution": dict(rev_lang_counts.most_common()),
            "comment_lang_distribution": dict(comment_lang_counts.most_common()),
            "cross_lang_threads_count": cross_lang_threads,
            "en_review_with_pt_comments_threads": en_rev_pt_comment_threads,
            "pt_review_with_en_comments_threads": pt_rev_en_comment_threads,
        }
        summaries.append(st)
        print(
            f"3. Gravado {fname}: {st['records']} registros | Mudancas vs v1: {raw_vs_new_changes} | "
            f"Cross-lang threads: {cross_lang_threads} (EN->PT: {en_rev_pt_comment_threads}, PT->EN: {pt_rev_en_comment_threads})",
            flush=True,
        )

    # Atualiza tambem reviews_filtered.jsonl mantendo a ordem original
    rf_path = DATA_DIR / "reviews_filtered.jsonl"
    if rf_path.exists():
        rf_tmp = rf_path.with_suffix(".jsonl.tmp")
        with open(rf_path, "r", encoding="utf-8") as fin, open(rf_tmp, "w", encoding="utf-8") as fout:
            for line in fin:
                if not line.strip():
                    continue
                old_obj = json.loads(line)
                updated_obj = by_url_enriched.get(old_obj["reviewURL"], old_obj)
                fout.write(json.dumps(updated_obj, ensure_ascii=False) + "\n")
        rf_tmp.replace(rf_path)
        print("4. Sincronizado reviews_filtered.jsonl (71.079 registros).", flush=True)

    out_summary = DATA_DIR / "language_enrichment_summary.json"
    with open(out_summary, "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2, ensure_ascii=False)
    print(f"\nConcluido em {time.perf_counter() - t_start:.2f}s totais! Relatorio salvo em {out_summary}", flush=True)


if __name__ == "__main__":
    main()
