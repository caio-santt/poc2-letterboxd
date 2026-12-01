# Análise Multifatorial de Agressividade e Polarização em Discussões no Letterboxd (Cinema Brasileiro)

> **Projeto Orientado em Computação II (POC II — TCC em Ciência da Computação, DCC/UFMG, 2026/2)**  
> **Autor:** Caio Santana Trigueiro (`caiosantana@dcc.ufmg.br`)  
> **Orientador:** Prof. Wagner Meira Jr. (`meira@dcc.ufmg.br`)

Este repositório reúne os scripts, sumários estatísticos agregados, visualizações, pôster final e relatório científico em LaTeX (formato IEEE `IEEEtran`) do **POC II**, dando continuidade à coleta do cinema brasileiro no Letterboxd iniciada no **POC I** e ao estudo publicado no **WebMedia'2025** (*Behind the Stars*).

---

## Principais Artefatos

- **Relatório Final em LaTeX (IEEE `IEEEtran`, pronto para Overleaf):** [`relatorio/main.tex`](relatorio/main.tex) | [`relatorio/referencias.bib`](relatorio/referencias.bib) | [`relatorio/figs/`](relatorio/figs/)
- **Pôster Final Apresentado (60×90 cm):** [`poster/poster_poc2_final_60x90cm.pdf`](poster/poster_poc2_final_60x90cm.pdf)
- **Proposta Original do POC II:** [`proposta_pocii_caiosantana.pdf`](proposta_pocii_caiosantana.pdf)
- **Sumário Estatístico Completo (Corpus Integral, $N = 70.920$):** [`data/report_stats_summary.json`](data/report_stats_summary.json)

### Projetos e Publicações Correlatas
- **Artigo *WebMedia'2025* (*Behind the Stars: Uncovering Hidden Adjustments in Letterboxd Film Ratings*):** [SBC SOL — WebMedia 2025](https://sol.sbc.org.br/index.php/webmedia/article/view/37951)
- **Novo Coletor Assíncrono (`boxdspiderv2`, HTTP `curl_cffi` + `selectolax` + `aiosqlite`):** [`caio-santt/boxdspiderv2`](https://github.com/caio-santt/boxdspiderv2) *(repositório auxiliar de enriquecimento estático)*

---

## Resumo dos Resultados ($N = 70.920$ registros | 99,78% do corpus-alvo)

A partir do corpus base do POC I (**1.737 filmes brasileiros**, **1.363.624 reviews únicas**, **37.193 threads** e **77.460 comentários**), o recorte analítico de Pareto ($\ge 5$ threads/filme) selecionou **660 filmes (38,0%)** que concentram **95,78% das threads (35.623)** e **96,33% dos comentários (74.617)**, pareados 1:1 com **35.456 reviews singulares** ($\ge 5$ curtidas, $\ge 15$ palavras).

Após enriquecimento estático preservando consistência temporal (`boxdspiderv2`), imputação de **10 macrotemas** por consenso multi-LLM (`mistral-small:22b` + `olmo-3.1:32b-instruct`, $\kappa = 0,640$, 99,09% de sobreposição) e detecção de idiomas em **145.696 textos** (`Lingua` em Rust, 24,1% threads multilíngues), executou-se classificação estruturada com **anotação cega (*blind prompting*)** via `mistral-small:22b` (`temperature=0.0`) em **70.920 de 71.079 entradas (99,78%)**: **35.464 threads** e **35.456 singulares**.

| Dimensão Analisada | Achado Principal (Corpus Completo, $N=70.920$) | Evidência Estatística |
|---|---|---|
| **Panorama Geral** | 38,34% das threads criticam a obra (13,84% de forma hostil), mas apenas **5,70% (2.023)** têm *ad hominem* nos comentários (**7,91%** nas threads $\ge 2$ comentários; 90,54% com clima predominante amigável) | $\chi^2 = 244,13;\; p < 10^{-54}$ ($\ge 2$ vs. $1$ coment.) |
| **H1 — Efeito Isca ($\Delta_{\text{rev}}$)** | Avaliar $\ge 2,0\star$ abaixo da média real associa-se a **19,58%** de *ad hominem* (15,90% insulto direto); avaliar $\ge 0,8\star$ acima não acrescenta conflito (4,00% vs. 4,22% no consenso) | $\chi^2 = 901,91;\; p < 10^{-194}$; $\text{OR}_{\text{ajust}} = 3,33$ |
| **H2 — Temas & Polarização** | *Política, História & Justiça Social* lidera (6,90%); nos perfis K-Means exatos do WebMedia'2025, `Tepid/Balanced` concentra ataques à obra (30,99%) enquanto `Polarizing` lidera *ad hominem* total (**7,54%**) e insulto direto (**5,76%**) | $\chi^2 = 59,32;\; p = 1,8 \times 10^{-9}$ (temas); $\chi^2 = 80,45;\; p = 2,5 \times 10^{-17}$ (perfis) |
| **H3 — Nacionalismo Defensivo** | Reviews em inglês com nota baixa ($\le 2,5\star$) respondidas em português (`EN→PT` estrito) atingem **36,90% de *ad hominem*** (30,95% insulto direto) vs. 8,75% em `PT→PT` $\le 2,5\star$ | $\chi^2 = 199,46;\; p = 2,7 \times 10^{-45}$; $\text{OR} = 6,10$ |
| **H4 — Contágio & Amortecedores** | Ataque hostil à obra associa-se a **11,86%** ($\text{OR}_{\text{ajust}} = 1,95$) e insulto direto ao público a **18,22%** ($\text{OR}_{\text{ajust}} = 4,83$); ironia/meme (**2,98%**, $\text{OR}_{\text{ajust}} = 0,49$) e críticas longas $\ge 100$ palavras (**3,70%**, $\text{OR}_{\text{ajust}} = 0,34$) atuam como amortecedores | $\chi^2 = 464,33$; $\chi^2 = 133,36$; $\chi^2 = 80,61$ ($p < 10^{-17}$) |
| **H5 — Popularidade & Engajamento** | *Ad hominem* cresce de **4,15%** (nicho $<2$ mil) para **7,03%** (*mainstream* $\ge 50$ mil); threads hostis dobram em comentários (3,80 vs. 1,99), mas têm mediana menor de curtidas (1,0 vs. 3,0) | Mann-Whitney $p < 10^{-37}$ |
| **Análise Multivariada (Seção V-G)** | Regressão logística sobre $n = 33.424$ threads com nota (1.941 eventos) confirma preditores comportamentais/contextuais e atenuação de *Política/História* ($p = 0,507$) e *Polarizing* ($p = 0,278$) | $\text{AUC-ROC} = 0,731$; $R^2_{\text{McF}} = 0,105$ |

*(Nota: O pôster impresso em `poster/poster_poc2_final_60x90cm.pdf` apresentou o recorte prioritário inicial de $N=20.768$ registros [16.768 threads priorizando $\ge 2$ comentários + 4.000 singulares]; o relatório final em `relatorio/main.tex` consolida a inferência integral de $N=70.920$.)*

---

## Estrutura do Repositório

```text
poc2-letterboxd/
├── README.md                                 # Documentação geral
├── proposta_pocii_caiosantana.pdf            # Proposta formal da disciplina
├── scripts/
│   ├── filter_dataset.py                     # Corte de Pareto (660 filmes) e pareamento 1:1
│   ├── merge_enriched_movies.py              # Mesclagem temporal (v1 + metadados estáticos v2)
│   ├── enrich_languages.py                   # Detecção de idiomas em 145.696 textos (Lingua)
│   ├── classify_movie_themes.py              # Classificação multi-LLM dos 10 Macro-Temas
│   ├── finalize_movies_dataset.py            # Consolidação de temas + perfis K-Means WebMedia
│   ├── classify_reviews_aggressiveness.py    # Classificação cega (Blind Prompting) via Ollama
│   ├── compute_report_stats.py               # Testes χ², Mann-Whitney, Regressão Logística e figuras IEEE
│   ├── generate_poster_charts.py             # Gráficos originais do pôster (snapshot N=20.768)
│   └── build_pilot_poster.py                 # Gerador HTML/CSS -> PDF do pôster 60x90 cm
├── data/                                     # Apenas sumários estatísticos agregados (sem PII)
│   ├── filter_summary.json
│   ├── filtered_slugs.txt
│   ├── language_enrichment_summary.json
│   ├── aggressiveness_priority_benchmark_summary.json
│   ├── report_stats_summary.json
│   ├── pilot_reviews/aggressiveness_pilot_benchmark_summary.json
│   └── themes_660/
│       ├── pilot_benchmark_summary.json
│       └── themes_660_benchmark_summary.json
├── poster/
│   ├── poster_poc2_final_60x90cm.pdf         # Pôster final apresentado na mostra do DCC/UFMG
│   ├── relatorio_estatistico_poster.md       # Sumário estatístico do snapshot do pôster
│   └── figs/                                 # Figuras de alta resolução usadas no pôster
└── relatorio/
    ├── main.tex                              # Artigo final em formato IEEEtran (Overleaf)
    ├── referencias.bib                       # Referências BibTeX (estilo IEEEtran)
    └── figs/                                 # Figuras atualizadas do corpus integral (300 DPI)
```

---

## Ética, Privacidade e Disponibilidade dos Dados

Todos os registros originais foram coletados a partir de páginas públicas do Letterboxd sem autenticação. Em conformidade com os Termos de Uso da plataforma e com a política ética adotada em nosso artigo do *WebMedia'2025*, **os datasets brutos contendo resenhas, comentários e nomes de usuário (`*.jsonl` e `movies_enriched.json`) não são redistribuídos publicamente neste repositório**. Pesquisadores interessados em auditoria ou reprodutibilidade acadêmica podem solicitar acesso condicionado entrando em contato com os autores.
