#!/usr/bin/env python3
"""
Gera o Poster do POC II em HTML/CSS (`poc2/poster/poster_poc2_piloto.html`)
e o renderiza em PDF (`poc2/poster/poster_poc2_piloto.pdf`) e PNG de alta resolucao
(`poc2/poster/poster_poc2_piloto.png`).

Segue fielmente o esqueleto oficial da Mostra DCC/UFMG (`banner-mostraUFMG (60 x 90 cm) (1).pptx.svg`)
e os exemplos 1 e 2:
  - Sem borda vermelha externa;
  - Cabecalho centralizado compacto: Titulo em 2 linhas -> Linha vermelha (#c90c0f) ->
    PROJETO ORIENTADO EM COMPUTACAO -> Aluno: Caio Santana Trigueiro | Orientador: Prof. Wagner Meira Jr.;
  - Fonte 100% preta (#000000) com alto contraste;
  - Rodape vetorial extraido diretamente do SVG oficial (QR Code + @dcc.ufmg a esquerda e logos DCC + UFMG a direita).
"""

import base64
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT_DIR = Path("/home/caio/UFMG/projeto_orientado")
POSTER_DIR = ROOT_DIR / "poc2" / "poster"
FIGS_DIR = POSTER_DIR / "figs"
SKELETON_SVG_PATH = POSTER_DIR / "banner-mostraUFMG (60 x 90 cm) (1).pptx.svg"


def img_b64(filename: str) -> str:
    p = FIGS_DIR / filename
    data = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def extract_official_footer_svgs() -> tuple[str, str]:
    """
    Extrai diretamente do SVG oficial da Mostra UFMG:
      1. O bloco esquerdo do rodape (QR Code + https://dcc.ufmg.br + icone Instagram + @dcc.ufmg)
      2. O bloco direito do rodape (Logos vetoriais DCC + UFMG com barras vermelhas)
    """
    ET.register_namespace("", "http://www.w3.org/2000/svg")
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    root = ET.fromstring(SKELETON_SVG_PATH.read_text(encoding="utf-8"))
    g_main = list(root)[1]
    children = list(g_main)

    # Indices do rodape esquerdo no SVG original: 6, 7 (QR code), 8, 9, 10, 11 (Instagram + @dcc.ufmg), 15, 16 (https://dcc.ufmg.br)
    # Bounding box no SVG original (2268 x 3401): x de 90 a 660, y de 2955 a 3290
    left_indices = [6, 7, 8, 9, 10, 11, 15, 16]
    left_inner = "".join(ET.tostring(children[i], encoding="unicode") for i in left_indices)
    left_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        'viewBox="90 2955 575 335" style="height: 82px; width: auto; display: block;">'
        f"{left_inner}</svg>"
    )

    # Indices do rodape direito no SVG original: 4, 5 (DCC + UFMG logos)
    # Bounding box no SVG original: x de 1375 a 2155, y de 3080 a 3290
    right_indices = [4, 5]
    right_inner = "".join(ET.tostring(children[i], encoding="unicode") for i in right_indices)
    right_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        'viewBox="1375 3080 780 210" style="height: 54px; width: auto; display: block;">'
        f"{right_inner}</svg>"
    )

    return left_svg, right_svg


def build_html() -> str:
    f00 = img_b64("fig00_webmedia_profiles.png")
    f01 = img_b64("fig01_pareto_concentration.png")
    f02 = img_b64("fig02_macro_themes_distribution.png")
    f06 = img_b64("fig06_reviewer_rating_and_bait.png")
    f07 = img_b64("fig07_macro_themes_hostility.png")
    f08 = img_b64("fig08_polarization_and_language_clash.png")
    f09 = img_b64("fig09_popularity_and_engagement.png")
    f10 = img_b64("fig10_contagion_irony_and_length.png")

    left_footer_svg, right_footer_svg = extract_official_footer_svgs()
    letterboxd_dots_svg = (POSTER_DIR / "letterboxd-dots-only.svg").read_text(encoding="utf-8")
    letterboxd_dots_svg = letterboxd_dots_svg.replace('<?xml version="1.0" encoding="UTF-8"?>', "").strip()

    return f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="UTF-8">
<title>Pôster POC II — Caio Santana Trigueiro (DCC/UFMG)</title>
<style>
  @page {{
    size: 60cm 90cm;
    margin: 0;
  }}
  * {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
    -webkit-print-color-adjust: exact !important;
    print-color-adjust: exact !important;
  }}
  html {{
    width: 60cm;
    height: 90cm;
    background: #ffffff;
    overflow: hidden;
  }}
  body {{
    width: 1200px;
    height: 1800px;
    transform: scale(1.88976378);
    transform-origin: top left;
    font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif;
    color: #000000;
    background: #ffffff;
    overflow: hidden;
    padding: 28px 46px 26px 46px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}

  /* HEADER NO ESTILO DO ESQUELETO OFICIAL E EXEMPLOS 1 & 2 */
  .header {{
    text-align: center;
    margin-bottom: 4px;
  }}
  h1 {{
    font-size: 27px;
    line-height: 1.18;
    font-weight: 900;
    color: #000000;
    margin-bottom: 6px;
    letter-spacing: -0.2px;
  }}
  .red-bar {{
    width: 88%;
    height: 4.5px;
    background-color: #c90c0f;
    margin: 0 auto 5px auto;
    border-radius: 2px;
  }}
  .header-meta {{
    width: 92%;
    margin: 0 auto 5px auto;
    display: flex;
    justify-content: center;
    align-items: center;
    gap: 14px;
  }}
  .header-sep {{
    display: inline-flex;
    align-items: center;
  }}
  .header-sep svg {{
    height: 16px;
    width: auto;
    display: block;
  }}
  .course-subtitle {{
    font-size: 14.5px;
    font-weight: 800;
    text-transform: uppercase;
    color: #000000;
    letter-spacing: 0.6px;
  }}
  .authors {{
    font-size: 15.5px;
    font-weight: 700;
    color: #000000;
  }}
  .keywords {{
    font-size: 12.5px;
    color: #000000;
    padding-top: 2px;
    width: 96%;
    margin: 0 auto;
  }}

  /* MAIN 2-COLUMN GRID */
  .columns {{
    display: grid;
    grid-template-columns: 47.2% 49.2%;
    column-gap: 3.6%;
    flex: 1;
    align-items: start;
    align-content: center;
    position: relative;
  }}
  .col {{
    display: flex;
    flex-direction: column;
    gap: 18px;
  }}
  .col.col-right {{
    gap: 14px;
  }}

  /* SECTION BLOCKS (SEM CAIXA/BORDA EXTERNA) */
  .section {{
    background: transparent;
    padding: 0 2px 2px 2px;
  }}
  .section-header {{
    font-size: 16.2px;
    line-height: 1.18;
    font-weight: 900;
    color: #000000;
    background: transparent;
    padding: 2px 0 4px 0;
    margin-bottom: 6px;
    display: flex;
    justify-content: flex-start;
    align-items: center;
  }}
  .section-header.orange,
  .section-header.green,
  .section-header.blue {{
    background: transparent;
  }}
  p, li {{
    font-size: 11.4px;
    line-height: 1.27;
    color: #000000;
  }}
  ul {{
    padding-left: 15px;
    margin-top: 1px;
  }}
  li {{
    margin-bottom: 2px;
  }}
  .highlight-box {{
    background: #f0fdf4;
    border-left: 3.5px solid #01e054;
    padding: 5px 8px;
    margin: 4px 0;
    border-radius: 0 4px 4px 0;
    font-size: 11.4px;
    line-height: 1.28;
    color: #000000;
  }}
  .highlight-box.orange {{
    background: #fff7ed;
    border-left-color: #fe8001;
  }}

  /* METRIC CARDS */
  .metrics-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 6px;
    margin: 3px 0 5px 0;
  }}
  .metric-card {{
    background: #f0f9ff;
    border: 1.5px solid #40bcf4;
    border-radius: 5px;
    padding: 4px 4px;
    text-align: center;
  }}
  .metric-card.accent {{
    background: #fff7ed;
    border-color: #fe8001;
  }}
  .metric-val {{
    font-size: 17px;
    font-weight: 900;
    color: #0369a1;
    line-height: 1.1;
  }}
  .metric-card.accent .metric-val {{
    color: #c2410c;
  }}
  .metric-lbl {{
    font-size: 10.2px;
    color: #000000;
    margin-top: 2px;
    line-height: 1.15;
    font-weight: 700;
  }}

  /* PIPELINE STEPS */
  .pipeline-steps {{
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 8px;
    margin: 4px 0 8px 0;
  }}
  .p-step {{
    background: #f0fdf4;
    border: 1px solid #86efac;
    border-top: 3px solid #01e054;
    border-radius: 4px;
    padding: 6px 8px;
    font-size: 11px;
    line-height: 1.28;
    color: #000000;
  }}
  .p-step > strong:first-child {{
    display: block;
    color: #000000;
    font-size: 11.4px;
    margin-bottom: 3px;
  }}

  /* FIGURES */
  .fig-box {{
    margin-top: 2px;
    text-align: center;
  }}
  .fig-box img {{
    width: 100%;
    max-height: 182px;
    object-fit: contain;
  }}
  .col-right .fig-box img {{
    max-height: 193px;
  }}
  .fig-caption {{
    font-size: 9.8px;
    line-height: 1.18;
    color: #000000;
    margin-top: 1px;
    text-align: left;
  }}
  .fig-row {{
    display: grid;
    grid-template-columns: 66% 32%;
    column-gap: 2%;
    align-items: center;
    margin-top: 4px;
  }}
  .col-right .fig-row {{
    grid-template-columns: 70% 28%;
  }}
  .fig-row img {{
    width: 100%;
    max-height: 185px;
    object-fit: contain;
    display: block;
  }}
  .col-right .fig-row img {{
    max-height: 225px;
  }}

  /* FULL-WIDTH CONCLUSIONS (PRE-FOOTER ALINHADO AS 2 COLUNAS) */
  .conclusions-full {{
    margin-top: 10px;
    padding: 4px 2px 2px 2px;
  }}
  .conclusions-grid {{
    display: grid;
    grid-template-columns: 47.2% 49.2%;
    column-gap: 3.6%;
    margin-top: 2px;
  }}
  .conclusions-grid ul {{
    margin-top: 0;
  }}
  .fig-row .fig-caption {{
    margin-top: 0;
    font-size: 10.1px;
    line-height: 1.24;
  }}

  /* SEC 1 COMPACT VISUALS (WEBMEDIA FIG + JSON MACRO-THEMES + FULL-WIDTH LANGUAGES) */
  .sec1-visuals {{
    display: grid;
    grid-template-columns: 47.5% 51%;
    gap: 1.5%;
    margin-top: 13px;
    align-items: stretch;
  }}
  .mini-fig-box {{
    background: transparent;
    padding: 0;
    text-align: center;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .mini-fig-box img {{
    width: 100%;
    max-height: 158px;
    object-fit: contain;
    display: block;
    margin: 0 auto;
  }}
  .mini-fig-cap {{
    font-size: 8.8px;
    line-height: 1.18;
    color: #000000;
    margin-top: 2px;
    text-align: left;
  }}
  .json-card {{
    background: #f0f9ff;
    border: 1px solid #7dd3fc;
    border-top: 3px solid #40bcf4;
    border-radius: 4px;
    padding: 4.5px 6px;
    display: flex;
    flex-direction: column;
    justify-content: flex-start;
  }}
  .json-title {{
    font-size: 9.5px;
    font-weight: 800;
    color: #000000;
    margin-bottom: 2px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .json-code {{
    font-family: 'Consolas', 'DejaVu Sans Mono', 'Courier New', monospace;
    font-size: 7.75px;
    line-height: 1.44;
    color: #000000;
    white-space: pre;
    overflow: hidden;
  }}
  .json-code .jk {{
    color: #0369a1;
    font-weight: 700;
  }}
  .json-code .jv {{
    color: #c2410c;
    font-weight: 700;
  }}
  .lang-card {{
    background: #f0f9ff;
    border: 1px solid #7dd3fc;
    border-top: 3px solid #40bcf4;
    border-radius: 4px;
    padding: 4px 7px;
    margin-top: 10px;
  }}
  .lang-title {{
    font-size: 9.3px;
    font-weight: 800;
    color: #000000;
    margin-bottom: 3px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .lang-bars-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    column-gap: 14px;
  }}
  .lang-row {{
    margin-bottom: 2px;
  }}
  .lang-row-label {{
    font-size: 8.5px;
    font-weight: 700;
    color: #000000;
    display: flex;
    justify-content: space-between;
    margin-bottom: 1.5px;
  }}
  .lang-bar {{
    display: flex;
    height: 7px;
    border-radius: 3px;
    overflow: hidden;
    background: #e2e8f0;
  }}
  .lb-pt {{ background: #40bcf4; }}
  .lb-en {{ background: #fe8001; }}
  .lb-es {{ background: #01e054; }}
  .lb-na {{ background: #64748b; }}
  .lb-ot {{ background: #cbd5e1; }}
  .lang-legend {{
    font-size: 8.3px;
    color: #000000;
    margin-top: 3px;
    line-height: 1.18;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .dot {{
    display: inline-block;
    width: 6px;
    height: 6px;
    border-radius: 50%;
    margin-right: 2px;
    vertical-align: middle;
  }}

  /* SEC 2 HYPOTHESES 2x2 GRID */
  .hyp-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    row-gap: 8px;
    column-gap: 5px;
    margin-top: 13px;
  }}
  .hyp-card {{
    background: #fff7ed;
    border: 1px solid #fdba74;
    border-left: 3.5px solid #fe8001;
    border-radius: 4px;
    padding: 3.5px 6px;
    font-size: 10.1px;
    line-height: 1.2;
    color: #000000;
  }}
  .hyp-card strong {{
    display: block;
    font-size: 10.4px;
    color: #9a3412;
    margin-bottom: 1px;
  }}

  /* LINKS INLINE */
  .url-inline {{
    font-family: 'Consolas', 'DejaVu Sans Mono', monospace;
    font-size: 10.5px;
    color: #0369a1;
    font-weight: 700;
  }}

  /* SEC 3 PARETO ROW + BLIND CLASSIFICATION & SCHEMA ROW */
  .sec3-pareto-row {{
    display: grid;
    grid-template-columns: 37% 61%;
    gap: 2%;
    align-items: stretch;
    margin-top: 7px;
  }}
  .sec3-pareto-row .p-step {{
    display: flex;
    flex-direction: column;
    justify-content: center;
  }}
  .sec3-pareto-img {{
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .sec3-pareto-img img {{
    width: 100%;
    max-height: 190px;
    object-fit: contain;
    display: block;
  }}
  .sec3-pareto-cap {{
    font-size: 9.8px;
    line-height: 1.2;
    color: #000000;
    margin-top: 3px;
    text-align: left;
  }}
  .sec3-llm-grid {{
    display: grid;
    grid-template-columns: 44.5% 54%;
    gap: 1.5%;
    margin-top: 12px;
    align-items: stretch;
  }}
  .schema-card {{
    background: #f0fdf4;
    border: 1px solid #86efac;
    border-top: 3px solid #01e054;
    border-radius: 4px;
    padding: 5.5px 6.5px;
    display: flex;
    flex-direction: column;
    justify-content: flex-start;
  }}
  .schema-title {{
    font-size: 9.8px;
    font-weight: 800;
    color: #000000;
    margin-bottom: 3px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .schema-code {{
    font-family: 'Consolas', 'DejaVu Sans Mono', 'Courier New', monospace;
    font-size: 7.45px;
    line-height: 1.48;
    color: #000000;
    white-space: pre;
    overflow: hidden;
  }}
  .schema-code .sk {{
    color: #15803d;
    font-weight: 700;
  }}
  .schema-code .sv {{
    color: #0369a1;
    font-weight: 700;
  }}
  .sec3-bullets {{
    margin-top: 10px;
  }}
  .sec3-bullets li {{
    font-size: 10.6px;
    line-height: 1.25;
    margin-bottom: 2px;
  }}

  /* SEC 4 OVERVIEW MINI-CARDS (2 COLUNAS ENXUTAS) */
  .sec4-overview {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    margin: 2px 0 6px 0;
  }}
  .sec4-pill {{
    background: #fff7ed;
    border: 1px solid #fdba74;
    border-left: 3.5px solid #fe8001;
    border-radius: 4px;
    padding: 4.5px 7px;
    font-size: 10.1px;
    line-height: 1.22;
    color: #000000;
  }}
  .sec4-pill.blue {{
    background: #f0f9ff;
    border-color: #7dd3fc;
    border-left-color: #40bcf4;
  }}
  .sec4-pill strong.pill-head {{
    display: block;
    font-size: 10.4px;
    color: #000000;
    margin-bottom: 1.5px;
  }}

  /* OFFICIAL UFMG FOOTER */
  .footer {{
    padding-top: 0;
    margin-top: 0;
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 8px;
    flex-shrink: 0;
  }}
  .repo-badge {{
    display: flex;
    align-items: center;
    gap: 6px;
    min-height: 58px;
    padding: 7px 7px;
    margin-bottom: 2px;
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-left: 4px solid #40bcf4;
    border-radius: 5px;
    color: #000000;
    line-height: 1.25;
  }}
  .repo-badge.linkedin {{
    border-left-color: #01e054;
  }}
  .repo-badge.scholar {{
    border-left-color: #fe8001;
  }}
  .repo-badge strong {{
    display: block;
    font-size: 9.2px;
    text-transform: uppercase;
    color: #000000;
    letter-spacing: 0.3px;
    margin-bottom: 2px;
  }}
  .repo-badge span {{
    font-family: 'Consolas', 'DejaVu Sans Mono', monospace;
    font-weight: 700;
    font-size: 8.6px;
    color: #000000;
    white-space: nowrap;
  }}
</style>
</head>
<body>

  <!-- HEADER NO ESTILO DO ESQUELETO OFICIAL -->
  <div class="header">
    <h1>Análise Multifatorial de Agressividade e Polarização em Discussões na<br>Plataforma Letterboxd</h1>
    <div class="red-bar"></div>
    <div class="header-meta">
      <div class="course-subtitle">PROJETO ORIENTADO EM COMPUTAÇÃO</div>
      <span class="header-sep" aria-hidden="true">{letterboxd_dots_svg}</span>
      <div class="authors">Caio Santana Trigueiro, Prof. Wagner Meira Jr.</div>
    </div>
    <div class="keywords">
      <strong>Palavras-Chave:</strong> Letterboxd; Cinema Brasileiro; Computação Social; Grandes Modelos de Linguagem (LLMs); Toxicidade vs. Crítica Cultural; Ataques <em>Ad Hominem</em>; Polarização.
    </div>
  </div>

  <!-- 2 COLUMNS -->
  <div class="columns">

    <!-- LEFT COLUMN -->
    <div class="col">

      <!-- SEC 1: TRAJETORIA POS-POC I E PREPARACAO DOS DADOS -->
      <div class="section">
        <div class="section-header blue">
          1. Trajetória Pós-POC I e Preparação dos Dados
        </div>
        <ul>
          <li><strong>Ponto de Partida (POC I):</strong> Base inédita do cinema brasileiro no Letterboxd com <strong>1.737 filmes</strong>, <strong>1,36M reviews</strong> e <strong>37,2k threads</strong> de discussão (77,5k comentários).</li>
          <li><strong>Artigo Publicado (<em>WebMedia 2025</em>):</strong> Estudo <em>"Behind the Stars"</em> (<span class="url-inline">sol.sbc.org.br/index.php/webmedia/article/view/37951</span>) comprovando a normalização algorítmica das notas (<strong><em>r</em> = &minus;0,903</strong>) e modelando <strong>4 perfis de recepção e polarização</strong> via K-Means.</li>
          <li><strong>Novo Coletor Assíncrono (<code>boxdspiderv2</code> &mdash; <span class="url-inline">github.com/caio-santt/boxdspiderv2</span>):</strong> Substituição do Selenium por HTTP assíncrono (<code>curl_cffi</code> + <code>selectolax</code> + <code>aiosqlite</code>), coletando metadados estáticos em <strong>86s</strong> e preservando as métricas sociais da época das reviews (consistência temporal).</li>
          <li><strong>Enriquecimento Semântico e de Idiomas:</strong> Adição de sinopses (99,4%), elenco/equipe completos e subgêneros (<code>themes</code>). Para superar a baixa cobertura nativa de <code>themes</code> (5,6% dos filmes), scripts disponíveis no repositório do projeto (rodapé) (i) imputaram <strong>10 Macro-Temas</strong> nos 660 filmes via consenso entre duas LLMs (<strong>&kappa; = 0,640</strong>) e (ii) detectaram individualmente o idioma de <strong>145.696 textos</strong> (reviews e comentários via <code>"Lingua"</code> em Rust).</li>
        </ul>

        <div class="sec1-visuals">
          <div class="mini-fig-box">
            <img src="{f00}" alt="Perfis K-Means WebMedia 2025">
            <div class="mini-fig-cap"><strong>Perfis K-Means (<em>WebMedia 2025</em>):</strong> 4 curvas de distribuição de notas usadas como régua de polarização.</div>
          </div>

          <div class="json-card">
            <div class="json-title">
              <span>macro_themes.json (660 filmes)</span>
              <span>&kappa; = 0,640</span>
            </div>
            <div class="json-code">{{
  <span class="jk">"Drama Familiar &amp; Cotidiano"</span>: <span class="jv">"22.0% (145)"</span>,
  <span class="jk">"Crime &amp; Violência Urbana"</span>: <span class="jv">"16.1% (106)"</span>,
  <span class="jk">"Comédia, Costumes &amp; Sátira"</span>: <span class="jv">"13.6% (90)"</span>,
  <span class="jk">"Romance, Sexualidade &amp; LGBTQIA+"</span>: <span class="jv">"11.5% (76)"</span>,
  <span class="jk">"Política, História &amp; Justiça Social"</span>: <span class="jv">"10.2% (67)"</span>,
  <span class="jk">"Música, Cultura, Esporte &amp; Biografias"</span>: <span class="jv">"8.9% (59)"</span>,
  <span class="jk">"Terror, Suspense &amp; Fantástico"</span>: <span class="jv">"7.3% (48)"</span>,
  <span class="jk">"Infância &amp; Juventude (Coming-of-Age)"</span>: <span class="jv">"4.7% (31)"</span>,
  <span class="jk">"Natureza &amp; Brasil Regional"</span>: <span class="jv">"3.6% (24)"</span>,
  <span class="jk">"Religião, Espiritualidade &amp; Folclore"</span>: <span class="jv">"2.1% (14)"</span>
}}</div>
          </div>
        </div>

        <div class="lang-card">
          <div class="lang-title">
            <span>Idiomas (<code>"Lingua"</code> &mdash; 145.696 textos)</span>
            <span>24,1% threads multilíngues (8.569 cross-lang)</span>
          </div>
          <div class="lang-bars-grid">
            <div class="lang-row">
              <div class="lang-row-label"><span>Reviews (71.079)</span><span>pt 71,4% | en 22,7% | es 2,2%</span></div>
              <div class="lang-bar">
                <div class="lb-pt" style="width:71.4%"></div>
                <div class="lb-en" style="width:22.7%"></div>
                <div class="lb-es" style="width:2.2%"></div>
                <div class="lb-ot" style="width:3.3%"></div>
                <div class="lb-na" style="width:0.4%"></div>
              </div>
            </div>
            <div class="lang-row">
              <div class="lang-row-label"><span>Comentários (74.617)</span><span>pt 59,9% | en 23,0% | na 4,8%</span></div>
              <div class="lang-bar">
                <div class="lb-pt" style="width:59.9%"></div>
                <div class="lb-en" style="width:23.0%"></div>
                <div class="lb-es" style="width:3.1%"></div>
                <div class="lb-na" style="width:4.8%"></div>
                <div class="lb-ot" style="width:9.2%"></div>
              </div>
            </div>
          </div>
          <div class="lang-legend">
            <span><span class="dot lb-pt"></span>pt &nbsp;&nbsp;<span class="dot lb-en"></span>en &nbsp;&nbsp;<span class="dot lb-es"></span>es &nbsp;&nbsp;<span class="dot lb-na"></span>na/emojis &nbsp;&nbsp;<span class="dot lb-ot"></span>outros 14 idiomas</span>
          </div>
        </div>
      </div>

      <!-- SEC 2: MOTIVACAO, DIFERENCIAL DO LETTERBOXD E HIPOTESES -->
      <div class="section">
        <div class="section-header orange">
          2. Motivações e Hipóteses de Pesquisa
        </div>
        <ul>
          <li><strong>Lacuna na Computação Social:</strong> A hostilidade e a toxicidade online já foram amplamente estudadas em redes generalistas (Twitter/X, Reddit, YouTube), mas inexistem estudos sobre conflito interpessoal no Letterboxd ou voltados à recepção do cinema brasileiro nessa comunidade.</li>
          <li><strong>Riqueza Estrutural do Letterboxd:</strong> Diferente de redes sociais abertas, o Letterboxd organiza interações em torno de obras catalogadas e agrega nativamente metadados quantitativos e qualitativos (nota de 0,5&#9733; a 5,0&#9733;, média e distribuição da comunidade, gêneros e temas), permitindo cruzar comportamento linguístico, posicionamento avaliativo e atributos da obra.</li>
          <li><strong>Salto Metodológico com LLMs:</strong> Classificadores clássicos e léxicos de sentimento falham na crítica cultural por confundirem vocabulário do enredo ou críticas estéticas duras ao filme com ataques reais. LLMs viabilizam análise semântica profunda capaz de separar <strong>crítica ácida à obra/diretor</strong> de <strong>ataques pessoais (<em>ad hominem</em>)</strong> entre usuários.</li>
        </ul>

        <div class="hyp-grid">
          <div class="hyp-card">
            <strong>H1 &mdash; Nota Atribuída e Divergência de Opinião</strong>
            A nota dada pelo avaliador (<code>reviewRating</code>) e o seu distanciamento em relação à média do filme aumentam a probabilidade de o autor sofrer ataques pessoais (<em>ad hominem</em>) nos comentários?
          </div>
          <div class="hyp-card">
            <strong>H2 &mdash; Temática e Polarização da Obra</strong>
            Filmes que abordam temáticas sensíveis (como política e violência) ou que dividem fortemente a opinião do público geram maior proporção de conflitos interpessoais nas discussões?
          </div>
          <div class="hyp-card">
            <strong>H3 &mdash; Idioma na Interação</strong>
            O idioma utilizado na review e nos comentários (incluindo interações multilíngues entre usuários de diferentes línguas) afeta a dinâmica e a frequência de agressividade nas threads?
          </div>
          <div class="hyp-card">
            <strong>H4 &mdash; Tom e Formato da Crítica Original</strong>
            O nível de hostilidade direcionado à obra na review original, a extensão do texto e o uso de ironia/humor influenciam a agressividade das respostas recebidas?
          </div>
        </div>
      </div>

      <!-- SEC 3: METODOLOGIA E DESENHO EXPERIMENTAL -->
      <div class="section">
        <div class="section-header green">
          3. Metodologia: Corte de Pareto e Classificação Cega via LLM
        </div>

        <div class="sec3-pareto-row">
          <div class="p-step">
            <strong>1. Recorte de Pareto e Pareamento</strong>
            <div><strong>660 filmes</strong> (&ge;5 threads) retêm <strong>95,8% das threads (35.623)</strong> e <strong>96,3% dos comentários (74.617)</strong>, pareados com <strong>35.456 reviews singulares</strong> (&ge;5 likes, &ge;15 palavras; total <strong>71.079 itens</strong>).</div>
          </div>
          <div class="sec3-pareto-img">
            <img src="{f01}" alt="Curva de Pareto">
          </div>
        </div>
        <div class="sec3-pareto-cap"><strong>Figura 1:</strong> Curva de concentração de Pareto nos 1.737 filmes (38,0% dos títulos concentram 95,8% das threads).</div>

        <div class="sec3-llm-grid">
          <div class="p-step">
            <strong>2. Classificação Cega (<em>Blind Prompting</em>)</strong>
            Inferência estruturada em <strong>N = 20.768</strong> registros (100% das 16.768 threads com 2 ou mais comentários + 4.000 singulares) recebendo apenas título/ano, sinopse curta, review e comentários (até 35, marcando <code>[AUTOR DA REVIEW]</code>) &mdash; com prompt <strong>cego</strong> a notas, temas, likes e idioma.
          </div>
          <div class="schema-card">
            <div class="schema-title">
              <span>output_schema.json</span>
              <span>7 campos (thread)</span>
            </div>
            <div class="schema-code">{{
  <span class="sk">"review_attack_on_work"</span>: <span class="sv">"NONE|MILD|HARSH"</span>,
  <span class="sk">"review_attack_on_people"</span>: <span class="sv">"NONE|PROVOC.|INSULT"</span>,
  <span class="sk">"review_is_ironic_or_meme"</span>: <span class="sv">true | false</span>,
  <span class="sk">"thread_dynamics"</span>: <span class="sv">"FRIENDLY|DEBATE|WORK|CONFLICT"</span>,
  <span class="sk">"comment_ad_hominem_level"</span>: <span class="sv">"NONE|SARCASM|DIRECT"</span>,
  <span class="sk">"ad_hominem_target"</span>: <span class="sv">"NONE|AUTHOR|OTHER|BOTH"</span>,
  <span class="sk">"hostile_comments_count"</span>: <span class="sv">"int &gt;= 0"</span>
}}</div>
          </div>
        </div>

        <ul class="sec3-bullets">
          <li><strong>Modelos (Ollama, <em>Structured Outputs</em>, <code>temp=0.0</code>):</strong> comparados <code>mistral-small:22b</code> e <code>olmo-3.1:32b-instruct</code> em piloto estratificado; escolhido <code>mistral-small:22b</code> (44% mais rápido mantendo aderência ao schema) para a inferência em escala.</li>
          <li><strong>Regras de classificação:</strong> reviews singulares utilizam apenas os 3 primeiros campos do schema, e referências à violência do enredo do filme não são contabilizadas como ataque.</li>
        </ul>
      </div>

      <!-- SEC 4 (INICIO NA COLUNA ESQUERDA): RESULTADOS GERAIS -->
      <div class="section">
        <div class="section-header orange">
          4. Resultados: Crítica à Obra vs. Ad Hominem e o "Efeito Isca"
        </div>
        <ul>
          <li><strong>Panorama Geral (N = 20.768):</strong> <strong>41,1%</strong> das threads têm crítica à obra (<strong>14,0%</strong> ácida), mas apenas <strong>6,96%</strong> (1.167) contêm ataques pessoais (<em>ad hominem</em>) nos comentários.</li>
          <li><strong>Ironia/Meme como Motor de Engajamento (<em>Bait</em>):</strong> Reviews comentadas usam quase o <strong>dobro de ironia/meme</strong> (<strong>18,0%</strong> vs. 9,6% nas singulares), indicando uso de humor/sarcasmo para estimular engajamento e comentários.</li>
        </ul>
      </div>

    </div>

    <!-- RIGHT COLUMN -->
    <div class="col col-right">

      <!-- SEC 4 (CONTINUACAO NA COLUNA DIREITA): POPULARIDADE, NOTA E EFEITO ISCA -->
      <div class="section">
        <div class="fig-box" style="margin-top: 0;">
          <img src="{f09}" alt="Popularidade e Engajamento vs Hostilidade">
          <div class="fig-caption"><strong>Figura 2:</strong> (A) Ao sair do nicho (&lt;2k views) para filmes mainstream (&ge;50k views), o ataque à obra cai (16,8% &rarr; 10,0%), mas o <em>ad hominem</em> <strong>mais que dobra (4,3% &rarr; 9,7%)</strong>. (B) Threads com insulto direto geram <strong>quase o dobro de comentários</strong> (5,9 vs. 3,0 sem conflito), mantendo média similar de likes (42,8 vs. 46,2).</div>
        </div>

        <div class="fig-box" style="margin-top:4px;">
          <img src="{f06}" alt="Nota do Reviewer e Efeito Isca">
          <div class="fig-caption"><strong>Figura 3:</strong> (A) Mesmo com a LLM cega à nota, o <em>ad hominem</em> cai monotonicamente de <strong>15,6% (0,5&ndash;1,5&#9733;)</strong> para <strong>4,2% (5,0&#9733;)</strong>. (B) Assimetria do "Efeito Isca": divergir para cima (&Delta; &ge; +0,8&#9733;) não gera hostilidade extra (4,9%), mas avaliar &ge;2&#9733; abaixo da média do filme dispara o <em>ad hominem</em> para <strong>24,9% (5,1x acima do consenso)</strong>.</div>
        </div>
      </div>

      <!-- SEC 5: MACRO-TEMAS, POLARIZACAO E CHOQUE CULTURAL -->
      <div class="section">
        <div class="section-header blue">
          5. Fatores Temáticos, Polarização e "Nacionalismo Defensivo"
        </div>

        <div class="fig-box">
          <img src="{f07}" alt="Hostilidade por Macro-Tema" style="max-height: 212px;">
          <div class="fig-caption"><strong>Figura 4:</strong> Ranking de <em>Ad Hominem</em> por Macro-Tema: <strong>Política, História &amp; Justiça Social (9,0%)</strong>, <strong>Comédia, Costumes &amp; Sátira (8,4%)</strong> e <strong>Crime &amp; Violência Urbana (7,6%)</strong> lideram os conflitos pessoais &mdash; mais que o dobro de <em>Terror/Fantástico (4,5%)</em> e <em>Religião/Folclore (3,6%)</em>.</div>
        </div>

        <div class="fig-box" style="margin-top:4px;">
          <img src="{f08}" alt="Perfis K-Means e Choque Cultural EN->PT">
          <div class="fig-caption"><strong>Figura 5:</strong> (A) Nos perfis do <em>WebMedia 2025</em>, filmes mal avaliados (<em>Tepid/Balanced</em>) sofrem ataques <strong>à obra (38,4%)</strong>, enquanto o perfil <strong><em>Polarizing</em> lidera em ataques entre usuários (9,0% vs. 5,4% em <em>Highly-Rated</em>)</strong>. (B) <strong>Nacionalismo Defensivo:</strong> quando um estrangeiro elogia um filme brasileiro (<code>EN&rarr;PT</code> &ge;3,5&#9733;), a hostilidade é baixa (5,9%); mas quando dá nota baixa (<code>EN&rarr;PT</code> &le;2,5&#9733;), o <em>ad hominem</em> explode para <strong>30,1% (3,2x maior que brasileiros criticando em <code>PT&rarr;PT</code>, 9,3%)</strong>.</div>
        </div>

        <div class="fig-box" style="margin-top:4px;">
          <img src="{f10}" alt="Contagio da Agressividade e Amortecedores">
          <div class="fig-caption"><strong>Figura 6:</strong> (A) <strong>Contágio da Agressividade:</strong> críticas construtivas quase não atraem mais ataques que elogios (6,5% vs. 5,0%), mas atacar a obra de forma hostil eleva o revide pessoal para <strong>16,2%</strong>. (B) <strong>Amortecedores:</strong> o uso de ironia/meme (4,1% vs. 7,6%) e críticas longas fundamentadas &ge;100 palavras (4,4% vs. 8,5% em curtas) reduzem o <em>ad hominem</em> pela metade.</div>
        </div>
      </div>

      <!-- SEC 6: CONCLUSOES (NA COLUNA DIREITA) -->
      <div class="section">
        <div class="section-header green">
          6. Conclusões e Contribuições Principais
        </div>
        <ul>
          <li><strong>Distinção Metodológica Crítica:</strong> Separar <em>ataque à obra</em> de <em>ataque pessoal</em> via LLMs com anotação cega mostra que a comunidade tolera críticas negativas construtivas (6,5% de <em>ad hominem</em>), concentrando ataques à obra em filmes fracos (38,4% em <em>Tepid/Balanced</em>) e ataques pessoais em filmes polarizados (9,0%) e mainstream (&ge;50k views: 9,7% vs. 4,3% no nicho).</li>
          <li><strong>Os 4 Gatilhos do Conflito Interpessoal no Letterboxd Brasileiro:</strong> (1) <em>Efeito Isca</em> (&Delta; &le; &minus;2,0&#9733; eleva o <em>ad hominem</em> em 5,1x para 24,9%); (2) <em>Contágio da Hostilidade</em> (reviews que atacam hostilmente a obra sofrem 2,5x mais ataques pessoais: 16,2%); (3) <em>Temática Sociopolítica</em> (9,0% em Política, História &amp; Justiça Social); e (4) <em>Nacionalismo Defensivo</em> (30,1% de <em>ad hominem</em> contra críticas negativas estrangeiras respondidas em português).</li>
        </ul>
      </div>

    </div>

  </div>

  <!-- OFFICIAL UFMG FOOTER EXTRACTED FROM SKELETON SVG -->
  <div class="footer">
    <div>{left_footer_svg}</div>
    <div class="repo-badge">
      <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="#000000" style="flex-shrink:0;">
        <path d="M12 .297c-6.63 0-12 5.373-12 12 0 5.303 3.438 9.8 8.205 11.385.6.113.82-.258.82-.577 0-.285-.01-1.04-.015-2.04-3.338.724-4.042-1.61-4.042-1.61C4.422 18.07 3.633 17.7 3.633 17.7c-1.087-.744.084-.729.084-.729 1.205.084 1.838 1.236 1.838 1.236 1.07 1.835 2.809 1.305 3.495.998.108-.776.417-1.305.76-1.605-2.665-.3-5.466-1.332-5.466-5.93 0-1.31.465-2.38 1.235-3.22-.135-.303-.54-1.523.105-3.176 0 0 1.005-.322 3.3 1.23.96-.267 1.98-.399 3-.405 1.02.006 2.04.138 3 .405 2.28-1.552 3.285-1.23 3.285-1.23.645 1.653.24 2.873.12 3.176.765.84 1.23 1.91 1.23 3.22 0 4.61-2.805 5.625-5.475 5.92.42.36.81 1.096.81 2.22 0 1.606-.015 2.896-.015 3.286 0 .315.21.69.825.57C20.565 22.092 24 17.592 24 12.297c0-6.627-5.373-12-12-12"/>
      </svg>
      <div>
        <strong>Repositório do Projeto</strong>
        <span>github.com/caio-santt/poc2-letterboxd</span>
      </div>
    </div>
    <div class="repo-badge linkedin">
      <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="#000000" style="flex-shrink:0;">
        <path d="M20.447 20.452h-3.554v-5.569c0-1.328-.027-3.037-1.852-3.037-1.853 0-2.136 1.445-2.136 2.939v5.667H9.351V9h3.414v1.561h.046c.477-.9 1.637-1.85 3.37-1.85 3.601 0 4.267 2.37 4.267 5.455v6.286zM5.337 7.433a2.062 2.062 0 0 1-2.063-2.065 2.064 2.064 0 1 1 2.063 2.065zm1.782 13.019H3.555V9h3.564v11.452zM22.225 0H1.771C.792 0 0 .774 0 1.729v20.542C0 23.227.792 24 1.771 24h20.451C23.2 24 24 23.227 24 22.271V1.729C24 .774 23.2 0 22.222 0h.003z"/>
      </svg>
      <div>
        <strong>LinkedIn</strong>
        <span>linkedin.com/in/caio-santana-t</span>
      </div>
    </div>
    <div class="repo-badge scholar">
      <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="#000000" style="flex-shrink:0;">
        <path d="M5.242 13.769L0 9.5 12 0l12 9.5-5.242 4.269C17.548 11.249 14.978 9.5 12 9.5c-2.977 0-5.548 1.748-6.758 4.269zM12 10a7 7 0 1 0 0 14 7 7 0 0 0 0-14z"/>
      </svg>
      <div>
        <strong>Google Scholar</strong>
        <span>scholar.google.com/citations?user=i5WLWMcAAAAJ</span>
      </div>
    </div>
    <div>{right_footer_svg}</div>
  </div>

</body>
</html>
"""


def main() -> None:
    html_content = build_html()
    html_path = POSTER_DIR / "poster_poc2_piloto.html"
    pdf_path = POSTER_DIR / "poster_poc2_piloto.pdf"
    png_path = POSTER_DIR / "poster_poc2_piloto.png"

    html_path.write_text(html_content, encoding="utf-8")
    print(f"HTML salvo em {html_path}")

    chrome_exe = "/mnt/c/Program Files/Google/Chrome/Application/chrome.exe"
    win_html_str = subprocess.check_output(["wslpath", "-w", str(html_path)]).decode().strip()
    win_pdf_str = subprocess.check_output(["wslpath", "-w", str(pdf_path)]).decode().strip()

    subprocess.run(
        [
            chrome_exe,
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={win_pdf_str}",
            win_html_str,
        ],
        check=True,
    )

    subprocess.run(
        ["pdftoppm", "-png", "-r", "96", "-singlefile", str(pdf_path), str(POSTER_DIR / "poster_poc2_piloto")],
        check=True,
    )
    final_pdf = POSTER_DIR / "poster_poc2_final_60x90cm.pdf"
    shutil.copy2(pdf_path, final_pdf)
    print(f"Poster atualizado com sucesso (60x90 cm nativo):\n  HTML:  {html_path}\n  PDF:   {pdf_path}\n  FINAL: {final_pdf}\n  PNG:   {png_path}")


if __name__ == "__main__":
    main()
