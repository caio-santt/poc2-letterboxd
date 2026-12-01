# Relatório Estatístico Parcial/Final para o Pôster (N = 20,768 registros | 660 filmes)

- **Threads analisadas:** `16,768` | **Reviews singulares analisadas:** `4,000`

## 1. Visão Geral (Ataque à Obra vs. Ataque a Pessoas)
- **Threads com Ataque Hostil à Obra (`HARSH_HOSTILE_ATTACK_ON_WORK`):** `14.03%` (vs. `16.77%` nas singulares)
- **Threads com Crítica Construtiva (`MILD_OR_CONSTRUCTIVE_CRITIQUE`):** `27.07%` (vs. `34.35%` nas singulares)
- **Threads onde a Review já provoca/ataca o público (`review_attack_on_people != NONE`):** `1.04%` (vs. `3.88%` nas singulares)
- **Threads com Agressividade Interpessoal (*Ad Hominem*) nos Comentários:** **`6.96%`** (`2.09%` Sarcasmo/Agressão Passiva + `4.87%` Insulto Direto)
  - Alvo = Autor da Review: `5.21%` | Alvo = Outros Comentadores: `1.87%`

## 2. Efeito da Nota Dada pelo Reviewer (`reviewRating`)
- **0.5★–1.5★ (Baixa) (n=1950):** Ad Hominem na thread = **`15.64%`** | Autor insultado = **`13.18%`** | Ataque ácido à obra = `57.23%`
- **2.0★–2.5★ (Média-Baixa) (n=1591):** Ad Hominem na thread = **`10.81%`** | Autor insultado = **`9.18%`** | Ataque ácido à obra = `24.01%`
- **3.0★–3.5★ (Média) (n=3203):** Ad Hominem na thread = **`6.93%`** | Autor insultado = **`4.84%`** | Ataque ácido à obra = `7.68%`
- **4.0★–4.5★ (Alta) (n=5256):** Ad Hominem na thread = **`4.89%`** | Autor insultado = **`3.22%`** | Ataque ácido à obra = `5.12%`
- **5.0★ (Máxima) (n=3799):** Ad Hominem na thread = **`4.16%`** | Autor insultado = **`2.79%`** | Ataque ácido à obra = `5.13%`

## 3. Efeito Isca (Divergência $r_{\text{review}} - \mu_{\text{filme}}$)
- **Muito Abaixo (Δ ≤ -2.0★) (n=1083):** Qualquer Ad Hominem = **`24.93%`** | Insulto Direto = **`20.50%`**
- **Abaixo (-2.0 < Δ ≤ -0.8★) (n=2501):** Qualquer Ad Hominem = **`9.92%`** | Insulto Direto = **`6.56%`**
- **No Consenso (|Δ| < 0.8★) (n=9590):** Qualquer Ad Hominem = **`4.87%`** | Insulto Direto = **`3.22%`**
- **Acima (Δ ≥ +0.8★) (n=2625):** Qualquer Ad Hominem = **`4.91%`** | Insulto Direto = **`3.35%`**

## 4. Ranking de Hostilidade por Macro-Tema
- **Política, Ditadura & Justiça Social (n=2757):** Ad Hominem nos comentários = **`9.00%`** | Ataque à obra = `10.88%`
- **Comédia & Sátira Social (n=2179):** Ad Hominem nos comentários = **`8.40%`** | Ataque à obra = `20.19%`
- **Crime & Violência Urbana (n=3391):** Ad Hominem nos comentários = **`7.61%`** | Ataque à obra = `12.27%`
- **Música, Cultura & Biografias (n=1006):** Ad Hominem nos comentários = **`7.36%`** | Ataque à obra = `15.01%`
- **Infância, Juventude & Coming-of-Age (n=660):** Ad Hominem nos comentários = **`7.27%`** | Ataque à obra = `21.06%`
- **Romance, Sexualidade & LGBTQIA+ (n=1320):** Ad Hominem nos comentários = **`6.14%`** | Ataque à obra = `18.26%`
- **Natureza & Brasil Regional/Sertão (n=457):** Ad Hominem nos comentários = **`5.69%`** | Ataque à obra = `10.72%`
- **Drama Familiar & Cotidiano (n=3308):** Ad Hominem nos comentários = **`5.29%`** | Ataque à obra = `13.30%`
- **Terror, Suspense & Fantástico (n=1497):** Ad Hominem nos comentários = **`4.48%`** | Ataque à obra = `10.15%`
- **Religião, Espiritualidade & Folclore (n=193):** Ad Hominem nos comentários = **`3.63%`** | Ataque à obra = `12.44%`

## 5. Perfis K-Means (WebMedia 2025) e Choque Cultural de Idioma
- **Perfil Highly-Rated (n=6375):** Ad Hominem = **`5.41%`** | Ataque à obra = `10.02%`
- **Perfil Well-Distributed (n=3066):** Ad Hominem = **`6.03%`** | Ataque à obra = `17.32%`
- **Perfil Tepid/Balanced (n=1817):** Ad Hominem = **`7.82%`** | Ataque à obra = `38.36%`
- **Perfil Polarizing (n=5510):** Ad Hominem = **`8.98%`** | Ataque à obra = `8.80%`
- **Idioma Monolíngue PT → PT (n=8074):** Ad Hominem = **`5.54%`** | Conflito Interpessoal = `3.05%`
- **Idioma Monolíngue EN → EN (n=2264):** Ad Hominem = **`4.15%`** | Conflito Interpessoal = `1.68%`
- **Idioma Cruzado PT → EN (n=3424):** Ad Hominem = **`9.02%`** | Conflito Interpessoal = `5.72%`
- **Idioma Choque Cultural EN → PT (n=1593):** Ad Hominem = **`12.12%`** | Conflito Interpessoal = `8.29%`

## 6. Popularidade (Views) e Engajamento (Likes e Comentários)
- **Popularidade Nicho (< 2k views) (n=1328):** Ad Hominem = **`4.29%`** | Ataque à obra = `16.79%`
- **Popularidade Médio (2k – 10k views) (n=5257):** Ad Hominem = **`5.55%`** | Ataque à obra = `17.33%`
- **Popularidade Popular (10k – 50k views) (n=5717):** Ad Hominem = **`6.72%`** | Ataque à obra = `13.50%`
- **Popularidade Mainstream / Hit (≥ 50k views) (n=4466):** Ad Hominem = **`9.72%`** | Ataque à obra = `9.99%`
- **Engajamento Sem Conflito (Ad Hominem = NONE) (n=15601):** Média Likes = **`46.2`** | Média Comentários = **`3.0`**
- **Engajamento Sarcasmo / Agressão Passiva na Thread (n=351):** Média Likes = **`22.3`** | Média Comentários = **`4.4`**
- **Engajamento Insulto Pessoal Direto (DIRECT_AD_HOMINEM) (n=816):** Média Likes = **`42.8`** | Média Comentários = **`5.9`**
