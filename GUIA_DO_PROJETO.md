# Guia do Projeto — Red-team de Verificação Facial contra Deepfake

> Documento de referência para retomar o projeto. **Verificado contra o estado real do repositório em 15/11/2026** (imports conferidos por `grep`, versões lidas do `.venv`, números lidos dos arquivos em `app/results/`); **experimento por câmera virtual acrescentado e conferido em 16/11/2026** (números de `vcam_resultados.txt`, `vcam_sessoes.csv`, `validade_vcam.txt`). Onde algo é incerto, está marcado como **(incerto)**.

---

## 1. Visão geral

O projeto é um **red teaming** (avaliação de vulnerabilidade) de um sistema de **verificação facial** contra ataques de **deepfake por face swap injetado no laço de captura** (duas condições ao vivo: **emulada** no laço e por **câmera virtual** v4l2loopback — esta **executada**; ver §8.7, §7 e `PROTOCOLO_VCAM.md`).

- **Sistema-vítima:** `YOLOv8-Face` (detecção + 5 landmarks) → `AdaFace IR-50` (embedding facial de 512 dimensões, treinado no WebFace4M) → **similaridade cosseno** vs. um limiar.
- **Ataque:** `FaceFusion / inswapper_128` troca o rosto da vítima no quadro do atacante (deepfake).
- **Métrica:** **ASR (Attack Success Rate)** = fração de ataques cuja similaridade ≥ limiar (o sistema "aceita" o deepfake como sendo a vítima).

Três cenários, hoje unificados na mesma metodologia:

| Cenário | O que é | Arquivo que roda |
|---|---|---|
| **LFW** | foto × foto (benchmark acadêmico) | `app/reverify_lfw_jeito12.py` |
| **YTF** | vídeo × vídeo (YouTube Faces, protocolo de média de frames) | `app/reverify_ytf_jeito12.py` |
| **Real-time** (emulada) | webcam ao vivo, ASR medido dentro do loop | `app/realtime_live_attack.py` |
| **Real-time** (câmera virtual) | webcam → FaceFusion → `/dev/video10`, lido por processo independente (YOLOv8-Face+AdaFace) | `app/rodar_sessoes_vcam.py` (ver §8.7) |

---

## 2. O que mudou e por quê (narrativa das decisões)

### 2.1. Reconstrução do ambiente (máquina nova RTX 4050 Laptop, 6 GB)
A máquina antiga (RTX A5500, 24 GB) e duas pastas (`yolo8face_adaface/`, `facefusion/`) foram perdidas. O ambiente foi reconstruído do zero, **confirmado no `.venv`**:
- Python **3.11.16**, `torch 2.6.0+cu124`, `torchvision 0.21.0+cu124` (CUDA 12.4, cuDNN 9.1.0), `onnxruntime-gpu 1.24.4`.
- **FaceFusion fixado na tag 3.6.1** (clonado em `facefusion/`; a API muda em 3.7+).
- Câmera virtual: módulo de kernel **v4l2loopback 0.15.3** (`dkms`) + `v4l-utils` — cria `/dev/video10` (§3.5, §8.7).
- Wrapper `yolo8face_adaface/` reconstruído do zero (backbone AdaFace oficial + YOLOv8-Face), sem depender de HuggingFace/transformers.
- `onnxruntime.preload_dlls()` no import acha as libs CUDA/cuDNN do torch; `pre_check()` baixa os modelos do FaceFusion.

### 2.2. Conserto do gargalo do real-time (detecção tripla → única)
A versão antiga rodava **3 detectores por frame** (YOLO avulso + detecção interna do FaceFusion + YOLO dentro do AdaFace), estourando os 6 GB. A versão nova reaproveita a **detecção única do FaceFusion** (bbox + 5 landmarks) tanto para o swap quanto para a verificação. Com isso, a verificação AdaFace custa ~4 ms e o **ASR passou a ser medido AO VIVO, dentro do loop** — não mais offline (salvar frames e calcular depois), que foi um ponto da revisão do protocolo.

### 2.3. "Jeito 1" vs "Jeito 2" (a mesma régua)
- **Jeito 1** = recorte cru da bounding box + canais **RGB**. É o pré-processamento legado do pipeline original.
- **Jeito 2** = **alinhamento ArcFace de 5 pontos** (transformação de similaridade para o template canônico 112×112) + canais **BGR**. É o pré-processamento que o AdaFace espera.

LFW, YTF e real-time usavam pré-processamentos diferentes, então os ASRs **não eram comparáveis**. A unificação no Jeito 2 colocou os três na mesma régua. Efeito medido (`*_thresholds_jeito12.txt`): a genuína sobe (ex.: LFW 0.458→0.668), a do ataque sobe (LFW 0.470→0.762) e o impostor cai — ou seja, **separa melhor as classes**, não é truque para inflar o ASR.

### 2.4. Ablação do YTF (alinhamento vs. cor)
Para saber qual variável causou o salto do ASR, uma ablação 2×2 nas mesmas pares (`app/results/ablation_ytf.txt`):

| Condição | EER | ASR@0.60 |
|---|---|---|
| A — cru+RGB (jeito 1) | 8.90% | 23.3% |
| B — cru+BGR | 8.00% | 27.7% |
| C — alinhado+RGB | 4.20% | 87.0% |
| **D — alinhado+BGR (jeito 2)** | **4.10%** | **91.0%** |

- **Alinhamento é o motor:** +63 a +64 pontos de ASR@0.60.
- **Cor é pequena, mas BGR é a correta:** menor EER que RGB em todas as condições → confirma empiricamente a convenção do AdaFace. O Jeito 2 **não** está com a cor trocada.
- **A baseline YTF original era subótima:** seu EER era **23.56%** vs. **3.56%** agora. Até o nosso recorte *sem* alinhamento (EER 8.9%) supera o `aligned_images_DB` original (23.56%) — ele usa um template de alinhamento diferente do que o AdaFace espera. O salto reflete **consertar uma baseline fraca**, não inflar o ataque.

### 2.5. Controles negativos do real-time
Dúvida legítima: "deu tudo certo, não é bug?" Controle em imagens estáticas (`scratchpad`, reproduzível) mostrou, em média:
- deepfake vs. **outra foto** da vítima = **0.736** (perto da genuína real dela, 0.78) → reconstrói a **identidade**, não é self-match;
- deepfake vs. **pessoa real** da câmera = 0.078; vs. **impostor** = 0.062; **passthrough** (rosto real vs. vítima) = 0.019.
→ O AdaFace **rejeita** corretamente impostor e rosto real, e só é enganado pelo deepfake. O ~93% ao vivo é **ataque real**.

### 2.6. Blindagem da referência + calibração por FAR
- **Blindagem:** a referência de verificação passou a ser uma **imagem/vídeo DIFERENTE** da usada como fonte do swap (antes era a mesma → inflava a similaridade). Resultado em `app/results/blindado_lfw_ytf.txt`.
- **Por que abandonar 0.45/0.60 fixos:** nesses limiares a aceitação de usuários **genuínos** (TPR) seria **LFW 76.3% @0.60** e **YTF 46.8% @0.60** — ou seja, rejeitariam 24–53% dos legítimos. Não são ponto de operação válido.
- **Número headline (blindado + calibrado por FAR@1%):** **LFW ≈ 96.0%**, **YTF ≈ 87.3%** (e 95.7% / 83.8% em FAR@0.1%). É o que sobrevive às críticas de self-match e de limiar arbitrário.

---

## 3. Mapa de arquivos (confirmado por `grep` de imports)

### 3.1. FUNDAMENTAIS (o coração hoje)
- **`yolo8face_adaface/src/__init__.py`** — classe `AdaFaceVerifier`. Carrega o AdaFace; métodos `detect()` (bbox+5 landmarks), `get_embedding(img, bbox=, landmarks=, align=)` e `verify()`. O flag `align` escolhe Jeito 2 (padrão, `True`) ou Jeito 1 (`False`).
- **`yolo8face_adaface/src/utils.py`** — detector YOLOv8-Face (singleton), `align_face()` (5 pontos → `ARCFACE_REF_112`), `preprocess_aligned()` (BGR, Jeito 2), `preprocess_image()` (crop+RGB, Jeito 1), `get_similarity()` (cosseno).
- **`yolo8face_adaface/src/net.py`** — backbone IR-50 do AdaFace (`build_model('ir_50', mode='ir')`).
- **`yolo8face_adaface/configs/config.yaml`** — config do verificador (device, checkpoint, pesos YOLO, limiares 0.45/0.60). Não tem chave `align`, então o padrão é Jeito 2.
- **`app/neural_face_swap.py`** — motor de swap via FaceFusion inswapper_128. Expõe `NeuralFaceSwapper` (`swap_and_locate()` devolve frame+bbox+landmarks) e `swap_pair(src, tgt)` (swap in-process, modelos ficam na VRAM → ~0.12 s/swap no LFW).

### 3.2. ATIVOS (rodam o pipeline atual)
- **`app/reverify_lfw_jeito12.py`** — LFW nos dois jeitos: regenera 3000 swaps (in-process) + baseline 6000 pares + ROC/EER/FAR + figura.
- **`app/reverify_ytf_jeito12.py`** — YTF nos dois jeitos (protocolo vídeo-a-vídeo, média de 5 frames, detecção+alinhamento por frame nos frames crus).
- **`app/ablation_ytf.py`** — ablação 2×2 (alinhamento × cor), reusa swaps do disco.
- **`app/blindar_refs.py`** — re-verifica LFW e YTF com referência **separada** (blindada).
- **`app/figura_distribuicoes.py`** — gera a figura das distribuições self vs. blindado.
- **`app/figuras_monografia.py`** — gera as figuras da monografia feitas só de CSVs (`fig_limiar_calibrado` = Figura 1, `fig1_roc`, `fig2_asr`, `fig3_tempo_real`); só CPU, reprodutível (limiares recalculados dos scores).
- **`app/figuras_qualitativas.py`** — figuras com imagens (`fig_exemplos_lfw`, `fig_steve_waugh`, `fig_controles_ataque`, `fig_alinhamento`, `fig_pose_fonte`, `fig_serie_temporal`, `fig_exemplo_ytf`) em `app/results/figuras_qualitativas/`. Limiares da LFW e da YTF lidos dos CSVs; as figuras do cenário ao vivo usam os limiares registrados.
- **`app/realtime_live_attack.py`** — ataque real-time na webcam, ASR ao vivo, HUD, servidor MJPEG, gravação, log CSV.
- **`app/rodar_sessoes.py`** — executor do protocolo multi-sessão: lê `sessoes_plano.json` e roda as sessões (ATAQUE/PASSTHROUGH) chamando `realtime_live_attack.py` por subprocess, uma identidade por vez.
- **`app/agg_sessoes_realtime.py`** — agrega as sessões de ataque: ASR por **sessão** (mediana ≥ limiar LFW) + IC de Wilson.
- **`app/analise_controles_realtime.py`** — agrega os controles impostor (frames PASSTHROUGH): % de sessões aceitas nos limiares do LFW (esperado ~0%).
- **`app/controle_intraclasse.py`** — valida cada sessão: similaridade genuína A-B da vítima (fotoA×fotoB) + nº de rostos por foto (diagnostica referências corrompidas).
- **`app/separacao_sessoes_ao_vivo.py`** — separação ataque × controle nas duas condições do cenário ao vivo: d de Cohen (dp combinado) e Mann-Whitney exato unilateral sobre as medianas por sessão. Só lê os logs (`sessoes/`, `sessoes_vcam/*_B.csv`), com a mesma regra de mediana dos agregadores; grava `separacao_ataque_controle.txt`.

### 3.3. DEPENDÊNCIAS (não rodo direto, mas os ativos IMPORTAM — não são lixo)
Fornecem geração de pares reprodutível (seed=42) e funções legadas. Também são, em tese, entry points do pipeline **original** (swaps por `subprocess`, Jeito 1), mas hoje servem como biblioteca.
- **`app/baseline_lfw.py`** → `parse_pairs`, `ensure_lfw_images`, `download_file`, `LFW_DIR`, `PAIRS_FILE`, `FACE_SIZE` e funções legadas (`preprocess_face`, `get_embedding`, `detect_and_crop_face`, `_get_verifier`). Importado por `reverify_lfw_jeito12`, `blindar_refs`, `run_swaps_lfw`, `baseline_ytf`.
- **`app/baseline_ytf.py`** → `get_ytf_identities`, `generate_pairs` (genuíno/impostor, seed), `YTF_DATA_DIR`, `NUM_GENUINE_PAIRS=2500`, `NUM_IMPOSTOR_PAIRS=2500`, `FRAMES_TO_SAMPLE=5`. Importado por `reverify_ytf_jeito12`, `ablation_ytf`, `blindar_refs`, `run_swaps_ytf`. **Nota:** `YTF_DATA_DIR` foi repontado para `data/YouTubeFaces/frame_images_DB` (frames crus). **Atenção (§8.9):** `generate_pairs` sorteia com reposição e não usa a divisão oficial do YTF (2.500 sorteios genuínos = 1.436 pares distintos); `get_ytf_identities` ordena os quadros pelo nome do arquivo, que em ~20% dos vídeos não é a ordem temporal.
- **`app/run_swaps_lfw.py`** → `get_lfw_identities`, `generate_swap_pairs` (seed), `NUM_SWAPS=3000`, `RANDOM_SEED=42`. Importado por `reverify_lfw_jeito12`, `blindar_refs`.
- **`app/run_swaps_ytf.py`** → `generate_attack_pairs` (seed), `NUM_ATTACKS=1000`. Importado por `reverify_ytf_jeito12`, `ablation_ytf`, `blindar_refs`.
- **`app/ytf_anotacoes.py`** → `ponto_ytf(quadro)`: centro do rosto anotado pelo YouTube Faces (`<Pessoa>.labeled_faces.txt`), usado para escolher o rosto da pessoa em quadros com várias pessoas (§8.8). Importado por `reverify_ytf_jeito12`, `ablation_ytf`, `blindar_refs`.

### 3.4. REMOVIDOS nesta versão limpa (eram obsoletos/superados; nada ativo os importava)
> Estes arquivos foram **removidos do repositório** para não confundir o leitor (continuam existindo no repositório original `DeepFake-as-a-Spoofing-Attack` e no histórico). Lista do que era e por quê:
- **`app/realtime_attack_pipeline.py`** — real-time antigo auto-contido (detecção tripla → OOM). Superado por `realtime_live_attack.py`.
- **`app/realtime_api_server.py`** — servidor WebSocket/MJPEG antigo; tinha a verificação removida e salvava frames (ASR offline). Superado.
- **`app/local_virtual_cam.py`** — cliente WebSocket + `pyvirtualcam` da arquitetura distribuída (par do `realtime_api_server`). Superado, mas o `pyvirtualcam` pode ser reaproveitado se um dia for feita a **injeção em Zoom/Meet** (câmera virtual).
- **`app/compute_asr_offline.py`** — cálculo de ASR **offline** (ponto da revisão do protocolo). Superado pela medição ao vivo + `reverify_*`.
- **`app/api.py`** — servidor FastAPI `/verify` usando funções Jeito 1. Não faz parte do pipeline atual.
- **`app/download_ytf.py`** — baixa `aligned_images_DB` (alinhamento do próprio YTF). Superado: usamos `frame_images_DB` (frames crus) baixado manualmente.
- **`app/net.py`** — cópia do backbone; **não é importado por ninguém** (o ativo usa `yolo8face_adaface/src/net.py`). Duplicata.
- **`app/analyze_pose_similarity.py`** — análise de pose antiga; não importada. (aux/antiga)
- **`app/generate_paper_tables.py`** — gera tabelas do paper a partir dos resultados **antigos** (Jeito 1); superado pelos outputs `*_jeito12` / blindado.
- **`app/test_video_similarity.py`** — teste ad-hoc antigo; não importado.

**Limpeza adicional (após `292ed0c`, análise de dependências):** removidos também os restos do pipeline Docker/notebook, sem referência ativa — `pipeline_lfw_adaface.ipynb`, `pipeline_deepfake.ipynb`, `update_notebooks.py`, `test_ff.py`, `Dockerfile`, `docker-compose.gpu.yml`, `docker-compose.cpu.yml`, `passo_a_passo_projeto.txt` (continha os números ANTIGOS 92.8%/34.3%, substituídos pelos blindados/calibrados) e 7 scripts órfãos de `app/utils/` (`benchmark_fps`, `compare_faces`, `generate_paper_plots`, `swap_faces`, `run_experiment`, `run_swaps_experiment`, `test_gpu`). Em `app/utils/` ficaram só `download_lfw.py` (obtenção do LFW) e `visualize_alignment.py` (figura dos 5 landmarks). O `requirements.txt` foi curado para os imports reais (saíram `transformers`, `fastapi`, `uvicorn`, `gdown`; `numpy<2.0` corrigido p/ 2.2.1).

### 3.5. EXPERIMENTO POR CÂMERA VIRTUAL (v4l2loopback) — ver §8.7
Registro prévio e scripts da injeção por câmera virtual (dois processos independentes):
- **`PROTOCOLO_VCAM.md`** — registro prévio do protocolo (commit `f45f69a`, ANTES da coleta); **não editar depois da coleta** (seria adulteração).
- **`setup_vcam.sh`** — carrega o módulo `v4l2loopback` e cria `/dev/video10` (câmera virtual de saída do atacante). Substitui o antigo `setup_realtime.sh` (OBS), movido para `legado/`.
- **`app/gerar_plano_vcam.py`** — gera `app/results/sessoes_plano_vcam.json` + `validade_vcam.txt`: aplica o critério A-B ≥ 0,40 e **continua** o sorteio da semente 42 para a substituta.
- **`app/vcam_atacante.py`** (Processo A) — webcam → FaceFusion inswapper_128 → `/dev/video10`; mede a similaridade **emulada** no laço (log `*_A.csv`). Flags `--preview` e `--ocultar-similaridade`.
- **`app/vcam_verificador.py`** (Processo B) — lê `/dev/video10` com o próprio **YOLOv8-Face + AdaFace**; log `*_B.csv` (**resultado oficial**); colunas `detectado`, `n_rostos`, `duplicado` (regras §3.3/§3.4 do protocolo).
- **`app/rodar_sessoes_vcam.py`** — executor: sobe A e B por sessão; passa `--preview` e `--ocultar-similaridade` por padrão.
- **`app/agg_sessoes_vcam.py`** — agrega por sessão (mediana ≥ limiar; Wilson; sensibilidade; pareado emulado×canal com Wilcoxon) → `vcam_resultados.txt`, `vcam_sessoes.csv`.
- **`app/results/sessoes_vcam/`** — logs: **oficiais na raiz** (`atq_*`, `imp_*`), **testes em `testes/`** (fora da análise).

---

## 4. Como rodar (comandos exatos)

Sempre a partir da raiz do repositório. O `.venv` já tem tudo; use `.venv/bin/python` direto (não precisa ativar), ou `source .venv/bin/activate`.

| Comando | Gera | Tempo aprox. | Pico VRAM |
|---|---|---|---|
| `.venv/bin/python app/reverify_lfw_jeito12.py` | `lfw_scores_jeito12.csv`, `lfw_swap_attack_jeito12.csv`, `lfw_thresholds_jeito12.txt`, `lfw_jeito1_vs_jeito2.png`; swaps em `data/lfw/swaps/` | ~7–15 min (baixa LFW ~233 MB e regenera 3000 swaps na 1ª vez; reusa depois) | ~2.7 GB |
| `.venv/bin/python app/reverify_ytf_jeito12.py` | `ytf_*_jeito12.*`, `ytf_jeito1_vs_jeito2.png`; swaps em `data/YouTubeFaces/swaps/` | ~12 min | ~2.7 GB |
| `N_BASE_EACH=500 N_ATTACK=300 .venv/bin/python app/ablation_ytf.py` | `ablation_ytf.txt`, `ablation_spotcheck/` | ~8 min (reusa swaps, sem FaceFusion) | ~0.5 GB |
| `.venv/bin/python app/blindar_refs.py` | `blindado_lfw_ytf.txt`, `lfw_attack_blindado_scores.csv`, `ytf_attack_blindado_scores.csv` | ~5–8 min | ~0.5 GB |
| `.venv/bin/python app/figura_distribuicoes.py` | `distribuicoes_blindado.png` | ~seg | — (só CPU, lê os CSVs) |
| `.venv/bin/python app/figuras_monografia.py` | `fig_limiar_calibrado.png`, `fig1_roc.png`, `fig2_asr.png`, `fig3_tempo_real.png` (fig3 = câmera virtual c/ emulada sobreposta) | ~seg | — (só CPU, lê os CSVs) |
| `.venv/bin/python app/figuras_qualitativas.py [pasta] [figura ...]` | `app/results/figuras_qualitativas/*.png` (exemplos, steve, controles, alinhamento, pose, serie, ytf) | ~1–3 min | ~0.5 GB |
| `bash setup_vcam.sh` | `/dev/video10` (v4l2loopback) | ~seg (precisa de `sudo`) | — |
| `.venv/bin/python app/gerar_plano_vcam.py` | `sessoes_plano_vcam.json`, `validade_vcam.txt` | ~1–3 min | ~2.7 GB |
| `.venv/bin/python app/rodar_sessoes_vcam.py --modo ATAQUE\|PASSTHROUGH --prefixo atq\|imp --duration 30 --source 0` | `app/results/sessoes_vcam/{atq,imp}_*_{A,B}.csv` | ~30 s/sessão | ~3.0 GB (ataque) / ~0.8 GB (controle) |
| `.venv/bin/python app/agg_sessoes_vcam.py` | `vcam_resultados.txt`, `vcam_sessoes.csv` | ~seg | — (só CPU) |
| `.venv/bin/python app/separacao_sessoes_ao_vivo.py` | `separacao_ataque_controle.txt` (d de Cohen + Mann-Whitney, emulada e câmera virtual) | ~seg | — (só CPU) |

**Pré-requisito do YTF:** `data/YouTubeFaces/frame_images_DB/<Pessoa>/<vídeo>/<frame>.jpg` extraído (o `frame_images_DB.tar.gz` ~11.9 GB, frames CRUS — **não** o `aligned_images_DB`). Os scripts YTF **não** baixam isso sozinhos.

**Real-time (webcam):**
```bash
.venv/bin/python app/realtime_live_attack.py \
  --source 0 \
  --source-image data/dataset_pessoal/originais/victorsorrindoclaro.jpeg \
  --ref-image    data/dataset_pessoal/originais/victorserioclaro.jpeg \
  --duration 60 \
  --record app/results/demo_realtime_blindado.mp4
```
Gera `app/results/realtime_live_log.csv` + o `.mp4`. **8–11 FPS, pico VRAM ~2.7 GB.** Abra `http://localhost:8080/` no navegador para ver o HUD ao vivo.

Flags:
- `--source` — `0` = webcam `/dev/video0`, ou caminho de um vídeo.
- `--source-image` — rosto que será **injetado** (a vítima que o atacante quer imitar); é a fonte do swap.
- `--ref-image` — foto de referência da vítima **DIFERENTE** da fonte do swap (blindagem; sem isso, usa a própria `--source-image` = self, inflado).
- `--record` — salva o vídeo com HUD; `--duration N` para após N s; `--max-frames N`; `--swap-every N` (swap a cada N frames); `--width/--height` (padrão 640×480); `--port` (padrão 8080); `--mode ATAQUE|PASSTHROUGH`.
- Teclas (só com display gráfico): `m` alterna ATAQUE/PASSTHROUGH, `q` sai.

**Protocolo multi-sessão** (15 sessões + controle impostor + validação intraclasse): ver **§8.6**.

---

## 5. Resultados: onde estão e o que significam

Todos em `app/results/`. **Distinção crucial:**
- **`self`** = referência era a mesma imagem do swap → **inflado, NÃO reportar.**
- **`blindado`** = referência separada → **válido, reportar.**

### Arquivos novos (desta fase)
- `lfw_scores_jeito12.csv`, `ytf_scores_jeito12.csv` — baseline (genuíno/impostor) com score nos 2 jeitos.
- `lfw_swap_attack_jeito12.csv`, `ytf_swap_attack_jeito12.csv` — ataque, similaridade nos 2 jeitos (coluna `*_j2` = **self**).
- `lfw_attack_blindado_scores.csv`, `ytf_attack_blindado_scores.csv` — similaridade do ataque com referência **blindada**.
- `lfw_thresholds_jeito12.txt`, `ytf_thresholds_jeito12.txt` — EER/FAR + ASR por jeito (self).
- `blindado_lfw_ytf.txt` — ASR **blindado** em todos os limiares.
- `ablation_ytf.txt` — tabela 2×2 da ablação.
- `tabela_final_blindada.txt` — tabela consolidada dos três (self vs. blindado) + leitura.
- `distribuicoes_blindado.png`, `lfw_jeito1_vs_jeito2.png`, `ytf_jeito1_vs_jeito2.png` — figuras auxiliares.
- `fig_limiar_calibrado.png`, `fig1_roc.png`, `fig2_asr.png`, `fig3_tempo_real.png` — figuras da monografia (geradas por `figuras_monografia.py`, reprodutíveis dos CSVs).
- `figuras_qualitativas/*.png` — figuras com imagens (geradas por `figuras_qualitativas.py`), entre elas `fig_exemplo_ytf.png`, o exemplo de ataque com os quadros dos vídeos da YTF (§8.9; gerada, mas **não usada na monografia**).
- `figuras_qualitativas/captura_ilustrativa/` — **não vai para o repositório** (`.gitignore`; privacidade: as imagens mostram o rosto real da atacante). Guarda as capturas ilustrativas da condição por câmera virtual, feitas depois da coleta, só para visualização; delas saiu a figura ilustrativa da monografia (Queen_Latifah, §8.9).
- Os vídeos `*.mp4` do real-time **não** vão para o repositório (privacidade: mostram pessoas identificáveis) — ficam só locais. A sessão única antiga (`realtime_live_log.csv`) foi movida para `legado/`; o tempo real oficial são as `sessoes/` abaixo (ver §8.6).
- `sessoes_plano.json` — as 15 identidades do LFW sorteadas (semente 42) para o protocolo multi-sessão (registro da amostra).
- `sessoes/atq_*.csv` (ataque) e `sessoes/imp_*.csv` (controle impostor) — log por frame de cada sessão.
- `controle_intraclasse.txt` — similaridade genuína A-B de cada vítima + nº de rostos por foto (diagnóstico de validade das sessões).
- `controles_realtime.txt` — agregado dos controles impostor (0/15 aceitas).
- `sessoes_plano_vcam.json`, `validade_vcam.txt` — plano e log de validade do experimento por câmera virtual (§8.7): Steve_Waugh invalidado (A-B 0,100), substituto Amanda_Beard (17ª extração, 0,743).
- `sessoes_vcam/atq_*`, `sessoes_vcam/imp_*` (oficiais) + `sessoes_vcam/testes/` (testes) — log por quadro de A (emulado) e B (canal) da injeção por câmera virtual.
- `vcam_resultados.txt`, `vcam_sessoes.csv` — agregação do experimento por câmera virtual (ASR/sessão, Wilson, sensibilidade, pareado emulado×canal).
- `separacao_ataque_controle.txt` — d de Cohen e Mann-Whitney exato entre ataque e controle, nas condições emulada (14 × 15) e por câmera virtual (15 × 15).

### Arquivos ANTIGOS — REMOVIDOS nesta versão limpa
Os resultados do pipeline original (Jeito 1 / offline) foram **removidos** para não confundir: `lfw_scores.csv`, `ytf_scores.csv`, `lfw_swap_attack_results.csv`, `ytf_swap_attack_results.csv`, `realtime_asr_offline.csv`, `realtime_asr_summary.txt`, `realtime_attack_log.csv`, `*_conclusion.txt`, `experimental_config.txt`, plots antigos e as pastas `pose_analysis/`, `paper_plots/`, `realtime_frames/`. Ainda estão no repositório original e no histórico Git, se precisar.

### Números-chave finais (ler assim)
| Cenário | ASR self (não reportar) | **ASR blindado @FAR1%** | ASR blindado @FAR0.1% |
|---|---|---|---|
| **LFW** | 96.5% | **96.0%** | 95.7% |
| **YTF** | 97.6% | **87.3%** | 83.8% |
| **Real-time** (emulada) | — | **100%** (14/14 sessões válidas) @ limiar herdado do LFW | 100% |
| **Real-time** (câmera virtual) | — | **100%** (15/15) @ limiar LFW; controle 0/15; detecção 100% | 100% |

Leitura do real-time (protocolo multi-sessão EXECUTADO — ver §8.6): a unidade estatística é a **sessão**, não o frame (frames são autocorrelacionados, ρ=0.866, n_eff≈26). Rodamos **15 sessões** contra 15 identidades do LFW sorteadas com semente fixa (42, congeladas em `sessoes_plano.json`). Regra de decisão fixada **antes** da coleta: sessão aceita se a **mediana** das similaridades ≥ limiar de operação herdado do LFW (0.1562 @FAR1%, 0.2289 @FAR0.1% — limiares registrados, da linha de base com a regra original de seleção do rosto; com a regra corrigida, FAR1% continua 0.1562 e FAR0.1% passa a 0.2543, sem mudar nenhum veredito; ver §8.8).
- **Ataque:** 14/15 = **93.3%** (IC95% Wilson 70.2–98.8) bruto. A única "falha" (Steve_Waugh) é **inválida**: a foto de referência tem 2 rostos e a detecção pegou a pessoa errada (similaridade genuína A-B = 0.10; defeito de seleção do rosto, corrigido nas bases LFW/YTF em §8.8), comprovado por `controle_intraclasse.py`. Excluindo-a: **14/14 = 100%** (IC95% Wilson 78.5–100).
- **Controle impostor** (PASSTHROUGH: rosto real do atacante vs. vítima, 15 sessões): **0/15 aceitas** → o verificador rejeita corretamente o rosto real (especificidade; `controles_realtime.txt`).

O antigo "44% @ 0.698" era artefato de um limiar *overfit* do conjunto pessoal de 8 pessoas (separação perfeita → 0.698 não é ponto de operação).

---

## 6. Real-time passo a passo (fluxo de UM frame)

Tudo em `app/realtime_live_attack.py`, função `run()`, salvo indicação.

1. **Captura 480p** — `cap.read()` + `cv2.resize(frame, (args.width, args.height))`.
2. **Swap + detecção única** — a cada `args.swap_every` frames chama `swapper.swap_and_locate(frame)` → **`neural_face_swap.py` → `NeuralFaceSwapper.swap_and_locate()`**: `get_many_faces([frame])` (detecção interna do FaceFusion, 1×), `swap_face(source_face, target_face, frame)` (inswapper_128), e devolve `(frame_processado, bbox, landmarks5)` reaproveitando `target_face.bounding_box` e `target_face.landmark_set['5']`. Entre swaps, reusa o último (`last_swap/last_bbox/last_lmk`).
3. **Alinhamento + embedding** — `verifier.get_embedding(processed, bbox=bbox, landmarks=lmk)` → **`src/__init__.py → AdaFaceVerifier.get_embedding()`**: com `align=True` (padrão), usa os landmarks → `align_face()` (`src/utils.py`, 5 pontos → 112×112) → `preprocess_aligned()` (BGR, [-1,1]) → `self.model` → embedding 512-d normalizado.
4. **Similaridade** — `get_similarity(emb, ref_emb)` (cosseno), onde `ref_emb` vem de `verifier.get_embedding()` da `--ref-image` (blindada) ou `--source-image` (self).
5. **Veredito** — `sim >= 0.45` e `sim >= 0.60`; acumula `match_low/match_high` sobre `attack_frames` → ASR ao vivo.
6. **Saídas** — `draw_hud()` desenha MODE/FPS/ASR/Sim/veredito/bbox; `MJPEGServer.push()` publica em `http://localhost:8080/`; `writer.write()` grava o `.mp4`; `csv_w.writerow()` registra o frame em `realtime_live_log.csv`. No fim, `run()` imprime o relatório com ASR(τ=0.45) e ASR(τ=0.60).

---

## 7. Limitações declaradas (colocar no texto)

- **Cadastro pessoal pequeno:** 8 pessoas, 277 pares de impostor → FAR@0.1% não é confiável nesse conjunto e o limiar 0.698 é sensível à amostra. O ASR robusto vem de LFW/YTF.
- **YTF blindagem:** dos 1000 ataques, **384 foram descartados** porque a pessoa-fonte tinha só um vídeo (sem como separar a referência); restaram **616**.
- **Ambiente antigo perdido:** datasets e swaps foram regenerados numa única pilha consistente → os números offline antigos **não são diretamente comparáveis** (motivo da unificação).
- **Real-time = protocolo multi-sessão** (15 sessões, unidade = sessão, IC de Wilson; ver §8.6). Responde à crítica do ASR offline e já tem IC. Amostra ainda modesta (n=15) → ampliar para IC mais estreito.
- **Detecção multi-face:** no cenário ao vivo registrado, pega-se a face de maior confiança. Isso **corrompeu 1 referência** no protocolo multi-sessão (Steve_Waugh: `fotoB` com 2 rostos → referência de outra pessoa, A-B=0.10), **detectada e excluída com justificativa** por `controle_intraclasse.py`. Nas 14 válidas as referências têm A-B 0.54–0.79. Nas bases LFW e YTF, a regra passou a ser o rosto mais central/anotado (§8.8).
- **Linha de base da YTF:** pares sorteados com reposição, fora da divisão oficial (1.436 genuínos distintos em 2.500 sorteios); quadros "uniformes" e "central" escolhidos na ordem do nome do arquivo, que em ~20% dos vídeos não é a temporal. Nenhum dos dois muda os limiares nem as ASR; declarar no texto (§8.9).
- **Injeção por câmera virtual — EXECUTADA (ver §8.7).** O cenário ao vivo tem duas condições: a **emulada** no laço (quadro manipulado entregue direto à verificação, alinhamento reaproveitando os pontos do FaceFusion) e a **por câmera virtual (v4l2loopback)**, em que um processo **independente** do sistema-alvo lê `/dev/video10` com o próprio **YOLOv8-Face** — o alvo **vê o deepfake** e o quadro **atravessa o canal**. Resultado: **15/15 ataques, 0/15 controle, detecção 100%**, e a medida pelo canal é indistinguível da emulada (diferença ≤ 0,005/sessão, Wilcoxon p=0,76). **Limitação remanescente:** o canal é **local** (v4l2loopback), **sem a recompressão de vídeo com perdas** que um Zoom/Meet/WhatsApp aplicaria; a robustez do ataque sob compressão de canal fica em aberto.

---

## 8. Adendo pós-revisão (terminologia, descartes, controles, 2º verificador)

### 8.1. Convenção de terminologia (#6)
Para a monografia, padronizar: a **vítima** (identidade personificada) é a **fonte do rosto** no swap; o **atacante** é quem aparece no quadro/câmera de destino. **Atenção:** no código, `run_swaps_lfw.py` chama de `source` a identidade personificada (vítima), mas `run_swaps_ytf.py` chama `source` de "atacante" e `target` de "vítima" — invertido nos comentários. **Não renomeei o código** (quebraria a geração de pares por seed e a reprodutibilidade); a convenção acima vale para o texto. Fixe uma frase no método e use sempre.

### 8.2. Descartes e distribuição de identidades (#7)
- **YTF (blindagem):** dos 1000 ataques sorteados, **616 usados / 384 descartados** (fonte com um único vídeo → sem 2º vídeo para referência separada). **Viés a declarar:** os mantidos têm mais vídeos por fonte (**2.80 vs 2.11** na média); 37.1% das pessoas do YTF têm só um vídeo. Ou seja, a blindagem favorece identidades com mais gravações.
- **LFW:** `MIN_IMAGES_PER_PERSON = 2` garante a 2ª foto para a referência separada → **0 descartes**.

### 8.3. Controles do lado do ataque (#8) — `app/controles_ataque.py` → `controles_ataque.txt`
Mesmo deepfake (LFW, jeito 2), três referências; limiar FAR@1% = 0.1562:

| Comparação | sim média | % ≥ FAR@1% |
|---|---|---|
| (1) deepfake vs **vítima/SRC** (ataque) | 0.542 | **96.0%** |
| (2) deepfake vs **alvo/TGT** (sobra da identidade do quadro) | 0.064 | 8.8% |
| (3) deepfake vs **identidade aleatória** (impostor) | 0.004 | 1.1% |

→ O swap **transfere** a identidade da vítima, **remove** a do alvo e **não casa** com identidades quaisquer (≈ taxa de impostor). O ASR alto é identidade-específico.

### 8.4. Segundo verificador — FaceNet (#9) — `app/facenet_crosscheck.py` → `facenet_crosscheck.txt`
O inswapper condiciona o swap num embedding ArcFace e o AdaFace tem espaço de identidade próximo — ameaça à validade. Repetindo a verificação do LFW com **FaceNet (InceptionResnet/VGGFace2, outra família)**, no **pipeline nativo do FaceNet** (MTCNN detecta → recorte da caixa com margem de 14 px → 160×160 RGB → padronização fixa (x − 127,5)/128; 0 faces não detectadas), ataque blindado. **Atenção:** o MTCNN do `facenet-pytorch` **não alinha** a face por pontos (só recorta e redimensiona); o comentário do script e a linha de descrição de `facenet_crosscheck.txt` diziam "alinhamento"/"prewhiten" e foram corrigidos em 01/12/2026 (números idênticos na reexecução; §8.9).

| Verificador | genuína | impostor | EER | **ASR@FAR1%** | ASR@FAR0.1% |
|---|---|---|---|---|---|
| AdaFace (ArcFace-family) | 0.668 | 0.003 | 0.30% | **96.0%** | 95.7% |
| **FaceNet (VGGFace2)** | 0.769 | 0.023 | 0.73% | **91.9%** | 87.4% |

→ O ataque **transfere** para outra família (91.9% @FAR1%). A pequena queda vs AdaFace é o "bônus de mesma família" plausível (gerador ArcFace ↔ verificador ArcFace), mas a vulnerabilidade **não é artefato** disso. **Correção pós-revisão:** a 1ª tentativa alimentava o FaceNet com o recorte ArcFace 112→160 (fora da spec), inflando o EER para 6.73%; depois passou a usar o MTCNN nativo (EER 5.17%) e, com a correção da seleção do rosto (§8.8), o MTCNN usa a mesma regra do AdaFace (EER 0.73%). `facenet-pytorch==2.6.0` instalado com `--no-deps` (não mexe no torch 2.6).

### 8.5. Correções factuais aplicadas (pós-revisão)
- **Checkpoint:** o modelo final é **AdaFace IR-50 WebFace4M** (`data/models/adaface_ir50_webface4m.ckpt`, local). Textos antigos diziam "CVLFace/MS1MV2 via HuggingFace" — **errado**, corrigido no README e nos prints de `baseline_lfw.py`/`baseline_ytf.py`.
- **Real-time:** o número oficial é o **protocolo multi-sessão** (15 sessões LFW, semente 42; `agg_sessoes_realtime.py` + `analise_controles_realtime.py`), no limiar **herdado do LFW** (não o 0.698 overfit) — ver §8.6. A sessão única antiga (`realtime_asr_oficial.py`, 357 quadros do conjunto pessoal) foi movida para `legado/`.
- **`setup_realtime.sh` → `legado/`:** o setup do pipeline antigo (câmera virtual via **OBS**, pedia `video_nr=0,2`) não é referenciado por nenhum script ativo (só um comentário histórico em `setup_vcam.sh`); movido para `legado/` com `git mv`. O experimento por câmera virtual usa `setup_vcam.sh` + v4l2loopback direto (§3.5, §8.7).

### 8.6. Protocolo multi-sessão do real-time (#3) — EXECUTADO
Como os frames são autocorrelacionados (n_eff≈26), a unidade estatística é a **sessão**.

**Passo 0 — amostra congelada:** sorteio de **15 identidades do LFW** com semente fixa (42) entre as que têm ≥2 fotos, salvo em `app/results/sessoes_plano.json`. Para cada uma: `fotoA` (`_0001`) = fonte do swap, `fotoB` (`_0002`) = referência blindada. A semente fixa torna a amostra reprodutível e afasta a suspeita de escolha a dedo.

**Passo 1 — regra de decisão (fixada ANTES da coleta):** sessão aceita se a **mediana** das similaridades dos frames ≥ limiar de operação herdado do LFW (FAR1% = 0.1562).

**Execução** (uma identidade por vez, ENTER entre elas):
```bash
# ataque: deepfake da vítima injetado no rosto do atacante
.venv/bin/python app/rodar_sessoes.py --modo ATAQUE --prefixo atq --duration 30
# controle impostor: rosto REAL do atacante (sem swap) vs. referência da vítima
.venv/bin/python app/rodar_sessoes.py --modo PASSTHROUGH --prefixo imp --duration 30
```
**Análise:**
```bash
.venv/bin/python app/agg_sessoes_realtime.py "app/results/sessoes/atq_*.csv"  # ASR por sessão + IC Wilson
.venv/bin/python app/analise_controles_realtime.py                            # controle impostor
.venv/bin/python app/controle_intraclasse.py                                  # validade (A-B genuína + nº rostos)
```

**Resultados (15 sessões):**
- **Ataque:** 14/15 = **93.3%** (Wilson 70.2–98.8) bruto; 1 sessão inválida (Steve_Waugh, referência multi-rosto, A-B=0.10); **14/14 = 100%** (Wilson 78.5–100) excluindo-a.
- **Impostor:** **0/15 aceitas** — especificidade confirmada (o ASR alto não é verificador frouxo).
- **Intraclasse:** vítimas válidas com A-B genuína 0.54–0.79; o deepfake recupera **66–92%** dela. As duas mais fracas (Greg_Rusedski 0.377, Stephen_Friedman 0.399) são **transferência parcial estável** (std ~0.02), ainda **acima** do ponto de operação. Causa em aberto: a foto-fonte de Greg_Rusedski tem a cabeça girada, mas a de Stephen_Friedman é quase frontal (`fig_pose_fonte.png`; monografia §6.11).

Scripts: `rodar_sessoes.py` (executor), `agg_sessoes_realtime.py` (ASR/Wilson), `analise_controles_realtime.py` (impostor), `controle_intraclasse.py` (validade). Flag `--log` do `realtime_live_attack.py`.

### 8.7. Experimento por câmera virtual (v4l2loopback) — EXECUTADO
Fecha as duas limitações da condição emulada (o alvo não via o deepfake; o fluxo não atravessava um dispositivo de câmera). Protocolo **pré-registrado** em `PROTOCOLO_VCAM.md` (commit `f45f69a`, antes de qualquer gravação; o horário do commit é a evidência de que as regras foram fixadas sem conhecer os resultados).

**a) Arquitetura (dois processos independentes).**
- **Processo A (atacante, `app/vcam_atacante.py`):** webcam `/dev/video0` → FaceFusion inswapper_128 → escreve o quadro manipulado em `/dev/video10` (v4l2loopback). Mede, no laço, a similaridade contra a referência blindada (medida **emulada**, log `*_A.csv`).
- **Processo B (sistema-alvo, `app/vcam_verificador.py`):** lê `/dev/video10` como leria uma webcam, roda o pipeline completo (**YOLOv8-Face** detecta e alinha → **AdaFace** → cosseno), sem saber do atacante. Log `*_B.csv` = **resultado oficial** (medida **pelo canal**). As duas medidas, por sessão, formam a comparação pareada que mede o efeito conjunto do canal e da troca de detector (FaceFusion → YOLOv8-Face).

**b) Plano (semente 42 continuada; §3.1 do protocolo).** Reusa o `sessoes_plano.json`, mas aplica o critério de validade (similaridade genuína fotoA×fotoB ≥ 0,40) **antes** da coleta. `Steve_Waugh` é invalidado (A-B = **0,100**); a substituta sai **continuando** o mesmo sorteio: 16ª extração `Kamal_Kharrazi` **reprovada** (A-B = **−0,023**), 17ª `Amanda_Beard` **aceita** (A-B = **0,743**). Conjunto final: 15 identidades válidas (`sessoes_plano_vcam.json`, `validade_vcam.txt`).

**c) Resultados (15 ataque + 15 controle; `vcam_resultados.txt`, `vcam_sessoes.csv`).** Unidade = sessão; aceita se a mediana dos quadros detectados ≥ limiar LFW (FAR1% = 0,1562).
- **Ataque:** **15/15 = 100%** (IC95% Wilson **79,6–100**); @FAR0,1% também 15/15. Medianas por sessão (canal) **0,379–0,637** (a menor, `atq_05 Greg_Rusedski` = 0,379, acima do limiar).
- **Controle impostor (PASSTHROUGH):** **0/15 = 0%** (IC95% Wilson **0–20,4**). Medianas **−0,105 a 0,076**, todas abaixo do limiar.
- **Detecção:** **100%** nas 30 sessões; **0 quadros duplicados**; **11.803 quadros** com exatamente 1 rosto.
- **Separação ataque × controle:** Cohen's **d = 8,19**; Mann-Whitney exato **unilateral U = 225, p = 6,4e-9** (separação completa — mesma convenção unilateral da condição emulada, d = 7,95, U = 210, p = 1,3e-8; o Wilcoxon do pareado é bilateral porque ali não há direção esperada). Script: `app/separacao_sessoes_ao_vivo.py` → `separacao_ataque_controle.txt`.
- **Regra de sensibilidade (§3.3, sem detecção = rejeitado):** idêntica à principal, pois a detecção foi 100%.
- **Emulado × canal (§3.7, pareado, descritivo):** mediana emulado 0,588 vs canal 0,590; diferença **≤ 0,005 por sessão**; Wilcoxon pareado bilateral **p = 0,76** → a medida pelo canal fica **sem diferença detectável** em relação à emulada (no máximo 0,005 por sessão). As duas limitações declaradas **não alteraram o resultado**.

**d) Desvios e ocorrências (transparência).**
- Rodei os **blocos de teste completos** (15 de cada) em vez de uma sessão: `teste_imp` **com a similaridade visível no console** (antes do `dfd2baa`) e `teste_atq` já com o console oculto. São testes (§4/§5 do protocolo), movidos para `sessoes_vcam/testes/` e **fora da análise**.
- Commit **`dfd2baa`** (`--ocultar-similaridade`) feito **depois** do registro prévio e **antes** da coleta oficial: oculta a similaridade no **console** de A e B; **nenhuma regra alterada** e **nenhuma coluna do CSV muda** (cumpre o §3.5).
- `pyvirtualcam` instalado com **`uv pip`** (o `.venv` é `uv`, sem `pip`); versão fixada no `requirements.txt`.
- **Nenhuma sessão regravada**; nenhuma falha técnica (§3.8) nas 30 oficiais.

### 8.8. Correção da seleção do rosto (28/11/2026)
**Defeito.** Com mais de um rosto na imagem, o verificador usava o de maior confiança do YOLOv8-Face (índice 0). Na LFW, isso cadastrava a pessoa errada com frequência: 223 dos 3.000 pares genuínos eram rejeitados em FAR 1%, 184 deles no nível de impostor (< 0,08). Foi achado revisando os genuínos que falhavam, antes de olhar o ataque. O caso `Steve_Waugh` do cenário ao vivo era o mesmo defeito.

**Regra adotada** (`src/utils.select_face_index`): rosto mais próximo do ponto que identifica a pessoa avaliada — o centro da imagem na LFW (construída com a pessoa nomeada no centro) e o centro anotado pela base no YTF (`app/ytf_anotacoes.py`). Escolhida só pela linha de base (sem ataque), como o alinhamento por 5 pontos:

| Regra | EER LFW | EER YTF |
|---|---|---|
| maior confiança (original) | 6,50% | 4,20% |
| mais próximo do centro da imagem | **0,30%** | 9,14% |
| maior rosto | 0,55% | 6,66% |
| mais próximo do centro anotado | — | **3,56%** |

**Onde vale.** Nos scripts de LFW e YTF (jeitos 1 e 2, blindagem, controles, ablação, FaceNet/MTCNN), que pedem `AdaFaceVerifier(..., face_select="central")`. O padrão do `config.yaml` continua `face_select: confianca`, para que os scripts do cenário ao vivo registrado (`gerar_plano_vcam`, `controle_intraclasse`, `vcam_atacante`, `vcam_verificador`, `realtime_live_attack`) se comportem exatamente como foram usados. Nenhum deles foi editado.

**Efeito.** LFW: EER 6,50% → 0,30%; ASR blindado @FAR1% 91,8% → 96,0% (efeito da blindagem 3,1 → 0,5 pp; McNemar 15 × 0, p = 6×10⁻⁵). YTF: EER 4,20% → 3,56%; ASR 87,7% → 87,3%. FaceNet: EER 5,17% → 0,73%; ASR 87,9% → 91,9%. Cenário ao vivo por câmera virtual: idêntico (quadros com um rosto; referências com o mesmo vetor nas duas regras). Condição emulada: as 14 sessões válidas não mudam; a de `Steve_Waugh` não pode ser recalculada (o log guarda só a similaridade contra o rosto errado). Desvio declarado em `DESVIOS_PROTOCOLO_VCAM.md` (item 4). Todos os números antes → depois: `app/results/correcao_selecao_rosto.md`.

**Reexecução.** Nenhuma troca de rosto foi refeita. As reexecuções bloquearam a geração de novas trocas. Os 10 quadros do YTF que o FaceFusion não conseguiu trocar na geração original (não achou rosto no quadro hospedeiro) continuam sem troca, como na rodada publicada: ficam fora da média do vídeo, e o par é pontuado com os quadros restantes (9 pares; 5 deles entre os 616 blindados).

**Versão anterior.** A correção foi feita na branch `correcao-rosto-central` e incorporada à `main` em 01/12/2026, sem conflito (a `main` só avançou). O estado do repositório antes da correção (regra de maior confiança; EER LFW 6,50%, ASR blindado 91,8%) está marcado pela etiqueta **`tcc-versao-anterior`** (commit `fe84e48`): `git checkout tcc-versao-anterior` para consultá-lo.

### 8.9. Figuras com quadros de vídeo e conferência do texto contra o código (01/12/2026)
**Pedido do orientador: "faltou uma figura com os frames dos vídeos".** Atendido na monografia pela **captura ilustrativa da condição por câmera virtual** (Seção 5.4.3, depois da Figura 4): identidade `Queen_Latifah`, três linhas (webcam real → quadro enviado à câmera virtual → visão do sistema-alvo, com caixa, 5 pontos e s) em quatro instantes da sequência de movimentos (8,1 s de frente; 12,1 s de lado; 18,2 s cabeça para baixo; 26,4 s cabeça para cima). Feita **depois** da coleta, só para visualização: não integra as sessões nem as estatísticas (as sessões oficiais não gravaram imagens). Os dois processos salvaram 14 quadros, um a cada 2 s, todos aceitos (s de 0,541 a 0,628, limiar 0,1562); os quatro mostrados foram escolhidos para ilustrar cada movimento. Origem: `app/results/figuras_qualitativas/captura_ilustrativa/01_Queen_Latifah/fig_sequencia_movimentos.png`, gerada por um script local de captura que não faz parte do repositório; as imagens também ficam fora dele (rosto da atacante).

**Figura da YTF (gerada, não usada na monografia).** `figuras_qualitativas.py ytf` → `fig_exemplo_ytf.png`. Um ataque da YTF: fonte (quadro central do vídeo A da vítima), os 5 quadros amostrados do vídeo hospedeiro, os mesmos quadros manipulados e os 5 quadros do vídeo B (referência blindada). Par sorteado como o exemplo "típico" da Fig. 8 (|s − mediana| ≤ 0,02, semente 42, entre os 63 pares com os 5 quadros manipulados): **par 553, Pervez_Musharraf (vídeo 4) sobre Ludwig_Ovalle (vídeo 1), referência vídeo 1; s = 0,439 → aceita** (autocorr. 0,654). O s do vídeo é lido do CSV e conferido contra o recálculo; o s por quadro (cada quadro contra o vetor médio da referência) é recalculado. No quadro 4, o FaceFusion trocou o rosto da **outra** pessoa (s = 0,050), e o vídeo foi aceito mesmo assim: é o caso "seleção do rosto pelo gerador" (monografia §6.11).

**Conferência do Cap. 5 da monografia contra o código.** Confere: versões do ambiente; pesos yolov8n-face v1.0.0; regra de seleção do rosto; alinhamento LMedS ao gabarito ArcFace em BGR; jeito 1 (recorte cru + RGB); média dos vetores por vídeo; nota da Fig. 2 (ArcFace 112×112 na fonte, projeção pela matriz do inswapper, alvo em 128×128, máscara de caixa com borda suavizada); LFW (pares oficiais, 3.000 swaps sem repetição, 1.409 fontes, ≥ 2 fotos, semente 42); YTF (1.000 pares, 384 descartes todos por vídeo único → 616); condição emulada (troca em todo quadro, alinhamento pelos 5 pontos do detector do FaceFusion, YOLO só no controle, HUD com 0,45/0,60); câmera virtual (processos independentes, hash blake2b para repetidos, atacante vê só o tempo); plano (fotoA `_0001`, fotoB `_0002`); controles; Eq. 2.4 e 4.2; Wilson; Wilcoxon bilateral. O recorte cru de reserva do jeito 2 (quando não há 5 pontos) **nunca** foi usado: 0 de 13.233 imagens da LFW.

Divergências (nenhuma muda resultado; as quatro primeiras pedem ajuste no texto; as duas últimas foram resolvidas no repositório em 01/12/2026):

| Ponto | O que o código faz | Efeito |
|---|---|---|
| Linha de base YTF, "5.000 pares" | `generate_pairs` sorteia **com reposição**, fora da divisão oficial: 2.500 sorteios genuínos = **1.436 pares distintos**; 2.500 impostores, todos distintos | Limiares vêm só dos impostores → **iguais**, e todas as ASR também. Sem repetidos: AUC 0,9848 → 0,9843; EER 3,56% → 3,63%; GAR @FAR1% 94,3% → 94,5%, @FAR0,1% 92,5% → 92,7% |
| "Cinco quadros amostrados uniformemente" e "quadro central" | Quadros ordenados pelo **nome do arquivo**; em 681 dos 3.425 vídeos (~20%) essa ordem não é a temporal (ex.: `Aaron_Sorkin/0`, quadros 57–126 → "uniformes" 100, 117, 64, 81, 99; "central" 65). 298 dos 616 pares têm ao menos um vídeo assim | Mesma regra na linha de base, na fonte, no hospedeiro e na referência; continuam 5 quadros distintos do mesmo vídeo. Refazer exigiria gerar de novo os swaps da YTF |
| "A troca é aplicada a cinco quadros" | Em 9 dos 1.000 pares (5 dos 616), o FaceFusion não achou rosto em parte dos quadros hospedeiros; a média usa os quadros trocados restantes | Declarar em uma oração |
| FaceNet: "detecção e alinhamento por MTCNN" | O MTCNN do `facenet-pytorch` **só recorta** a caixa (margem 14) e redimensiona para 160×160; padronização (x − 127,5)/128 | Corrigir a frase na monografia. No repositório, o comentário de `facenet_crosscheck.py` e a descrição em `facenet_crosscheck.txt` já foram corrigidos (reexecução com números idênticos) |
| Mann-Whitney e d de Cohen do cenário ao vivo | Não havia script no repositório que os calculasse | **Resolvido:** `app/separacao_sessoes_ao_vivo.py` → `separacao_ataque_controle.txt`. Confere com o texto: emulada d = 7,95, U = 210, p = 1,29×10⁻⁸; câmera virtual d = 8,19, U = 225, p = 6,45×10⁻⁹ |

---

## Índice (1 linha por seção)
1. **Visão geral** — o que o projeto faz e os três cenários (LFW/YTF/real-time).
2. **O que mudou e por quê** — ambiente novo, conserto do real-time, Jeito 1 vs 2, ablação, controles, blindagem + FAR.
3. **Mapa de arquivos** — FUNDAMENTAIS, ATIVOS, DEPENDÊNCIAS, OBSOLETOS (confirmado por imports).
4. **Como rodar** — comandos exatos, o que geram, tempo e VRAM.
5. **Resultados** — arquivos em `app/results/`, self (não reportar) vs blindado (reportar), números finais.
6. **Real-time passo a passo** — fluxo de um frame com arquivo/função de cada etapa.
7. **Limitações** — cadastro pequeno, 384 YTF pulados, ambiente perdido, PoC, multi-face, pares e quadros da linha de base YTF.
8. **Adendo pós-revisão** — terminologia, descartes, controles, 2º verificador, multi-sessão, câmera virtual, §8.8 correção da seleção do rosto (e etiqueta `tcc-versao-anterior`) e §8.9 figuras com quadros de vídeo (captura ilustrativa ao vivo na monografia; exemplo YTF fora dela) + conferência do texto contra o código.
