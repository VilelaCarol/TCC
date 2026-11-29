# Correção da seleção do rosto — números antes → depois

Branch `correcao-rosto-central`. Todos os valores abaixo foram recalculados dos CSVs
de `app/results/` (versão publicada = `main`, commit `fe84e48`; versão corrigida =
esta branch). Nenhuma troca de rosto foi refeita: as amostras manipuladas são as
mesmas do disco.

## O defeito e a correção

- **Defeito.** Em imagens com mais de um rosto, o verificador usava o de maior
  confiança do YOLOv8-Face (índice 0). Na LFW, isso cadastrava a pessoa errada com
  frequência: 223 dos 3.000 pares genuínos eram rejeitados em FAR 1%, 184 deles com
  similaridade de impostor (< 0,08). 1.761 das 7.701 imagens da LFW têm mais de um rosto.
- **Como foi achado.** Revisando a linha de base (pares genuínos que falhavam), antes
  de olhar o ataque. O caso Steve_Waugh do cenário ao vivo era o mesmo defeito.
- **Regra adotada.** Rosto mais próximo do ponto que identifica a pessoa avaliada:
  o centro da imagem (a LFW é construída com a pessoa nomeada no centro) ou o centro
  anotado pela base (o YouTube Faces anota a posição da pessoa em cada quadro).
- **Como a regra foi escolhida.** Só pela linha de base (pares genuínos e impostores,
  sem ataque), como o alinhamento por cinco pontos. Quatro regras comparadas:

| Regra | EER LFW | EER YTF |
|---|---|---|
| maior confiança (original) | 6,50% | 4,20% |
| mais próximo do centro da imagem | **0,30%** | 9,14% |
| maior rosto | 0,55% | 6,66% |
| mais próximo do centro anotado pela base | — | **3,56%** |

- **Onde vale:** em todas as avaliações de LFW e YTF: jeito 1 e jeito 2 (mesma
  detecção), FaceNet/MTCNN (mesma função de seleção), controles do lado do ataque,
  ablação. Esses scripts pedem a regra explicitamente
  (`AdaFaceVerifier(..., face_select="central")`). O padrão do `config.yaml` continua
  sendo a regra original, para que os scripts do cenário ao vivo registrado
  (`gerar_plano_vcam`, `controle_intraclasse`, `vcam_atacante`, `vcam_verificador`,
  `realtime_live_attack`) se comportem exatamente como foram usados.
- **Cenário ao vivo, condição por câmera virtual:** não muda. Todos os 11.803 quadros
  tinham um rosto, e as referências das 15 identidades gravadas dão o mesmo vetor sob
  as duas regras. τ FAR 1% continua 0,1562.
- **Cenário ao vivo, condição emulada:** as 14 sessões válidas não mudam (mesmo
  motivo). A sessão de Steve_Waugh foi pontuada contra o rosto da outra pessoa; os
  registros guardam só essa similaridade, então o veredito dela sob a regra nova não
  pode ser recalculado. Sugestão para a nota da Tabela 7: "referência com o rosto de
  outra pessoa, selecionado pela regra original". As duas reprovações no critério de validade
  (Steve_Waugh 0,100 → 0,680; Kamal_Kharrazi −0,023 → 0,828) vinham do defeito.
  Análise registrada mantida como principal; desvio declarado em
  `DESVIOS_PROTOCOLO_VCAM.md` (item 4).

## Tabela 3 — linha de base (jeito 2)

| | LFW antes | LFW depois | YTF antes | YTF depois |
|---|---|---|---|---|
| AUC | 0,9668 | **0,9992** | 0,9830 | **0,9848** |
| EER | 6,50% | **0,30%** | 4,20% | **3,56%** |
| τ FAR 1% | 0,1562 | 0,1562 | 0,1615 | **0,1648** |
| τ FAR 0,1% | 0,2289 | **0,2543** | 0,2173 | **0,2230** |
| τ EER | 0,0982 | **0,1927** | 0,1144 | **0,1183** |
| genuínos aceitos @ FAR 1% | 92,6% | **99,8%** | 93,4% | **94,3%** |
| genuínos aceitos @ FAR 0,1% | 92,2% | **99,7%** | 91,1% | **92,5%** |
| impostores aceitos @ τ FAR 1% | 0,8% | 0,8% | 0,9% | 0,9% |
| genuínos rejeitados @ 0,60 | 29,3% | **23,7%** | 54,5% | **53,2%** |
| genuínos rejeitados @ 0,45 | 10,5% | **2,9%** | 26,9% | **24,3%** |

## Tabela 5 / §6.3 — autocorrespondência × blindada (mesmos pares)

| | LFW antes | LFW depois | YTF antes | YTF depois |
|---|---|---|---|---|
| sim. média autocorr. | 0,750 | 0,762 | 0,701 | 0,687 |
| sim. média blindada | 0,516 | 0,542 | 0,398 | 0,397 |
| inflação da média | 0,234 | **0,220** | 0,303 | **0,290** |
| ASR @0,45 autocorr. / blind. | 94,7 / 79,8 | **96,4 / 84,1** | 97,1 / 44,2 | **95,9 / 43,7** |
| ASR @0,60 autocorr. / blind. | 93,7 / 33,6 | **95,5 / 35,5** | 90,3 / 11,7 | **88,5 / 12,3** |
| ASR @FAR 1% autocorr. / blind. | 94,9 / 91,8 | **96,5 / 96,0** | 98,2 / 87,7 | **97,2 / 87,3** |
| efeito da blindagem @FAR 1% | 3,1 pp | **0,5 pp** | 10,5 pp | **9,9 pp** |
| McNemar @FAR 1% (passa só autocorr. × só blind.) | — | **15 × 0, p = 6,1×10⁻⁵** | — | **62 × 1** |
| efeito da blindagem @0,60 | 60,1 pp | 60,0 pp | 78,6 pp | 76,1 pp |
| mediana blindada | 0,558 | **0,566** | 0,428 | 0,426 |

## Tabela 6 — ASR (%) por combinação (0,45 | 0,60 | EER | FAR 1% | FAR 0,1%)

| Base | Config. | Referência | n | antes | depois |
|---|---|---|---|---|---|
| LFW | jeito 1 | autocorr. | 3.000 | 61,5 · 22,5 · 92,3 · 89,1 · 83,6 | **63,2 · 23,2 · 93,2 · 91,5 · 86,5** |
| LFW | jeito 2 | autocorr. | 3.000 | 94,7 · 93,7 · 95,4 · 94,9 · 94,8 | **96,4 · 95,5 · 96,5 · 96,5 · 96,4** |
| LFW | jeito 2 | blindada | 3.000 | 79,8 · 33,6 · 92,6 · 91,8 · 91,3 | **84,1 · 35,5 · 95,9 · 96,0 · 95,7** |
| YTF | jeito 1 | autocorr. | 1.000 | 63,8 · 21,6 · 96,5 · 91,3 · 78,7 | **64,6 · 21,2 · 96,1 · 90,4 · 78,4** |
| YTF | jeito 2 | autocorr. | 1.000 | 96,6 · 89,6 · 98,2 · 98,1 · 97,7 | **96,2 · 88,4 · 97,9 · 97,6 · 97,1** |
| YTF | jeito 2 | autocorr. | 616 | 97,1 · 90,3 · 98,4 · 98,2 · 98,1 | **95,9 · 88,5 · 97,4 · 97,2 · 96,8** |
| YTF | jeito 2 | blindada | 616 | 44,2 · 11,7 · 90,4 · 87,7 · 84,3 | **43,7 · 12,3 · 89,9 · 87,3 · 83,8** |

Faixas (Resumo, Introdução, §6.3, §7.4):

| | antes | depois |
|---|---|---|
| LFW, limiares fixos | 22,5% – 94,7% | **23,2% – 96,4%** |
| LFW, FAR 1% | 89,1% – 94,9% | **91,5% – 96,5%** |
| YTF, limiares fixos | 11,7% – 97,1% | **12,3% – 96,2%** |
| YTF, FAR 1% | 87,7% – 98,2% | **87,3% – 97,6%** |

## Tabela 4 / §6.2 — ablação (subconjunto YTF, autocorr., τ = 0,60)

| Config. | Genuína | Impostor | EER | ASR @0,60 |
|---|---|---|---|---|
| A cru + RGB | 0,407 → **0,414** | 0,048 → **0,047** | 9,20% → **8,90%** | 23,3% → 23,3% |
| B cru + BGR | 0,418 → **0,426** | 0,036 → **0,035** | 8,50% → **8,00%** | 28,0% → **27,7%** |
| C alinhado + RGB | 0,529 → **0,539** | 0,012 → 0,012 | 5,40% → **4,20%** | 88,3% → **87,0%** |
| D alinhado + BGR | 0,545 → **0,554** | 0,009 → **0,008** | 4,90% → **4,10%** | 92,0% → **91,0%** |

- Alinhamento sob RGB: EER −3,8 → **−4,7 pp**; ASR @0,60 +65,0 → **+63,7 pp**.
- Cor: efeito de cerca de 4 pp (mantido).
- EER da config. D no subconjunto vs. base completa: 4,90% vs 4,20% → **4,10% vs 3,56%**.
- Alinhamento sob FAR 1% (bases completas, autocorr.): LFW 89,1→94,9 (+5,8) →
  **91,5→96,5 (+5,0 pp)**; YTF 91,3→98,1 (+6,8) → **90,4→97,6 (+7,2 pp)**.

## Tabela 8 — controles do lado do ataque (LFW)

| Referência | antes | depois |
|---|---|---|
| vítima (ataque) | 0,516 · 91,8% | **0,542 · 96,0%** |
| dono do quadro hospedeiro | 0,052 · 6,9% | **0,064 · 8,8%** |
| identidade aleatória | 0,005 · 1,1% | **0,004 · 1,1%** |

## Tabela 9 / §6.8 — FaceNet (mesma regra de seleção no MTCNN)

| | antes | depois |
|---|---|---|
| EER da linha de base | 5,17% | **0,73%** |
| ASR @FAR 1% | 87,9% | **91,9%** |
| ASR @FAR 0,1% | 83,7% | **87,4%** |
| AdaFace @FAR 1% / 0,1% (comparação) | 91,8% / 91,3% | **96,0% / 95,7%** |
| diferença AdaFace − FaceNet @FAR 1% | 3,9 pp | **4,1 pp** |

## Outros números do texto

- §6.10: ASR no limiar de EER (blindado): LFW 92,6% → **95,9%**; YTF 90,4% → **89,9%**.
- Ataques que falham até contra a própria fonte (autocorr. < τ FAR 1%): LFW 153 → **105**;
  YTF 11 → **17**. **Todas as 105 da LFW** envolvem imagem com mais de um rosto na
  foto-fonte ou no quadro manipulado (59 na foto-fonte, 70 no quadro manipulado),
  contra 41% (1.232 de 3.000) entre todos os ataques — medido com a regra nova. O
  FaceFusion escolhe o rosto por conta própria (exemplo: linha "rejeitada" da Fig. 8,
  Donatella Versace): limitação da ferramenta do atacante, contada como falha do
  ataque, o que deixa o ASR conservador.
- Cenário ao vivo (Tabela 7, §6.6): **sem mudança** (ver ressalva da condição emulada
  acima). Sob a regra nova, τ FAR 0,1% seria
  0,2543 (em vez de 0,2289): todas as sessões de ataque continuam aceitas (menor
  mediana 0,377/0,379) e o maior quadro isolado de controle (0,215 emulada; 0,138
  câmera virtual) continua abaixo.

## Afirmações do texto que deixam de valer

1. **"No sistema avaliado, o limiar de erro igual é consideravelmente mais permissivo
   que os de FAR fixa"** (§4.4.1, §3.4, §6.10). Na LFW deixou de ser: τ EER = 0,1927 >
   τ FAR 1% = 0,1562 (EER 0,30%). No YTF continua (τ EER 0,1183 < 0,1648; EER 3,56%).
   O argumento de que o EER não fixa um nível de segurança comparável fica *mais*
   forte: no mesmo sistema, o critério de EER corresponde a FAR de 0,30% na LFW e de
   3,56% no YTF.
2. **"O limiar de erro igual deste sistema corresponde a FAR de 6,50% na LFW"** (§6.10)
   → 0,30% na LFW; 3,56% no YTF.
3. **"A autocorrespondência superestima a vulnerabilidade em qualquer limiar"** (§6.3):
   na LFW sob FAR 1% o efeito é pequeno, de 0,5 pp, mas real: na comparação pareada
   dos mesmos 3.000 ataques, 15 passam só contra a própria fonte e nenhum só contra a
   referência blindada (McNemar exato, p = 6,1×10⁻⁵). No YTF é 9,9 pp (62 × 1).
   A afirmação continua valendo; o que muda é a magnitude.
4. **Efeito da blindagem "3,1 pp na base de fotografias"** (Cap. 3, §4.4.2, §6.3, Cap. 7)
   → 0,5 pp. YTF: 10,5 → 9,9 pp.
5. **Exemplo "rejeitada" da Figura 8 (Vaclav Havel)**: era o defeito de cadastro, não
   efeito da blindagem. Sortear de novo com a regra corrigida.
6. **Limiares fixos "não são pontos de operação"** (§6.1, §7.1): em 0,45 a LFW agora só
   rejeita 2,9% dos genuínos; o argumento se apoia em 0,60 (23,7% LFW; 53,2% YTF) e no
   YTF em 0,45 (24,3%), além de os valores não serem derivados das distribuições.
7. **Resultado secundário da falha de cadastro** (§6.9, §7.1): deixa de ser um caso
   isolado; atinge 217 dos 223 pares genuínos que falhavam na LFW (≈7% dos pares
   genuínos) e as duas identidades reprovadas do cenário ao vivo.
