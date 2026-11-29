# Desvios em relação ao protocolo registrado (câmera virtual)

Este arquivo foi escrito **depois** da coleta. O protocolo pré-registrado,
`PROTOCOLO_VCAM.md` (commit `f45f69a`, 16/11/2026 18:42), não foi alterado: ele é a
evidência de que as regras foram fixadas antes dos resultados. Os desvios abaixo
estão declarados também na monografia.

## 1. Testes de funcionamento rodados como blocos inteiros (§4)

O protocolo previa dois testes rápidos antes da coleta: uma sessão de controle e uma
de ataque. Por engano de execução, os dois blocos foram rodados por inteiro (15
sessões de controle e 15 de ataque). Todos os registros estão preservados em
`app/results/sessoes_vcam/testes/` e foram excluídos de toda estatística, como o
protocolo determina para os testes de funcionamento.

Linha do tempo (16/11/2026, horário local):

| Horário | Evento |
|---|---|
| 18:42 | registro do protocolo (`f45f69a`) |
| 20:29–20:42 | bloco de teste de **controle**: similaridade ainda impressa no console |
| 20:55 | ocultação da similaridade no console (`dfd2baa`), sem alterar nenhuma regra |
| 21:04–21:21 | bloco de teste de **ataque**, já com a similaridade oculta |
| a partir de 21:28 | coleta oficial (ataque e depois controle), com a similaridade oculta |

Consequência: na condição por câmera virtual, a atacante nunca viu a similaridade de
uma sessão de ataque. No teste de controle ela viu a similaridade do próprio rosto
real, sem manipulação.

## 2. Análises não previstas no protocolo (§3.2 e §3.7)

O protocolo define o intervalo de confiança de Wilson (§3.2) e o teste de Wilcoxon
pareado bilateral como análise secundária e descritiva (§3.7). O teste exato de
Mann-Whitney unilateral e o d de Cohen não constam do protocolo; foram aplicados da
mesma forma que na condição emulada, já reportada antes desta coleta, para manter as
duas condições comparáveis. A comparação entre as coletas emulada e por câmera
virtual (correlação e diferença das medianas) também não consta do protocolo e é
reportada apenas como descritiva.

## 3. Erro factual no §3.5

O §3.5 diz que, durante a gravação, a atacante não vê indicação de similaridade
"como nas sessões antigas". A segunda parte está errada: na condição emulada
(`app/results/sessoes/`), a interface exibia a similaridade e um veredito durante as
sessões. A regra do §3.5 vale para a condição por câmera virtual e foi cumprida na
coleta oficial (ver item 1). A monografia descreve corretamente as duas condições e
trata o retorno à atacante na condição emulada como ameaça à validade.

## 4. Regra de seleção do rosto alterada depois da coleta

**O que mudou.** Quando uma imagem tem mais de um rosto, o sistema escolhia o de maior
confiança do detector (índice 0 do YOLOv8-Face). Depois da coleta, a regra passou a
ser o rosto mais próximo do ponto que identifica a pessoa avaliada: o centro da
imagem (a LFW é construída com a pessoa nomeada no centro) ou, quando a base anota a
posição da pessoa em cada quadro, o centro anotado (YouTube Faces).

A regra nova vale só para as avaliações nas bases LFW e YTF: os scripts dessas bases a
pedem explicitamente (`AdaFaceVerifier(..., face_select="central")`). O padrão em
`yolo8face_adaface/configs/config.yaml` continua sendo a regra original
(`face_select: confianca`), de modo que os scripts deste protocolo
(`app/gerar_plano_vcam.py`, `app/controle_intraclasse.py`, `app/vcam_atacante.py`,
`app/vcam_verificador.py`) e o da condição emulada (`app/realtime_live_attack.py`) se
comportam exatamente como foram usados, tanto na seleção do rosto nos quadros quanto
na referência cadastrada. Nenhum deles foi editado.

**Como o defeito foi achado.** Na revisão da linha de base da LFW, 223 dos 3.000 pares
genuínos eram rejeitados no limiar de FAR 1%, 184 deles com similaridade no nível de
impostor (abaixo de 0,08). A inspeção mostrou que, em fotografias com mais de uma
pessoa, a regra de maior confiança escolhia com frequência a pessoa errada. A nova
regra foi escolhida pela linha de base (pares genuínos e impostores reais, sem
ataque), como o alinhamento por cinco pontos. Foram comparadas quatro regras:

| Regra | EER LFW | EER YTF |
|---|---|---|
| maior confiança (original) | 6,50% | 4,20% |
| mais próximo do centro da imagem | 0,30% | 9,14% |
| maior rosto | 0,55% | 6,66% |
| mais próximo do centro anotado pela base | — | 3,56% |

Nenhuma regra puramente geométrica é a melhor nas duas bases; a adotada segue a
definição de cada base sobre quem é a pessoa avaliada.

**Efeito sobre esta coleta.**
- Limiar de operação (FAR 1%): permanece 0,1562 com a regra nova.
- Limiar de FAR 0,1%: passa de 0,2289 para 0,2543. As 15 sessões de ataque continuam
  aceitas (menor mediana: 0,379) e as 15 de controle continuam rejeitadas (maior quadro
  isolado: 0,138).
- Todos os quadros recebidos pelo sistema-alvo tinham um único rosto (11.803 quadros),
  e as duas regras coincidem quando há um só rosto.
- As fotografias de referência das 15 identidades gravadas produzem o mesmo vetor
  sob as duas regras (verificado), de modo que os resultados desta coleta são idênticos
  sob qualquer uma delas.
- As duas reprovações no critério de validade (§3.1) decorreram desse defeito:
  `Steve_Waugh` (0,100 com a regra original; 0,680 com a nova) e `Kamal_Kharrazi`
  (−0,023; 0,828). Sob a regra nova, `Steve_Waugh` seria válido e não haveria
  substituição; `Amanda_Beard` entrou pela regra vigente no momento da coleta.

**Condição emulada (coleta anterior, fora deste protocolo).** A sessão de
`Steve_Waugh` foi conduzida contra a referência com o rosto da outra pessoa, escolhido
pela regra original. Os registros dessa sessão guardam apenas a similaridade contra
esse rosto, e não os quadros nem os vetores, de modo que o veredito dela sob a regra
nova não pode ser recalculado. A afirmação de que a troca de regra não altera nenhum
resultado vale, portanto, para esta coleta por câmera virtual; na condição emulada,
vale para as outras 14 sessões.

**Decisão.** A análise principal desta coleta continua sendo a registrada, com a regra
original. A regra nova entra como análise de sensibilidade, e não altera nenhum
veredito.
