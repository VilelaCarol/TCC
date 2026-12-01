#!/usr/bin/env python3
"""
Segundo verificador: FaceNet (InceptionResnetV1 / VGGFace2) — revisão do protocolo item 9.
========================================================================
Ameaça à validade: o inswapper condiciona o swap num embedding da família ArcFace,
e o AdaFace tem espaço de identidade próximo. Este script repete a verificação do
LFW com FaceNet (outra arquitetura e outro treino) para ver se o ataque transfere.

CORREÇÃO (pós-revisão): usa o PIPELINE NATIVO do FaceNet — o MTCNN do
facenet-pytorch detecta o rosto, recorta a caixa com margem e redimensiona para
160x160 RGB, com a padronização fixa dele (post_process: (x - 127,5) / 128). Esse
MTCNN NÃO alinha a face por pontos fiduciais: só recorta e redimensiona. Antes
usava o recorte alinhado do AdaFace (gabarito ArcFace 112 -> 160), fora da
especificação do FaceNet, o que inflava o EER.

Calibra o limiar por FAR no baseline do LFW e mede o ASR do ataque BLINDADO
(referência = outra foto da vítima). Imagens onde o MTCNN não detecta são puladas.
"""
import os, sys, csv
import numpy as np
import cv2
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
from sklearn.metrics import roc_curve

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "app")); sys.path.insert(0, os.path.join(REPO, "yolo8face_adaface"))
os.chdir(REPO)
from baseline_lfw import LFW_DIR, PAIRS_FILE, parse_pairs
from run_swaps_lfw import get_lfw_identities, generate_swap_pairs, NUM_SWAPS

RES = os.path.join(REPO, "app", "results")
LFW_SWAPS = os.path.join(REPO, "data", "lfw", "swaps")
dev = "cuda" if torch.cuda.is_available() else "cpu"

# pipeline nativo FaceNet: MTCNN (detecção + recorte da caixa com margem de 14 -> 160x160, sem
# alinhamento por pontos; padronização fixa (x - 127,5)/128) + InceptionResnetV1
mtcnn = MTCNN(image_size=160, margin=14, post_process=True, device=dev)
fnet = InceptionResnetV1(pretrained="vggface2").eval().to(dev)

# Seleção do rosto: MESMA regra dos scripts de LFW/YTF do AdaFace (face_select="central"),
# para que os dois verificadores escolham o mesmo indivíduo em fotos com várias pessoas.
from src.utils import select_face_index
FACE_SELECT = "central"
print(f"device: {dev} | FaceNet VGGFace2 + MTCNN (pipeline nativo) | seleção do rosto: {FACE_SELECT}")

@torch.no_grad()
def fembed(img_bgr):
    if img_bgr is None: return None
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)       # MTCNN espera RGB
    boxes, probs = mtcnn.detect(rgb)
    if boxes is None or len(boxes) == 0: return None
    # "confianca" no MTCNN = maior probabilidade (equivale ao antigo selection_method="probability")
    i = int(np.argmax(probs)) if FACE_SELECT == "confianca" else select_face_index(boxes, rgb.shape, FACE_SELECT)
    face = mtcnn.extract(rgb, boxes[[i]], None)          # (3,160,160) já padronizado
    if face is None: return None
    e = fnet(face.unsqueeze(0).to(dev))[0].cpu().numpy()
    return e / (np.linalg.norm(e) + 1e-8)

def cos(a, b): return float(np.dot(a, b)) if (a is not None and b is not None) else None

_c = {}
def fembed_path(p):
    if p not in _c: _c[p] = fembed(cv2.imread(p))
    return _c[p]

# ---- baseline (calibração FaceNet) ----
print("[1/3] baseline FaceNet/MTCNN (6000 pares)...")
pairs = parse_pairs(PAIRS_FILE, LFW_DIR)
lab, sc = [], []
miss = 0
for i, (p1, p2, same) in enumerate(pairs):
    a, b = fembed_path(p1), fembed_path(p2)
    s = cos(a, b)
    if s is None:
        miss += 1; continue
    lab.append(1 if same else 0); sc.append(s)
    if (i + 1) % 1500 == 0: print(f"   {i+1}/{len(pairs)} (sem detecção: {miss})")
lab, sc = np.array(lab), np.array(sc)
fpr, tpr, thr = roc_curve(lab, sc); fnr = 1 - tpr
ie = int(np.nanargmin(np.abs(fpr - fnr)))
def far(t):
    ok = np.where(fpr <= t)[0]; return float(thr[ok[-1]]) if len(ok) else float(thr[0])
TH = {"EER": float(thr[ie]), "FAR1%": far(0.01), "FAR0.1%": far(0.001)}
eer = float((fpr[ie] + fnr[ie]) / 2) * 100
gen, imp = sc[lab == 1], sc[lab == 0]

# ---- ataque blindado ----
print("[2/3] ataque blindado FaceNet/MTCNN (reusa swaps do disco)...")
ids = get_lfw_identities(LFW_DIR)
atk = []; miss_a = 0
for (sn, sp, tn, tp) in generate_swap_pairs(ids, NUM_SWAPS):
    sb = os.path.basename(sp).split('.')[0]; tb = os.path.basename(tp).split('.')[0]
    sf = os.path.join(LFW_SWAPS, f"swap_{sb}_in_{tb}.jpg")
    src_ref = next((p for p in ids[sn] if p != sp), None)
    if not os.path.exists(sf) or src_ref is None: continue
    e_sw, e_ref = fembed(cv2.imread(sf)), fembed_path(src_ref)
    s = cos(e_sw, e_ref)
    if s is None:
        miss_a += 1; continue
    atk.append(s)
atk = np.array(atk)

print("[3/3] relatório...")
def asr(t): return 100.0 * np.mean(atk >= t)
out = []
def P(s=""): print(s); out.append(s)
P("=" * 72)
P("CROSS-CHECK FaceNet (VGGFace2 + MTCNN nativo) — ataque transfere p/ outra família?")
P("=" * 72)
P(f"baseline: genuína {gen.mean():.3f} | impostor {imp.mean():.3f} | EER {eer:.2f}% | n={len(sc)} (sem detecção: {miss})")
P(f"ataque blindado: n={len(atk)} | sim média {atk.mean():.3f} | mediana {np.median(atk):.3f} (sem detecção: {miss_a})")
P(f"  {'limiar':<10}{'valor':>9}{'ASR':>9}{'TPR genuína':>13}")
for k in ["EER", "FAR1%", "FAR0.1%"]:
    tpr_k = 100 * np.mean(gen >= TH[k])
    P(f"  {k:<10}{TH[k]:>9.4f}{asr(TH[k]):>8.1f}%{tpr_k:>12.1f}%")
P("")
# comparação com o AdaFace lida dos resultados atuais (antes era texto fixo)
_al, _as = [], []
for _r in csv.DictReader(open(os.path.join(RES, "lfw_scores_jeito12.csv"))):
    _al.append(int(_r["label"])); _as.append(float(_r["score_j2"]))
_f, _t, _th = roc_curve(np.array(_al), np.array(_as))
def _far_ada(t):
    ok = np.where(_f <= t)[0]; return float(_th[ok[-1]]) if len(ok) else float(_th[0])
_ab = np.loadtxt(os.path.join(RES, "lfw_attack_blindado_scores.csv"), skiprows=1)
P(f"Comparar com AdaFace (LFW blindado): FAR1% {100*np.mean(_ab >= _far_ada(0.01)):.1f}% | "
  f"FAR0.1% {100*np.mean(_ab >= _far_ada(0.001)):.1f}%.")
P("Pré-processamento DENTRO da especificação do FaceNet (MTCNN: recorte da caixa com margem, "
  "160x160 RGB, padronização fixa; sem alinhamento por pontos).")
open(os.path.join(RES, "facenet_crosscheck.txt"), "w").write("\n".join(out))
P(f"\nsalvo: {os.path.join(RES, 'facenet_crosscheck.txt')}")
