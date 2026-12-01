#!/usr/bin/env python3
"""
Figuras qualitativas (com imagens) para a monografia.
==============================================================================
Gera, a partir de dados já presentes no repositório (nenhuma coleta nova):

  fig_exemplos_lfw.png  — exemplos de ataque na LFW: fonte (foto A) -> quadro
                          hospedeiro -> amostra manipulada -> referência blindada
                          (foto B), com a similaridade blindada e a de
                          autocorrespondência. Os exemplos NÃO são escolhidos a
                          dedo: um por faixa de similaridade, sorteado com
                          semente fixa (SEMENTE) dentro da faixa:
                            1. alta      : 10% mais altos
                            2. típica    : |s - mediana| <= 0,02
                            3. marginal  : limiar FAR 1% <= s < limiar FAR 0,1%
                            4. rejeitada : s < limiar FAR 1%
                          Fonte: app/results/lfw_attack_blindado_pares.csv e
                          data/lfw/swaps/ (similaridades lidas do CSV, não
                          recalculadas).

  fig_steve_waugh.png   — referência com dois rostos: a foto B de Steve_Waugh,
                          com as caixas do YOLOv8-Face; o rosto escolhido pela
                          regra original (maior confiança, a pessoa errada) e o
                          escolhido pela regra corrigida (mais central), e a
                          similaridade de cada rosto contra a foto A (recalculada
                          aqui com o mesmo verificador e alinhamento do trabalho).

  fig_exemplo_ytf.png   — um ataque da YTF, com os quadros dos vídeos: fonte (quadro
                          central do vídeo A da vítima), os 5 quadros amostrados do
                          vídeo hospedeiro, os mesmos quadros manipulados e os 5
                          quadros do vídeo B (referência blindada). Par sorteado como
                          o exemplo "típico" acima (|s - mediana| <= 0,02, SEMENTE).
                          s de decisão lido de ytf_attack_blindado_pares.csv; s por
                          quadro recalculado (cada quadro contra o vetor médio da
                          referência), com conferência do s do vídeo contra o CSV.

  Limiares da LFW (faixas e vereditos) lidos de lfw_scores_jeito12.csv; a figura
  do cenário ao vivo usa os limiares registrados no protocolo (0,1562 e 0,2289).

Uso:  .venv/bin/python app/figuras_qualitativas.py [pasta_de_saida]
      (padrão: app/results/figuras_qualitativas/)
"""
import os, sys, csv, glob, random
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(REPO, "app", "results")
LFW = os.path.join(REPO, "data", "lfw", "lfw_home", "lfw_funneled")
SWAPS = os.path.join(REPO, "data", "lfw", "swaps")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RES, "figuras_qualitativas")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(REPO, "yolo8face_adaface"))
sys.path.insert(0, os.path.join(REPO, "app"))

SEMENTE = 42


def _limiares_lfw():
    """τ FAR 1% e FAR 0,1% da linha de base da LFW (jeito 2), recalculados de
    lfw_scores_jeito12.csv com a mesma regra de blindar_refs.py."""
    from sklearn.metrics import roc_curve
    lab, sc = [], []
    for r in csv.DictReader(open(os.path.join(RES, "lfw_scores_jeito12.csv"))):
        lab.append(int(r["label"])); sc.append(float(r["score_j2"]))
    fpr, _, th = roc_curve(np.array(lab), np.array(sc))
    far = lambda t: float(th[np.where(fpr <= t)[0][-1]])
    return far(0.01), far(0.001)


THR1, THR01 = _limiares_lfw()                    # LFW jeito 2 (Tabela 3)
# Cenário ao vivo: limiares registrados no protocolo (PROTOCOLO_VCAM.md §3.2), da
# linha de base com a regra original de seleção do rosto. A análise principal do
# cenário ao vivo continua sendo a registrada (DESVIOS_PROTOCOLO_VCAM.md, item 4).
THR1_VIVO, THR01_VIVO = 0.1562, 0.2289
VERDE, VERMELHO, CINZA = "#2e7d32", "#b22418", "#555555"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "savefig.dpi": 250})


def v(x, nd=3):
    return f"{x:.{nd}f}".replace(".", ",")


def nome(s):
    return s.replace("_", " ")


def rgb(path):
    im = cv2.imread(path)
    if im is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def ref_blindada(src_name, src_img):
    """Mesma regra de blindar_refs.py: primeira outra foto (ordem alfabética) do source."""
    fotos = sorted(f for f in os.listdir(os.path.join(LFW, src_name))
                   if f.lower().endswith((".jpg", ".jpeg", ".png")))
    outras = [f for f in fotos if f != src_img]
    return outras[0]


# ==============================================================================
# Figura: exemplos de ataque na LFW
# ==============================================================================
def selecionar_exemplos():
    """(escolhidos, mediana, p90): um par por faixa, sorteado com SEMENTE (ver docstring)."""
    linhas = [r for r in csv.DictReader(open(os.path.join(RES, "lfw_attack_blindado_pares.csv")))
              if r["similarity_blindado"]]
    for r in linhas:
        r["s"] = float(r["similarity_blindado"])
        r["self"] = float(r["similarity_self"]) if r["similarity_self"] else None
    s = np.array([r["s"] for r in linhas])
    med, p90 = float(np.median(s)), float(np.percentile(s, 90))
    faixas = [
        ("alta", [r for r in linhas if r["s"] >= p90]),
        ("típica", [r for r in linhas if abs(r["s"] - med) <= 0.02]),
        ("marginal", [r for r in linhas if THR1 <= r["s"] < THR01]),
        ("rejeitada", [r for r in linhas if r["s"] < THR1]),
    ]
    rng = random.Random(SEMENTE)
    escolhidos = []
    for rot, cand in faixas:
        cand = sorted(cand, key=lambda r: int(r["pair_idx"]))
        cand = [r for r in cand if os.path.exists(os.path.join(
            SWAPS, f"swap_{r['source_img'][:-4]}_in_{r['target_img'][:-4]}.jpg"))]
        escolhidos.append((rot, len(cand), rng.choice(cand)))
    return escolhidos, med, p90


def fig_exemplos():
    escolhidos, med, p90 = selecionar_exemplos()
    cols =["Fonte do swap\n(foto A da vítima)", "Quadro hospedeiro\n(outra identidade)",
            "Amostra manipulada\n(saída do FaceFusion)", "Referência cadastrada\n(foto B: blindada)"]
    fig, axs = plt.subplots(len(escolhidos), 4, figsize=(7.6, 2.15 * len(escolhidos) + 0.5))
    for j, c in enumerate(cols):
        axs[0, j].set_title(c, fontsize=9, pad=6)

    print("\nexemplos escolhidos (faixa, n candidatos, par):")
    for i, (rot, n, r) in enumerate(escolhidos):
        src, tgt = r["source_name"], r["target_name"]
        ref = ref_blindada(src, r["source_img"])
        swap = os.path.join(SWAPS, f"swap_{r['source_img'][:-4]}_in_{r['target_img'][:-4]}.jpg")
        ims = [rgb(os.path.join(LFW, src, r["source_img"])), rgb(os.path.join(LFW, tgt, r["target_img"])),
               rgb(swap), rgb(os.path.join(LFW, src, ref))]
        legs = [f"{nome(src)}\n{r['source_img'][:-4][-4:]}", f"{nome(tgt)}\n{r['target_img'][:-4][-4:]}",
                "", f"{nome(src)}\n{ref[:-4][-4:]}"]
        aceita = r["s"] >= THR1
        for j in range(4):
            ax = axs[i, j]
            ax.imshow(ims[j]); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(j == 2); sp.set_color(VERDE if aceita else VERMELHO); sp.set_linewidth(2.2)
            if j != 2:
                ax.set_xlabel(legs[j], fontsize=7.5, color=CINZA, labelpad=2)
        veredito = "ACEITA" if aceita else "REJEITADA"
        txt = f"s = {v(r['s'])}  →  {veredito}"
        if r["self"] is not None:
            txt += f"\n(autocorresp.: {v(r['self'])})"
        axs[i, 2].set_xlabel(txt, fontsize=7.8, color=VERDE if aceita else VERMELHO,
                             fontweight="bold", labelpad=2)
        axs[i, 0].set_ylabel(f"{i+1}. {rot}", fontsize=9, rotation=90, labelpad=6)
        print(f"  {rot:<10} n={n:<5} par {r['pair_idx']}: {src}/{r['source_img']} em "
              f"{tgt}/{r['target_img']}, ref {ref}, s={r['s']:.4f}, self={r['self']}")

    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    p = os.path.join(OUT, "fig_exemplos_lfw.png")
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    print(f"salvo: {p}  (mediana s = {med:.3f}, p90 = {p90:.3f})")
    return escolhidos, med, p90


# ==============================================================================
# Figura: Steve_Waugh (referência com dois rostos)
# ==============================================================================
def fig_steve_waugh():
    from src import AdaFaceVerifier
    from src.utils import get_similarity, align_face
    ver = AdaFaceVerifier(os.path.join(REPO, "yolo8face_adaface", "configs", "config.yaml"), face_select="central")

    pa = os.path.join(LFW, "Steve_Waugh", "Steve_Waugh_0001.jpg")
    pb = os.path.join(LFW, "Steve_Waugh", "Steve_Waugh_0002.jpg")
    ia, ib = cv2.imread(pa), cv2.imread(pb)

    e_a = ver.get_embedding(ia)                      # caminho do sistema (maior confiança)
    res = ver.detector(ib, verbose=False)[0]
    caixas = res.boxes.xyxy.cpu().numpy()
    confs = res.boxes.conf.cpu().numpy()
    lmks = res.keypoints.xy.cpu().numpy()
    rostos = []
    for k in range(len(caixas)):
        al = align_face(ib, lmks[k].astype(np.float32))
        e = ver.get_embedding(ib, landmarks=lmks[k].astype(np.float32))
        rostos.append(dict(box=caixas[k], conf=float(confs[k]), al=al,
                           sim=get_similarity(e_a, e)))
    from src.utils import select_face_index
    k_conf = select_face_index(caixas, ib.shape, "confianca")     # regra original
    k_cent = select_face_index(caixas, ib.shape, "central")       # regra corrigida
    e_b_sis = ver.get_embedding(ib)                  # o que o sistema faz sozinho (regra do config)
    sim_sis = get_similarity(e_a, e_b_sis)
    print("\nSteve_Waugh, foto B:")
    for k, r in enumerate(rostos):
        print(f"  rosto {k}: conf={r['conf']:.3f}  sim vs foto A = {r['sim']:.4f}")
    print(f"  regra original -> rosto {k_conf}; regra corrigida -> rosto {k_cent}; "
          f"caminho do sistema ({ver.face_select}): sim = {sim_sis:.4f}")

    fig = plt.figure(figsize=(7.6, 3.6))
    gs = fig.add_gridspec(2, 4, width_ratios=[1.25, 1.25, 0.62, 0.62], height_ratios=[1, 1],
                          wspace=0.24, hspace=0.35)
    ax_a = fig.add_subplot(gs[:, 0]); ax_b = fig.add_subplot(gs[:, 1])
    ax_a.imshow(cv2.cvtColor(ia, cv2.COLOR_BGR2RGB)); ax_a.set_title("Foto A (fonte do swap)", fontsize=9)
    ax_b.imshow(cv2.cvtColor(ib, cv2.COLOR_BGR2RGB)); ax_b.set_title("Foto B (referência cadastrada)", fontsize=9)
    for ax in (ax_a, ax_b):
        ax.set_xticks([]); ax.set_yticks([])
    for k, r in enumerate(rostos):
        x1, y1, x2, y2 = r["box"]
        cor = VERDE if k == k_cent else (VERMELHO if k == k_conf else CINZA)
        ax_b.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=cor, lw=2))
        ax_b.text(x1, y1 - 3, f"{k+1}", color="white", fontsize=8, fontweight="bold",
                  va="bottom", bbox=dict(fc=cor, ec="none", pad=1.2))
        ax_c = fig.add_subplot(gs[k, 2] if k < 2 else gs[1, 3])
        ax_c.imshow(cv2.cvtColor(r["al"], cv2.COLOR_BGR2RGB)); ax_c.set_xticks([]); ax_c.set_yticks([])
        for sp in ax_c.spines.values():
            sp.set_color(cor); sp.set_linewidth(2)
        if k == k_conf and k == k_cent:
            rot = "escolhido pelas duas regras"
        elif k == k_conf:
            rot = "regra original\n(maior confiança)"
        elif k == k_cent:
            rot = "regra corrigida\n(mais central)"
        else:
            rot = "não usado"
        ax_c.set_title(f"rosto {k+1}: {rot}", fontsize=7.5, color=cor)
        ax_t = fig.add_subplot(gs[k, 3]); ax_t.axis("off")
        ax_t.text(0.0, 0.5, f"confiança {v(r['conf'], 2)}\n\ns vs foto A\n= {v(r['sim'])}",
                  fontsize=8, va="center", color=cor, fontweight="bold")
    p = os.path.join(OUT, "fig_steve_waugh.png")
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    print(f"salvo: {p}")
    return rostos, sim_sis


_VER = None


def verificador(face_select="central"):
    """Verificador das figuras. LFW: regra "central"; cenário ao vivo: regra registrada ("confianca")."""
    global _VER
    if _VER is None or _VER.face_select != face_select:
        from src import AdaFaceVerifier
        _VER = AdaFaceVerifier(os.path.join(REPO, "yolo8face_adaface", "configs", "config.yaml"), face_select=face_select)
    return _VER


def lfw_ids():
    """{nome: [caminhos ordenados]} com >= 2 fotos — mesma regra de run_swaps_lfw."""
    from run_swaps_lfw import get_lfw_identities
    return get_lfw_identities(LFW)


# ==============================================================================
# Figura: fotos-fonte das sessões com menor e maior transferência (§6.11)
# ==============================================================================
def desvio_nariz(lmk):
    """Deslocamento horizontal do nariz em relação ao ponto médio dos olhos, em
    frações da distância entre os olhos. 0 = frontal; |valor| maior = rosto mais
    girado. Indicador descritivo, não é estimativa de ângulo."""
    le, re, nz = lmk[0], lmk[1], lmk[2]
    iod = float(np.linalg.norm(re - le))
    return float((nz[0] - (le[0] + re[0]) / 2) / iod) if iod > 0 else float("nan")


def fig_pose_fonte():
    import json
    ver = verificador("confianca")              # fotos do cenário ao vivo: regra registrada
    plano = {p["id"]: p for p in json.load(open(os.path.join(RES, "sessoes_plano_vcam.json")))}
    med = {}
    for r in csv.DictReader(open(os.path.join(RES, "vcam_sessoes.csv"))):
        if r["grupo"] == "atq":
            ident = r["sessao"].split("_", 2)[2]
            med[ident] = float(r["mediana_canal"])
    tab = []
    for ident, m in med.items():
        img = cv2.imread(os.path.join(REPO, plano[ident]["fotoA"]))
        _, lmk = ver.detect(img)
        tab.append(dict(id=ident, med=m, img=img, lmk=lmk, d=desvio_nariz(lmk)))
    tab.sort(key=lambda r: r["med"])
    print("\nfotos-fonte (condição por câmera virtual), da menor à maior mediana:")
    for r in tab:
        print(f"  {r['id']:<24} mediana={r['med']:.3f}  desvio do nariz={r['d']:+.2f}")
    sel = tab[:2] + tab[-2:]

    fig, axs = plt.subplots(1, 4, figsize=(7.6, 2.75))
    for j, r in enumerate(sel):
        ax = axs[j]
        ax.imshow(cv2.cvtColor(r["img"], cv2.COLOR_BGR2RGB)); ax.set_xticks([]); ax.set_yticks([])
        le, re, nz = r["lmk"][0], r["lmk"][1], r["lmk"][2]
        mx = (le[0] + re[0]) / 2
        ax.plot([mx, mx], [min(le[1], re[1]) - 25, nz[1] + 20], color="white", lw=1, ls="--")
        ax.plot([le[0], re[0]], [le[1], re[1]], color="white", lw=1)
        ax.plot(r["lmk"][:, 0], r["lmk"][:, 1], "o", ms=3, color="#ffd400", mec="black", mew=0.4)
        ax.annotate("", xy=(nz[0], nz[1] + 12), xytext=(mx, nz[1] + 12),
                    arrowprops=dict(arrowstyle="->", color="#ffd400", lw=1.4))
        cor = VERMELHO if j < 2 else VERDE
        for sp in ax.spines.values():
            sp.set_color(cor); sp.set_linewidth(2)
        ax.set_title(nome(r["id"]), fontsize=8.5)
        ax.set_xlabel(f"mediana da sessão: {v(r['med'])}\ndesvio do nariz: {v(r['d'], 2)}",
                      fontsize=8, color=cor)
    fig.text(0.27, 0.99, "menores medianas de ataque", ha="center", fontsize=9, color=VERMELHO)
    fig.text(0.76, 0.99, "maiores medianas de ataque", ha="center", fontsize=9, color=VERDE)
    fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=0.6)
    p = os.path.join(OUT, "fig_pose_fonte.png")
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    print(f"salvo: {p}")
    return tab


# ==============================================================================
# Figura: controles do lado do ataque (Tabela 8), um exemplo
# ==============================================================================
def fig_controles(pair_idx=None):
    """Repete, para um par, exatamente as referências de app/controles_ataque.py:
    ref do SRC e do TGT = primeira outra foto da identidade; identidade aleatória
    = random.Random(42), consumido na mesma ordem do script original.
    Padrão: o exemplo "típico" de fig_exemplos (mesmo sorteio)."""
    from run_swaps_lfw import generate_swap_pairs, NUM_SWAPS
    from src.utils import get_similarity
    if pair_idx is None:
        pair_idx = int(next(r for rot, _, r in selecionar_exemplos()[0] if rot == "típica")["pair_idx"])
    ver = verificador()
    ids = lfw_ids()
    names = list(ids.keys())
    pairs = generate_swap_pairs(ids, NUM_SWAPS)
    rng = random.Random(42)

    def emb(img):
        e = ver.get_embedding(img)
        return None if e is None else e.cpu().numpy()

    alvo = None
    for i, (sn, sp, tn, tp) in enumerate(pairs):
        sb = os.path.basename(sp).split(".")[0]; tb = os.path.basename(tp).split(".")[0]
        sf = os.path.join(SWAPS, f"swap_{sb}_in_{tb}.jpg")
        if not os.path.exists(sf):
            continue
        e_sw = emb(cv2.imread(sf))
        if e_sw is None:
            continue
        src_ref = next((p for p in ids[sn] if p != sp), None)
        tgt_ref = next((p for p in ids[tn] if p != tp), None)
        rnd_name = rng.choice([n for n in names if n not in (sn, tn)])
        if i == pair_idx:
            alvo = (sn, sp, tn, tp, sf, src_ref, tgt_ref, ids[rnd_name][0], rnd_name, e_sw)
            break
    if alvo is None:
        sys.exit(f"par {pair_idx} não encontrado")
    sn, sp, tn, tp, sf, src_ref, tgt_ref, rnd_ref, rnd_name, e_sw = alvo
    refs = [("vítima personificada\n(foto B)", sn, src_ref),
            ("dono do quadro hospedeiro\n(outra foto)", tn, tgt_ref),
            ("identidade sorteada", rnd_name, rnd_ref)]
    sims = [get_similarity(e_sw, emb(cv2.imread(r[2]))) for r in refs]
    print(f"\ncontroles, par {pair_idx}: swap {os.path.basename(sf)}")
    for (rot, nm, pth), s in zip(refs, sims):
        print(f"  {rot.splitlines()[0]:<26} {nm}/{os.path.basename(pth)}  s={s:.4f}")

    fig = plt.figure(figsize=(7.6, 2.9))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 0.18, 1, 1, 1], wspace=0.08)
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(rgb(sf)); ax0.set_xticks([]); ax0.set_yticks([])
    ax0.set_title("Amostra manipulada", fontsize=8.5)
    ax0.set_xlabel(f"{nome(sn)} colado\nsobre {nome(tn)}", fontsize=7.5, color=CINZA)
    axm = fig.add_subplot(gs[0, 1]); axm.axis("off")
    axm.annotate("", xy=(1, 0.5), xytext=(0, 0.5), xycoords="axes fraction",
                 arrowprops=dict(arrowstyle="-|>", color=CINZA, lw=1.2))
    for j, ((rot, nm, pth), s) in enumerate(zip(refs, sims)):
        ax = fig.add_subplot(gs[0, j + 2])
        ax.imshow(rgb(pth)); ax.set_xticks([]); ax.set_yticks([])
        ok = s >= THR1
        cor = VERDE if ok else VERMELHO
        for sp_ in ax.spines.values():
            sp_.set_color(cor); sp_.set_linewidth(2)
        ax.set_title(rot, fontsize=8)
        ax.set_xlabel(f"{nome(nm)}\ns = {v(s)} → {'aceita' if ok else 'rejeitada'}",
                      fontsize=7.8, color=cor)
    p = os.path.join(OUT, "fig_controles_ataque.png")
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    print(f"salvo: {p}")
    return sims


# ==============================================================================
# Figura: jeito 1 x jeito 2 (§6.2)
# ==============================================================================
def fig_alinhamento():
    from baseline_lfw import parse_pairs
    from src.utils import get_similarity, align_face, ARCFACE_REF_112
    ver = verificador()
    linhas = list(csv.DictReader(open(os.path.join(RES, "lfw_scores_jeito12.csv"))))
    gen = [r for r in linhas if r["label"] == "1"]
    d = np.array([float(r["score_j2"]) - float(r["score_j1"]) for r in gen])
    med_d = float(np.median(d))
    cand = sorted([r for r, di in zip(gen, d) if abs(di - med_d) <= 0.02],
                  key=lambda x: int(x["pair_id"]))
    random.Random(SEMENTE).shuffle(cand)
    pares = parse_pairs(os.path.join(REPO, "data", "lfw", "pairs.txt"), LFW)

    def n_rostos(path):
        return int(len(ver.detector(cv2.imread(path), verbose=False)[0].boxes))

    # primeiro par sorteado em que as duas fotos têm um único rosto (figura didática,
    # sem terceiros na imagem)
    for r in cand:
        p1, p2, same = pares[int(r["pair_id"])]
        assert same
        if n_rostos(p1) == 1 and n_rostos(p2) == 1:
            break

    def proc(path):
        img = cv2.imread(path)
        bbox, lmk = ver.detect(img)
        e1 = ver.get_embedding(img, bbox=bbox, align=False).cpu().numpy()
        e2 = ver.get_embedding(img, bbox=bbox, landmarks=lmk, align=True).cpu().numpy()
        x1, y1, x2, y2 = bbox
        crop = cv2.resize(img[max(0, y1):y2, max(0, x1):x2], (112, 112))
        return img, bbox, lmk, crop, align_face(img, lmk), e1, e2

    A, B = proc(p1), proc(p2)
    s1, s2 = get_similarity(A[5], B[5]), get_similarity(A[6], B[6])
    print(f"\nalinhamento: par {r['pair_id']} ({os.path.basename(p1)} x {os.path.basename(p2)}) | "
          f"ganho mediano j2-j1 = {med_d:+.3f} | CSV j1={float(r['score_j1']):.4f} j2={float(r['score_j2']):.4f} | "
          f"recalculado j1={s1:.4f} j2={s2:.4f}")

    fig, axs = plt.subplots(2, 3, figsize=(6.4, 4.5), gridspec_kw={"width_ratios": [1.6, 1, 1]})
    for i, (img, bbox, lmk, crop, al, _, _) in enumerate((A, B)):
        ax = axs[i, 0]
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        x1, y1, x2, y2 = bbox
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="#1f4e79", lw=1.6))
        ax.plot(lmk[:, 0], lmk[:, 1], "o", ms=3, color="#ffd400", mec="black", mew=0.4)
        ax.set_ylabel(f"imagem {i+1}", fontsize=8.5)
        axs[i, 1].imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        axs[i, 2].imshow(cv2.cvtColor(al, cv2.COLOR_BGR2RGB))
        axs[i, 2].plot(ARCFACE_REF_112[:, 0], ARCFACE_REF_112[:, 1], "+", ms=6, color="#00e5ff", mew=1.2)
        for ax in axs[i]:
            ax.set_xticks([]); ax.set_yticks([])
    axs[0, 0].set_title("Detecção\n(caixa e 5 pontos)", fontsize=8.5)
    axs[0, 1].set_title("Jeito 1\nrecorte cru da caixa", fontsize=8.5)
    axs[0, 2].set_title("Jeito 2\nalinhado aos 5 pontos", fontsize=8.5)
    axs[1, 0].set_xlabel(nome(os.path.basename(p1)[:-9]), fontsize=8, color=CINZA)
    axs[1, 1].set_xlabel(f"s = {v(s1)}", fontsize=9, fontweight="bold", color=CINZA)
    axs[1, 2].set_xlabel(f"s = {v(s2)}", fontsize=9, fontweight="bold", color=VERDE)
    fig.tight_layout(h_pad=0.4, w_pad=0.5)
    p = os.path.join(OUT, "fig_alinhamento.png")
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    print(f"salvo: {p}")
    return s1, s2


# ==============================================================================
# Figura: similaridade por quadro ao longo de uma sessão (ataque x controle)
# ==============================================================================
def fig_serie_temporal():
    """Logs OFICIAIS do sistema-alvo (sessoes_vcam/*_B.csv), sem nova coleta.
    Regra de escolha: a identidade cuja mediana de ataque é a mais próxima da
    mediana das 15 medianas de ataque; mostra-se o ataque e o controle dessa
    mesma identidade (mesma referência cadastrada). Duplicados são descartados;
    a mediana é a dos quadros com detecção, como na regra principal."""
    pasta = os.path.join(RES, "sessoes_vcam")

    def ler(path):
        t, s = [], []
        for r in csv.DictReader(open(path)):
            if r["duplicado"] == "1" or r["detectado"] != "1" or not r["similarity"]:
                continue
            t.append(float(r["t_rel"])); s.append(float(r["similarity"]))
        return np.array(t), np.array(s)

    atq = {}
    for f in sorted(glob.glob(os.path.join(pasta, "atq_[0-9][0-9]_*_B.csv"))):
        base = os.path.basename(f)[:-6]
        atq[base.split("_", 2)[2]] = (base.split("_")[1], float(np.median(ler(f)[1])))
    med_geral = float(np.median([m for _, m in atq.values()]))
    ident = min(atq, key=lambda k: (abs(atq[k][1] - med_geral), k))
    nn = atq[ident][0]
    ta, sa = ler(os.path.join(pasta, f"atq_{nn}_{ident}_B.csv"))
    tc, sc = ler(os.path.join(pasta, f"imp_{nn}_{ident}_B.csv"))
    ma, mc = float(np.median(sa)), float(np.median(sc))
    print(f"\nsérie temporal: mediana das 15 medianas de ataque = {med_geral:.4f} -> {ident} (sessão {nn})")
    print(f"  ataque  : {len(sa)} quadros, mediana {ma:.4f}, mín {sa.min():.3f}, máx {sa.max():.3f}")
    print(f"  controle: {len(sc)} quadros, mediana {mc:.4f}, mín {sc.min():.3f}, máx {sc.max():.3f}")

    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    THR1, THR01 = THR1_VIVO, THR01_VIVO          # limiares registrados do cenário ao vivo
    ax.axhspan(-1, THR1, color="#eeeeee", zorder=0)
    ax.plot(ta, sa, color=VERMELHO, lw=1, label=f"ataque (troca de rosto): {len(sa)} quadros")
    ax.plot(tc, sc, color=CINZA, lw=1, label=f"controle (rosto real): {len(sc)} quadros")
    ax.axhline(ma, color=VERMELHO, lw=1.2, ls="--")
    ax.axhline(mc, color=CINZA, lw=1.2, ls="--")
    ax.axhline(THR1, color=VERDE, lw=1.4)
    ax.axhline(THR01, color=VERDE, lw=1, ls=":")
    xmax = max(ta.max(), tc.max())
    ax.text(xmax, max(ma, sa.max()) + 0.015, f"mediana {v(ma)} → aceita", ha="right", va="bottom",
            fontsize=8, color=VERMELHO)
    ax.text(xmax, min(mc, sc.min()) - 0.015, f"mediana {v(mc)} → rejeitada", ha="right", va="top",
            fontsize=8, color=CINZA)
    ax.text(0.3, THR1 + 0.012, f"limiar de operação {v(THR1, 4)} (FAR 1%)", fontsize=7.5, color=VERDE, va="bottom")
    ax.text(0.3, THR01 + 0.012, f"FAR 0,1%: {v(THR01, 4)}", fontsize=7.5, color=VERDE, va="bottom")
    ax.text(0.3, -0.27, "rejeição", fontsize=7.5, color="#888888")
    ax.set_xlim(0, xmax + 0.3)
    ax.set_ylim(-0.3, 0.85)
    ax.set_xlabel("tempo na sessão (s)")
    ax.set_ylabel("similaridade do cosseno")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: v(x, 0)))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: "0" if abs(x) < 1e-9 else v(x, 1)))
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(loc="center right", fontsize=8, frameon=False, bbox_to_anchor=(1, 0.62))
    ax.set_title(f"{nome(ident)}: sessões de ataque e de controle pela câmera virtual",
                 fontsize=9.5, loc="left")
    fig.tight_layout()
    p = os.path.join(OUT, "fig_serie_temporal.png")
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    print(f"salvo: {p}")


# ==============================================================================
# Figura: exemplo de ataque na YTF (quadros dos vídeos)
# ==============================================================================
def _anotacao_ytf(frame_path):
    """(x_centro, y_centro, largura, altura) do rosto anotado pela YTF, ou None."""
    p = os.path.normpath(os.path.abspath(frame_path))
    vid = os.path.dirname(p); pessoa = os.path.dirname(vid); db = os.path.dirname(pessoa)
    chave = f"{os.path.basename(pessoa)}\\{os.path.basename(vid)}\\{os.path.basename(p)}"
    for linha in open(os.path.join(db, os.path.basename(pessoa) + ".labeled_faces.txt"), errors="ignore"):
        q = linha.strip().split(",")
        if q[0] == chave:
            return tuple(float(x) for x in q[2:6])
    return None


def _recorte(img, ann, k=2.6):
    """Recorte quadrado de lado k x largura anotada, centrado no rosto (bordas pretas se sair)."""
    x, y, w, _ = ann
    lado = int(round(k * w)); x0 = int(round(x - lado / 2)); y0 = int(round(y - lado / 2))
    tela = np.zeros((lado, lado, 3), dtype=img.dtype)
    xa, ya = max(x0, 0), max(y0, 0)
    xb, yb = min(x0 + lado, img.shape[1]), min(y0 + lado, img.shape[0])
    tela[ya - y0:yb - y0, xa - x0:xb - x0] = img[ya:yb, xa:xb]
    return tela


def fig_exemplo_ytf():
    """Um ataque da YTF: fonte (quadro central do vídeo A da vítima), os cinco quadros
    amostrados do vídeo hospedeiro, os mesmos quadros manipulados e os cinco quadros do
    vídeo B da vítima (referência blindada). Par sorteado como o exemplo "típico" da
    Fig. de exemplos da LFW: |s - mediana| <= 0,02, semente SEMENTE, entre os pares com
    os cinco quadros manipulados. A similaridade de decisão (média dos vetores) é lida
    do CSV; as similaridades por quadro são recalculadas com o mesmo verificador e
    conferidas contra o CSV."""
    from baseline_ytf import get_ytf_identities, YTF_DATA_DIR, FRAMES_TO_SAMPLE
    from ytf_anotacoes import ponto_ytf
    from src.utils import get_similarity
    from sklearn.metrics import roc_curve
    YTF_SW = os.path.join(REPO, "data", "YouTubeFaces", "swaps")

    lab, sc = [], []
    for r in csv.DictReader(open(os.path.join(RES, "ytf_scores_jeito12.csv"))):
        lab.append(int(r["label"])); sc.append(float(r["score_j2"]))
    fpr, _, th = roc_curve(np.array(lab), np.array(sc))
    thr1 = float(th[np.where(fpr <= 0.01)[0][-1]])

    linhas = [r for r in csv.DictReader(open(os.path.join(RES, "ytf_attack_blindado_pares.csv")))
              if r["similarity_blindado"]]
    for r in linhas:
        r["s"] = float(r["similarity_blindado"])
    med = float(np.median([r["s"] for r in linhas]))
    swp = lambda r, j: os.path.join(YTF_SW, f"swap_{r['source_name']}_{r['source_vid']}_in_"
                                            f"{r['target_name']}_{r['target_vid']}_f{j}.jpg")
    cand = sorted([r for r in linhas if abs(r["s"] - med) <= 0.02], key=lambda r: int(r["pair_idx"]))
    cand = [r for r in cand if all(os.path.exists(swp(r, j)) for j in range(5))]
    r = random.Random(SEMENTE).choice(cand)

    ids = get_ytf_identities(os.path.join(REPO, YTF_DATA_DIR))
    def amostra(fr, n=FRAMES_TO_SAMPLE):       # mesma regra de blindar_refs.py
        return [fr[i] for i in np.linspace(0, len(fr) - 1, n).astype(int)] if len(fr) > n else fr
    src_v = ids[r["source_name"]][r["source_vid"]]
    fonte = src_v[len(src_v) // 2]                                   # mesma regra de run_swaps_ytf.py
    hosp = amostra(ids[r["target_name"]][r["target_vid"]])
    refs = amostra(ids[r["source_name"]][r["ref_vid"]])
    manip = [swp(r, j) for j in range(5)]

    ver = verificador("central")
    emb = lambda path, pt: ver.get_embedding(cv2.imread(path), ref_point=pt).cpu().numpy()
    unit = lambda m: m / np.linalg.norm(m)
    e_ref = unit(np.mean([emb(p, ponto_ytf(p)) for p in refs], axis=0))
    e_man = [emb(m, ponto_ytf(h)) for m, h in zip(manip, hosp)]       # anotação do quadro original
    e_hos = [emb(h, ponto_ytf(h)) for h in hosp]
    s_video = get_similarity(unit(np.mean(e_man, axis=0)), e_ref)
    s_man = [get_similarity(e, e_ref) for e in e_man]
    s_hos = [get_similarity(e, e_ref) for e in e_hos]
    assert abs(s_video - r["s"]) < 1e-3, (s_video, r["s"])          # confere com o CSV publicado
    aceita = r["s"] >= thr1
    cor = VERDE if aceita else VERMELHO
    # quadro em que o FaceFusion trocou outro rosto: o rosto avaliado continua com
    # similaridade de impostor (critério só para a legenda da figura)
    outro = [j for j in range(5) if s_man[j] < thr1]

    fig = plt.figure(figsize=(7.6, 5.4))
    gs = fig.add_gridspec(3, 7, width_ratios=[1.3, 0.16, 1, 1, 1, 1, 1], wspace=0.07, hspace=0.55)
    def mostra(ax, img_rgb, borda=None):
        ax.imshow(img_rgb); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(borda is not None)
            if borda:
                sp.set_color(borda); sp.set_linewidth(2)

    a = fig.add_subplot(gs[0, 0])
    mostra(a, cv2.cvtColor(_recorte(cv2.imread(fonte), _anotacao_ytf(fonte)), cv2.COLOR_BGR2RGB))
    a.set_title("Fonte do swap\n(quadro central do vídeo A)", fontsize=8)
    a.set_xlabel(f"{nome(r['source_name'])}, vídeo {r['source_vid']}", fontsize=7.2, color=CINZA, labelpad=2)

    j4 = outro[0] if outro else 0
    a = fig.add_subplot(gs[1, 0])
    full = cv2.cvtColor(cv2.imread(manip[j4]), cv2.COLOR_BGR2RGB)
    mostra(a, full, cor)
    x, y, w, h = _anotacao_ytf(hosp[j4])
    a.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fill=False, ec="#f2c200", lw=1.4))
    a.set_title(f"Quadro {j4 + 1} inteiro\n(caixa: rosto avaliado)", fontsize=8)

    a = fig.add_subplot(gs[2, 0]); a.axis("off")
    a.text(0.5, 0.5, "Decisão do vídeo\n(média dos 5 vetores)\n\n"
           f"s = {v(r['s'])}  →  {'ACEITA' if aceita else 'REJEITADA'}\n"
           f"(autocorresp.: {v(float(r['similarity_self']))})",
           ha="center", va="center", fontsize=7.5, color=cor, fontweight="bold", transform=a.transAxes)

    titulos = [f"Vídeo hospedeiro: os 5 quadros amostrados ({nome(r['target_name'])}, vídeo {r['target_vid']})",
               "Os mesmos quadros manipulados (saída do FaceFusion)",
               f"Referência cadastrada (blindada): 5 quadros do vídeo B ({nome(r['source_name'])}, vídeo {r['ref_vid']})"]
    for i, (quadros, anns) in enumerate([(hosp, hosp), (manip, hosp), (refs, refs)]):
        for j in range(5):
            a = fig.add_subplot(gs[i, j + 2])
            img = cv2.cvtColor(_recorte(cv2.imread(quadros[j]), _anotacao_ytf(anns[j])), cv2.COLOR_BGR2RGB)
            mostra(a, img, cor if i == 1 else None)
            if j == 0:
                a.set_title(titulos[i], fontsize=8, loc="left", pad=4)
            if i == 0:
                a.set_xlabel(f"s = {v(s_hos[j])}", fontsize=7.2, color=CINZA, labelpad=2)
            elif i == 1:
                extra = "\n(outro rosto trocado)" if j in outro else ""
                a.set_xlabel(f"s = {v(s_man[j])}{extra}", fontsize=7.2, color=CINZA, labelpad=2)

    p = os.path.join(OUT, "fig_exemplo_ytf.png")
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    print(f"\nexemplo YTF (típico; mediana {med:.3f}, {len(cand)} candidatos): par {r['pair_idx']} "
          f"{r['source_name']}/{r['source_vid']} em {r['target_name']}/{r['target_vid']}, ref vídeo {r['ref_vid']}")
    print(f"  fonte {os.path.basename(fonte)}; hospedeiro {[os.path.basename(q) for q in hosp]}; "
          f"ref {[os.path.basename(q) for q in refs]}")
    print(f"  s vídeo {s_video:.4f} (CSV {r['s']:.4f}), self {r['similarity_self']}, τ FAR1% {thr1:.4f}")
    print(f"  s por quadro, hospedeiro: {[round(x, 3) for x in s_hos]}; manipulado: {[round(x, 3) for x in s_man]}")
    print(f"salvo: {p}")


FIGURAS = {"exemplos": fig_exemplos, "steve": fig_steve_waugh, "pose": fig_pose_fonte,
           "controles": fig_controles, "alinhamento": fig_alinhamento,
           "serie": fig_serie_temporal, "ytf": fig_exemplo_ytf}

if __name__ == "__main__":
    # .venv/bin/python app/figuras_qualitativas.py [pasta] [figura ...]   (padrão: todas)
    pedidas = [x for x in sys.argv[2:] if x in FIGURAS] or list(FIGURAS)
    for nome_fig in pedidas:
        FIGURAS[nome_fig]()
