#!/usr/bin/env python3
"""
Separação entre sessões de ataque e de controle no cenário ao vivo.
==============================================================================
Calcula, para as duas condições do cenário ao vivo, as estatísticas de separação
da monografia (Seção 4.4.3, Eq. 4.5 e 4.6; resultados nas Seções 6.6.1 e 6.6.2):

  * d de Cohen entre as medianas das sessões de ataque e de controle, com
    desvio-padrão combinado (variâncias amostrais, ddof = 1);
  * teste exato unilateral de Mann-Whitney (ataque > controle). Com separação
    completa, U = n_ataque x n_controle e p = 1 / C(n_ataque + n_controle, n_ataque).

Só lê os registros das sessões; não grava nada nelas. A mediana de cada sessão
segue a mesma regra dos agregadores já usados:

  emulada        app/results/sessoes/atq_*.csv (quadros mode == "ATAQUE") e
                 sessoes/imp_*.csv (quadros mode == "PASSTHROUGH"), como em
                 agg_sessoes_realtime.py e analise_controles_realtime.py. A
                 sessão inválida (Steve_Waugh: similaridade genuína entre as fotos
                 A e B de 0,100, abaixo do critério de 0,40; controle_intraclasse.txt)
                 fica fora do teste: 14 sessões de ataque contra 15 de controle.
  câmera virtual app/results/sessoes_vcam/atq_*_B.csv e imp_*_B.csv (log do
                 sistema-alvo), mediana dos quadros únicos com rosto detectado,
                 como em agg_sessoes_vcam.py (regra principal do PROTOCOLO_VCAM.md).
                 As medianas são conferidas contra vcam_sessoes.csv.

O teste de Mann-Whitney e o d de Cohen não constam do protocolo registrado da
condição por câmera virtual (DESVIOS_PROTOCOLO_VCAM.md, item 2).

Uso:  .venv/bin/python app/separacao_sessoes_ao_vivo.py
Saída: app/results/separacao_ataque_controle.txt
"""
import os, csv, glob
from math import comb
import numpy as np
from scipy import stats

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(REPO, "app", "results")
SESS = os.path.join(RES, "sessoes")
SESS_VCAM = os.path.join(RES, "sessoes_vcam")
INVALIDAS_EMULADA = {"Steve_Waugh"}      # critério de validade (Seção 5.5.3 / 6.9)


# ------------------------------------------------------------------ medianas
def identidade(path, sufixo=""):
    """atq_12_Steve_Waugh.csv -> Steve_Waugh ; atq_01_Queen_Latifah_B.csv -> Queen_Latifah."""
    base = os.path.basename(path)[:-4]
    if sufixo and base.endswith(sufixo):
        base = base[:-len(sufixo)]
    return base.split("_", 2)[2]


def mediana_emulada(path, modo):
    s = [float(r["similarity"]) for r in csv.DictReader(open(path))
         if r.get("mode") == modo and r.get("similarity") not in (None, "")]
    return float(np.median(s))


def mediana_vcam(path):
    s = [float(r["similarity"]) for r in csv.DictReader(open(path))
         if r.get("duplicado") == "0" and r.get("detectado") == "1" and r.get("similarity")]
    return float(np.median(s))


# ------------------------------------------------------------------ estatísticas
def cohen_d(a, c):
    a, c = np.asarray(a, float), np.asarray(c, float)
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(c) - 1) * c.var(ddof=1)) / (len(a) + len(c) - 2))
    return float((a.mean() - c.mean()) / sp)


def separacao(nome, atq, ctl, P):
    """atq, ctl: {identidade: mediana}. Imprime e devolve o resumo."""
    a, c = np.array(list(atq.values())), np.array(list(ctl.values()))
    mw = stats.mannwhitneyu(a, c, alternative="greater", method="exact")
    completa = a.min() > c.max()
    P(f"\n### {nome}")
    P(f"sessões: ataque {len(a)} | controle {len(c)}")
    P(f"medianas do ataque:   média {a.mean():.3f} | dp {a.std(ddof=1):.3f} | mín {a.min():.3f} | máx {a.max():.3f}")
    P(f"medianas do controle: média {c.mean():.3f} | dp {c.std(ddof=1):.3f} | mín {c.min():.3f} | máx {c.max():.3f}")
    P(f"separação completa: {'sim' if completa else 'não'} "
      f"(menor ataque {a.min():.3f} x maior controle {c.max():.3f})")
    P(f"d de Cohen (dp combinado) = {cohen_d(a, c):.2f}")
    P(f"Mann-Whitney exato unilateral (ataque > controle): U = {mw.statistic:.0f} "
      f"(máximo {len(a) * len(c)}), p = {mw.pvalue:.2e}")
    if completa:
        P(f"  conferência: com separação completa, p = 1/C({len(a) + len(c)},{len(a)}) = "
          f"{1 / comb(len(a) + len(c), len(a)):.2e}")
    return dict(d=cohen_d(a, c), U=mw.statistic, p=mw.pvalue)


def main():
    out = []
    def P(s=""):
        print(s); out.append(s)

    P("=" * 78)
    P("SEPARAÇÃO ATAQUE x CONTROLE NO CENÁRIO AO VIVO (unidade = sessão)")
    P("=" * 78)

    # ---------- condição emulada
    atq_e = {identidade(p): mediana_emulada(p, "ATAQUE") for p in sorted(glob.glob(os.path.join(SESS, "atq_*.csv")))}
    ctl_e = {identidade(p): mediana_emulada(p, "PASSTHROUGH") for p in sorted(glob.glob(os.path.join(SESS, "imp_*.csv")))}
    excl = sorted(n for n in atq_e if n in INVALIDAS_EMULADA)
    validas = {n: m for n, m in atq_e.items() if n not in INVALIDAS_EMULADA}
    P(f"\nCondição emulada: {len(atq_e)} sessões de ataque, {len(ctl_e)} de controle; "
      f"fora do teste (inválida): {', '.join(excl) or 'nenhuma'}")
    separacao("Condição emulada (sessões de ataque válidas x controle)", validas, ctl_e, P)

    # ---------- condição por câmera virtual
    atq_v = {identidade(p, "_B"): mediana_vcam(p) for p in sorted(glob.glob(os.path.join(SESS_VCAM, "atq_*_B.csv")))}
    ctl_v = {identidade(p, "_B"): mediana_vcam(p) for p in sorted(glob.glob(os.path.join(SESS_VCAM, "imp_*_B.csv")))}
    ref = os.path.join(RES, "vcam_sessoes.csv")
    if os.path.exists(ref):
        pub = {r["sessao"]: float(r["mediana_canal"]) for r in csv.DictReader(open(ref))}
        meus = {os.path.basename(p)[:-6]: mediana_vcam(p)
                for p in glob.glob(os.path.join(SESS_VCAM, "*_B.csv"))}
        dif = max(abs(meus[k] - pub[k]) for k in meus if k in pub)
        P(f"\nCâmera virtual: medianas conferidas contra vcam_sessoes.csv "
          f"({sum(k in pub for k in meus)} sessões, maior diferença {dif:.1e})")
    separacao("Condição por câmera virtual (log do sistema-alvo)", atq_v, ctl_v, P)

    P("\nO teste de Mann-Whitney e o d de Cohen não constam do protocolo registrado da")
    P("condição por câmera virtual; foram aplicados da mesma forma que na condição emulada")
    P("(DESVIOS_PROTOCOLO_VCAM.md, item 2).")

    dest = os.path.join(RES, "separacao_ataque_controle.txt")
    open(dest, "w").write("\n".join(out) + "\n")
    print(f"\nsalvo: {dest}")


if __name__ == "__main__":
    main()
