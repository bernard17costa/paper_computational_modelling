"""
Acuracia de grupos de participantes reais: todas as combinacoes possiveis
de 1, 3, 5, ..., 27 participantes (C(27, r) grupos para cada tamanho r).

Para cada grupo e cada tentativa, o grupo acerta quando a maioria dos seus
membros acertou. A acuracia do grupo e a proporcao de tentativas em que isso
ocorreu.

Saidas
  acuracia_resumo.csv        media, DP, IC 95%, minimo, maximo e percentis por tamanho

Desvio padrao (DP): variacao da acuracia entre os grupos de mesmo tamanho.
Intervalo de confianca de 95% da media: media +- 1,96 x DP / raiz(n_grupos).
  acuracia_distribuicao.csv  quantos grupos tiveram cada valor de acuracia
  acuracia_dp.png/.pdf       media +- DP por tamanho de grupo
  acuracia_ic95.png/.pdf     media +- IC 95% por tamanho de grupo
  individuos_violino.png/.pdf  acuracia dos 27 participantes (violino + pontos)
  individuos_boxplot.png/.pdf  acuracia dos 27 participantes (boxplot + pontos)

Uso: python3 acuracia_grupos.py
"""
import csv
import math
import time
from itertools import combinations, islice

import numpy as np
import matplotlib.pyplot as plt

# acuracia
aind1 = [1,1,1,1,1,1,1,1,1,1,-1,-1,-1,1,-1,-1,1,1,1,1,1,-1,-1,1,-1,1,1,-1,1,1,1,1,-1,1,1,1,-1,-1,-1,-1,-1,1,-1,1,1,1,1,-1,1,-1,-1,1,1,1,1,1,-1,1,1,-1,-1,-1,-1,-1,1,1,1,-1,-1,1,-1,-1,-1,1,1,1,1,-1,1,-1,-1,-1,1,1,1,-1,-1,1,1,1,-1,1,-1,-1,1,-1,-1,-1,1,-1]
aind2 = [1,-1,1,-1,-1,1,1,-1,-1,-1,-1,-1,-1,1,1,-1,1,1,-1,1,-1,-1,-1,-1,1,-1,-1,1,1,-1,-1,-1,1,1,1,1,1,1,1,1,-1,-1,-1,1,-1,1,-1,1,1,-1,-1,-1,-1,1,-1,-1,1,-1,1,1,1,1,1,1,-1,-1,-1,-1,1,1,-1,1,-1,-1,1,-1,1,1,-1,-1,-1,-1,-1,-1,1,1,1,1,-1,-1,-1,-1,-1,1,-1,1,1,-1,-1,1]
aind3 = [-1,-1,-1,-1,-1,-1,-1,-1,-1,1,-1,-1,1,1,-1,1,1,1,1,-1,-1,1,1,1,1,-1,1,-1,1,-1,-1,-1,-1,-1,1,-1,-1,1,1,-1,1,1,1,-1,1,1,-1,-1,-1,1,1,-1,-1,1,-1,1,1,1,-1,1,1,1,1,-1,-1,1,-1,-1,-1,-1,-1,1,-1,-1,1,1,-1,1,-1,1,1,-1,1,1,1,1,1,1,-1,1,1,1,1,1,-1,1,1,-1,1,1]
aind4 = [1,-1,1,1,1,1,1,1,1,1,-1,1,-1,1,-1,-1,-1,1,1,1,-1,1,1,-1,-1,-1,-1,1,-1,-1,1,1,-1,1,-1,1,1,1,1,1,1,1,-1,1,-1,1,1,1,1,1,1,-1,1,-1,1,1,-1,-1,1,1,-1,-1,-1,-1,1,-1,-1,-1,-1,-1,1,-1,1,-1,-1,1,1,1,1,-1,-1,-1,-1,1,1,1,-1,1,-1,1,1,1,-1,-1,1,-1,-1,1,-1,-1]
aind5 = [-1,-1,-1,1,-1,-1,-1,-1,1,-1,-1,-1,1,-1,-1,-1,1,1,1,1,1,-1,1,1,1,-1,1,-1,-1,1,1,-1,1,1,1,-1,-1,1,-1,1,1,-1,-1,1,-1,-1,1,-1,-1,-1,-1,1,1,1,1,1,-1,1,1,-1,1,1,-1,-1,-1,1,-1,-1,-1,-1,-1,-1,1,-1,-1,1,-1,1,-1,-1,-1,-1,1,-1,-1,1,-1,1,-1,1,1,1,1,1,-1,-1,-1,1,1,-1]
aind6 = [1,-1,-1,-1,-1,-1,1,1,1,1,-1,1,1,-1,1,-1,-1,-1,-1,1,-1,1,1,-1,1,1,-1,-1,-1,1,1,1,-1,-1,1,1,-1,1,1,1,-1,1,-1,1,-1,-1,-1,1,-1,-1,1,-1,-1,-1,1,1,-1,1,1,-1,1,-1,1,-1,-1,-1,1,1,-1,-1,1,1,-1,-1,1,-1,1,-1,1,1,-1,-1,-1,-1,-1,1,-1,-1,-1,-1,1,-1,1,-1,1,1,1,1,1,1]
aind7 = [-1,-1,1,1,1,1,1,-1,1,-1,-1,1,-1,-1,1,-1,1,1,1,1,1,-1,-1,1,1,-1,1,1,1,-1,-1,-1,-1,-1,1,1,-1,-1,1,-1,-1,-1,1,1,-1,1,1,1,1,-1,-1,-1,-1,1,-1,1,1,-1,1,1,1,1,-1,-1,-1,-1,-1,-1,-1,-1,1,1,1,1,-1,-1,1,1,1,1,1,-1,1,1,-1,1,1,1,-1,1,1,-1,1,1,1,1,-1,1,1,-1]
aind8 = [1,1,-1,-1,-1,-1,-1,1,-1,1,-1,1,1,-1,-1,1,-1,1,1,1,1,-1,1,-1,-1,-1,1,1,1,-1,1,1,-1,1,-1,-1,-1,-1,-1,-1,-1,-1,1,1,1,1,-1,1,1,-1,1,-1,-1,-1,1,1,1,1,1,-1,1,-1,-1,1,1,1,1,-1,-1,-1,1,-1,1,1,-1,1,-1,-1,1,1,-1,-1,1,1,1,-1,-1,-1,1,1,1,-1,-1,1,1,1,1,-1,-1,1]
aind9 = [-1,1,1,-1,-1,1,1,-1,1,1,1,1,-1,1,1,-1,1,1,1,1,-1,1,1,1,1,1,-1,1,-1,1,-1,-1,-1,1,-1,1,-1,-1,1,-1,1,-1,-1,1,1,-1,1,1,-1,-1,-1,-1,1,1,-1,-1,1,-1,1,-1,1,1,1,-1,-1,-1,1,1,1,1,-1,-1,1,-1,1,1,1,1,1,1,1,1,1,1,-1,-1,1,-1,-1,-1,1,1,-1,-1,1,1,1,1,-1,1]
aind10 = [-1,1,-1,1,-1,1,-1,1,-1,1,-1,1,1,1,-1,1,-1,1,1,1,-1,1,-1,-1,1,-1,1,1,-1,1,-1,1,-1,1,1,1,-1,-1,-1,-1,1,1,-1,1,-1,1,-1,1,1,1,-1,1,-1,1,1,1,-1,-1,1,1,1,1,-1,1,1,-1,1,1,-1,-1,1,1,-1,1,1,1,1,1,-1,-1,-1,1,1,1,-1,1,-1,1,1,1,1,1,1,1,1,1,1,1,-1,1]
aind11 = [-1,1,-1,1,-1,1,1,1,1,1,-1,1,1,1,-1,1,1,1,1,1,1,-1,1,1,-1,1,1,1,-1,-1,-1,1,1,-1,-1,-1,1,1,-1,1,-1,1,-1,1,1,-1,1,1,1,1,-1,-1,1,-1,-1,1,1,1,-1,1,-1,-1,-1,1,1,1,-1,-1,-1,1,1,1,-1,-1,1,-1,-1,-1,-1,-1,-1,1,-1,1,-1,-1,-1,1,1,1,1,1,-1,1,1,-1,-1,-1,1,-1]
aind12 = [1,-1,1,-1,1,1,1,-1,1,1,-1,-1,-1,-1,-1,-1,-1,1,-1,1,1,1,-1,-1,1,1,-1,-1,-1,1,1,-1,-1,-1,-1,1,-1,-1,-1,1,1,1,-1,-1,1,1,-1,-1,-1,1,1,1,1,1,1,1,-1,1,-1,-1,-1,-1,-1,-1,-1,1,-1,-1,-1,1,1,1,1,1,1,-1,1,1,1,1,-1,1,1,1,1,-1,-1,1,-1,1,-1,1,-1,1,1,-1,1,-1,1,-1]
aind13 = [1,-1,-1,1,1,-1,-1,-1,-1,-1,1,1,-1,-1,1,-1,1,1,1,1,1,1,-1,-1,1,-1,1,-1,-1,-1,-1,-1,1,-1,1,1,1,1,-1,1,-1,1,1,1,-1,-1,-1,-1,1,-1,1,-1,-1,1,1,1,1,1,1,1,-1,1,-1,-1,-1,1,1,1,1,1,1,-1,-1,-1,1,1,-1,-1,1,-1,-1,1,1,-1,-1,1,1,-1,1,1,1,-1,-1,-1,1,-1,1,1,1,1]
aind14 = [-1,-1,-1,-1,1,-1,-1,-1,-1,-1,-1,-1,1,1,1,1,1,-1,-1,1,1,1,-1,1,1,-1,1,1,1,-1,1,-1,1,1,-1,-1,1,1,-1,-1,1,-1,-1,1,1,1,1,-1,-1,-1,1,1,1,1,1,-1,1,1,-1,1,1,1,1,1,1,-1,-1,1,-1,1,-1,-1,1,-1,-1,-1,1,-1,1,-1,-1,-1,1,1,1,1,1,-1,-1,1,-1,-1,1,-1,1,1,1,1,1,-1]
aind15 = [1,1,-1,-1,1,-1,-1,1,1,-1,1,1,-1,-1,1,1,1,-1,-1,-1,1,1,1,1,-1,1,1,1,-1,1,-1,1,-1,-1,1,1,1,1,1,-1,1,-1,-1,1,-1,1,1,1,-1,1,-1,-1,-1,1,1,-1,-1,1,1,-1,-1,-1,-1,-1,-1,-1,1,1,1,-1,1,1,-1,-1,1,-1,1,-1,1,1,1,1,1,-1,1,1,1,1,1,-1,1,-1,1,1,-1,-1,1,1,1,1]
aind16 = [1,-1,1,-1,1,1,-1,1,-1,-1,-1,1,-1,1,1,1,-1,-1,-1,-1,-1,1,1,1,1,-1,-1,-1,-1,1,1,-1,-1,-1,-1,1,-1,1,-1,-1,1,1,1,-1,1,1,-1,1,1,1,-1,-1,1,-1,-1,1,-1,-1,-1,-1,1,1,1,-1,-1,1,-1,-1,-1,1,-1,1,1,-1,1,1,1,-1,1,-1,-1,-1,1,1,-1,-1,1,1,1,-1,-1,1,-1,1,1,-1,1,1,1,1]
aind17 = [1,1,1,-1,-1,1,-1,1,1,-1,1,1,1,1,1,1,-1,1,-1,1,1,1,-1,1,1,1,1,1,1,1,1,1,-1,-1,1,1,1,1,-1,-1,-1,1,-1,-1,-1,1,1,-1,1,1,-1,1,-1,-1,-1,1,1,-1,1,-1,1,-1,1,1,1,1,-1,-1,-1,1,1,1,1,-1,-1,1,1,1,1,-1,-1,1,1,-1,-1,1,-1,-1,-1,1,-1,-1,-1,1,1,1,-1,1,1,1]
aind18 = [-1,-1,1,-1,1,1,1,-1,1,-1,1,-1,-1,-1,-1,1,1,-1,1,-1,1,-1,-1,-1,-1,1,-1,1,1,1,-1,-1,-1,-1,-1,1,-1,-1,1,-1,-1,1,1,-1,1,-1,1,1,1,1,1,-1,-1,1,1,1,-1,1,1,1,-1,-1,-1,-1,1,1,1,-1,1,1,-1,-1,-1,-1,1,-1,-1,1,1,-1,1,-1,1,1,1,1,1,-1,-1,-1,1,1,1,1,-1,1,1,1,1,-1]
aind19 = [-1,-1,-1,-1,1,-1,1,1,1,1,-1,1,1,-1,-1,-1,-1,1,1,1,1,1,1,1,-1,-1,1,1,1,1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,1,1,1,-1,-1,1,1,-1,1,1,-1,-1,1,1,-1,-1,1,1,1,1,-1,1,1,-1,-1,-1,1,-1,-1,1,-1,1,-1,-1,-1,-1,-1,1,1,-1,-1,1,-1,-1,-1,-1,1,1,1,-1,1,-1,1,1,1,1,1,1,-1,1]
aind20 = [1,-1,1,1,1,1,1,-1,1,-1,-1,-1,-1,1,1,1,1,1,1,1,1,1,-1,-1,1,-1,-1,1,-1,1,1,1,1,1,1,1,1,1,-1,1,-1,-1,1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,1,1,1,1,1,-1,1,-1,-1,1,1,1,1,-1,1,-1,-1,1,1,-1,-1,1,-1,1,-1,-1,-1,1,-1,1,-1,1,1,-1,-1,1,1,-1,-1,1,1,1,1,1,1,-1]
aind21 = [-1,-1,-1,-1,1,-1,-1,-1,-1,1,1,-1,1,-1,1,1,1,1,-1,-1,-1,-1,-1,-1,1,-1,1,1,-1,1,-1,1,1,1,1,1,-1,1,1,1,-1,1,1,-1,1,-1,1,1,-1,1,1,1,-1,-1,-1,-1,-1,1,1,1,-1,1,1,-1,1,1,-1,1,1,-1,1,-1,1,-1,-1,1,-1,1,-1,-1,1,1,1,1,1,-1,1,-1,1,1,1,-1,1,1,-1,1,1,1,1,1]
aind22 = [-1,1,1,-1,1,1,-1,-1,-1,-1,1,1,-1,-1,1,1,1,-1,1,-1,1,-1,-1,-1,-1,1,1,1,1,1,-1,1,-1,-1,1,-1,-1,1,1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,1,1,-1,1,-1,-1,-1,1,-1,1,1,1,1,-1,1,1,1,-1,-1,-1,-1,1,1,-1,-1,1,-1,-1,-1,-1,1,1,1,-1,1,-1,-1,1,-1,-1,-1,1,1,-1,-1,-1,-1,-1,-1]
aind23 = [1,-1,1,1,-1,1,1,1,1,-1,-1,1,-1,-1,-1,1,-1,1,-1,-1,-1,-1,1,-1,1,1,-1,-1,-1,-1,1,1,-1,1,-1,-1,1,-1,-1,-1,-1,-1,1,-1,-1,1,-1,-1,1,1,1,1,1,-1,1,1,1,-1,-1,1,-1,1,-1,1,-1,1,1,1,1,-1,-1,1,1,1,1,1,1,1,-1,1,1,1,-1,-1,1,1,-1,1,-1,-1,-1,1,-1,1,-1,1,1,1,1,1]
aind24 = [-1,-1,-1,-1,-1,1,-1,-1,-1,-1,1,1,1,-1,-1,1,-1,1,-1,-1,-1,-1,-1,-1,-1,1,1,-1,1,1,-1,1,1,1,1,1,-1,1,1,1,1,-1,-1,-1,-1,1,1,1,1,1,-1,-1,-1,-1,1,-1,1,-1,1,1,1,-1,-1,-1,1,1,-1,1,-1,-1,1,-1,-1,1,-1,-1,1,-1,1,1,1,-1,-1,1,-1,1,1,1,1,-1,1,-1,1,-1,-1,1,-1,1,-1,1]
aind25 = [1,1,1,1,1,1,1,1,1,1,1,1,-1,1,1,1,1,1,1,1,-1,1,1,-1,-1,1,-1,-1,-1,1,-1,1,1,-1,1,-1,-1,1,-1,-1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,-1,1,1,1,1,-1,1,-1,1,-1,-1,-1,1,1,1,1,1,1,1,-1,-1,-1,-1,-1,-1,1,-1,1,-1,-1,-1,-1,1,-1,1,1,1,1,1,-1,-1,1,-1,1,-1]
aind26 = [-1,1,1,-1,-1,-1,-1,1,-1,-1,1,1,-1,1,-1,1,1,-1,1,1,1,-1,1,1,1,-1,1,-1,-1,1,-1,1,1,1,1,1,1,-1,-1,-1,1,-1,1,1,-1,1,-1,1,-1,1,1,-1,-1,1,-1,1,-1,-1,-1,-1,1,1,-1,-1,1,-1,1,1,1,1,1,-1,1,-1,1,1,-1,1,-1,-1,-1,1,-1,1,-1,-1,-1,-1,-1,-1,-1,1,1,-1,-1,-1,1,1,-1,-1]
aind27 = [-1,1,-1,-1,1,1,-1,1,-1,-1,1,1,1,-1,1,1,1,-1,1,1,-1,1,1,1,-1,1,-1,-1,-1,1,1,-1,1,1,1,1,1,-1,-1,1,1,1,-1,1,1,1,1,1,1,-1,1,1,1,1,-1,1,-1,-1,-1,1,1,1,1,1,1,-1,-1,-1,1,-1,-1,-1,-1,1,1,-1,1,1,1,-1,1,1,-1,-1,-1,-1,1,-1,1,1,-1,1,-1,1,-1,-1,1,1,-1,1]

BLOCO = 50_000   # grupos processados de cada vez


def main():
    acertos = (np.array([globals()[f'aind{i}'] for i in range(1, 28)]) == 1).astype(np.uint8)
    n, n_trials = acertos.shape
    resumo, distribuicao = [], []
    inicio = time.time()

    for r in range(1, n + 1, 2):
        contagem = np.zeros(n_trials + 1, dtype=np.int64)   # grupos com k acertos
        grupos = combinations(range(n), r)
        while True:
            bloco = np.array(list(islice(grupos, BLOCO)), dtype=np.int64)
            if len(bloco) == 0:
                break
            n_certos = acertos[bloco].sum(axis=1)            # membros que acertaram, por tentativa
            k = (n_certos > r / 2).sum(axis=1)               # tentativas em que a maioria acertou
            contagem += np.bincount(k, minlength=n_trials + 1)

        valores = np.arange(n_trials + 1) / n_trials
        total = contagem.sum()
        media = (valores * contagem).sum() / total
        dp = math.sqrt(((valores - media) ** 2 * contagem).sum() / (total - 1)) if total > 1 else 0.0
        ic95 = 1.96 * dp / math.sqrt(total)                  # intervalo de confianca de 95% da media
        acumulado = np.cumsum(contagem) / total
        resumo.append({'tamanho_grupo': r, 'n_grupos': int(total), 'acuracia_media': media,
                       'acuracia_dp': dp,
                       'ic95': ic95,
                       'ic95_inferior': media - ic95,
                       'ic95_superior': media + ic95,
                       'acuracia_min': valores[contagem > 0].min(),
                       'acuracia_max': valores[contagem > 0].max(),
                       'percentil_2_5': valores[np.searchsorted(acumulado, 0.025)],
                       'percentil_97_5': valores[np.searchsorted(acumulado, 0.975)]})
        for k in np.nonzero(contagem)[0]:
            distribuicao.append({'tamanho_grupo': r, 'acuracia': valores[k], 'n_grupos': int(contagem[k])})
        print(f'N = {r:2d}: {total:>10,} grupos, acuracia media {media:.3f}, '
              f'DP {dp:.3f}, IC95% [{media - ic95:.4f}; {media + ic95:.4f}] '
              f'({time.time() - inicio:.0f} s)')

    for arquivo, linhas in (('acuracia_resumo.csv', resumo), ('acuracia_distribuicao.csv', distribuicao)):
        with open(arquivo, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
            w.writeheader()
            w.writerows(linhas)
    grafico_grupos(resumo, 'acuracia_dp', 'Média ± desvio padrão', 'acuracia_dp')
    grafico_grupos(resumo, 'ic95', 'Média ± intervalo de confiança de 95%', 'acuracia_ic95')
    individuais = acertos.mean(axis=1)                        # acuracia de cada participante
    grafico_individuos(individuais, 'violino', 'individuos_violino')
    grafico_individuos(individuais, 'boxplot', 'individuos_boxplot')
    print('Salvo: acuracia_resumo.csv, acuracia_distribuicao.csv e os graficos '
          '(acuracia_dp, acuracia_ic95, individuos_violino, individuos_boxplot)')


# ---------------- graficos ----------------
AZUL, TINTA, TINTA2, GRADE = '#257de0', '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': TINTA2,
                     'xtick.color': TINTA2, 'ytick.color': TINTA2})


def _eixos(ax):
    ax.grid(axis='y', color=GRADE, lw=0.8)
    ax.set_axisbelow(True)
    for lado in ('top', 'right'):
        ax.spines[lado].set_visible(False)


def _salvar(fig, nome):
    fig.tight_layout()
    fig.savefig(nome + '.png', dpi=300)
    fig.savefig(nome + '.pdf')
    plt.close(fig)


def grafico_grupos(resumo, erro, rotulo, nome):
    n = [r['tamanho_grupo'] for r in resumo]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(n, [r['acuracia_media'] for r in resumo], yerr=[r[erro] for r in resumo],
                fmt='o', ms=5, color=AZUL, ecolor=AZUL, elinewidth=1, capsize=3,
                mec='white', mew=1)
    ax.set_xlabel('Tamanho do grupo (N)')
    ax.set_ylabel('Acurácia do grupo')
    ax.set_xlim(0, max(n) + 1)
    ax.set_title(rotulo, loc='left', fontsize=10, color=TINTA2)
    _eixos(ax)
    _salvar(fig, nome)


def _pontos(ax, valores, x=1.0, largura=0.08):
    rng = np.random.default_rng(0)
    xs = x + rng.uniform(-largura, largura, len(valores))
    ax.scatter(xs, valores, s=22, color=AZUL, edgecolor='white', linewidth=0.8, zorder=3)


def grafico_individuos(acuracias, tipo, nome):
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    if tipo == 'violino':
        partes = ax.violinplot(acuracias, positions=[1], widths=0.6, showextrema=False)
        for corpo in partes['bodies']:
            corpo.set_facecolor('#d6e6f9')
            corpo.set_edgecolor(AZUL)
            corpo.set_alpha(1)
        ax.hlines(np.median(acuracias), 0.85, 1.15, color=TINTA, lw=1.5, zorder=2)
    else:
        ax.boxplot(acuracias, positions=[1], widths=0.4, showfliers=False,
                   medianprops={'color': TINTA, 'lw': 1.5},
                   boxprops={'color': TINTA2}, whiskerprops={'color': TINTA2},
                   capprops={'color': TINTA2})
    _pontos(ax, acuracias)
    ax.axhline(0.5, color=TINTA2, lw=1, ls=':', zorder=1)
    ax.text(1.78, 0.5, 'Acaso (0,5)', ha='right', va='bottom', color=TINTA2, fontsize=8)
    ax.set_xlim(0.45, 1.8)
    ax.set_xticks([1])
    ax.set_xticklabels([f'Participantes (n = {len(acuracias)})'])
    ax.set_ylabel('Acurácia individual')
    _eixos(ax)
    _salvar(fig, nome)


if __name__ == '__main__':
    main()
