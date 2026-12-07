# -*- coding: utf-8 -*-
"""把三问实验的结果画成图（供报告使用）"""
import os, sys, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BASE, load_grid, prof_u, prof_x

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')
FP = fm.FontProperties(fname='/System/Library/Fonts/Supplemental/Songti.ttc')
plt.rcParams['axes.unicode_minus'] = False


def fig1():
    """外推误差 vs 训练区大小"""
    df = pd.read_csv(os.path.join(OUT, 'exp1a_extrapolation_sweep.csv'))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    order = ['P 物理库', 'P+ 物理库(本底给定)', 'G 通用库(3项)', 'G 通用库(5项)',
             'B 黑箱']
    style = {'P 物理库': ('#888888', 'o', '--'),
             'P+ 物理库(本底给定)': ('#c0392b', 's', '-'),
             'G 通用库(3项)': ('#2980b9', '^', ':'),
             'G 通用库(5项)': ('#27ae60', 'v', '-.'),
             'B 黑箱': ('#8e44ad', 'D', '-')}
    for ax, case in zip(axes, df.case.unique()):
        sub = df[df.case == case]
        for m in order:
            s = sub[sub.model == m].sort_values('split')
            if s.empty:
                continue
            c, mk, ls = style[m]
            ax.plot(s.split, s.test_dex, marker=mk, ls=ls, color=c, label=m,
                    markersize=5, linewidth=1.6)
        ax.set_title(case, fontproperties=FP, fontsize=11)
        ax.set_xlabel('训练区边界（y，μm）', fontproperties=FP, fontsize=10)
        ax.set_ylabel('测试区平均 |Δlog₁₀z|（dex）', fontproperties=FP, fontsize=10)
        ax.grid(alpha=0.25)
        ax.set_yscale('log')
        for lab in ax.get_xticklabels() + ax.get_yticklabels():
            lab.set_fontproperties(FP)
    axes[0].legend(prop=FP, fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, 'fig1_extrapolation.png'), dpi=170)
    plt.close()


def fig2():
    """L 的不变性"""
    df = pd.read_csv(os.path.join(OUT, 'exp2_invariance.csv'))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, fam in zip(axes, ['DP', 'DN']):
        s = df[df.family == fam].sort_values('N')
        ax.plot(s.N, s.L_free, 'o-', color='#2980b9', label='本底自由拟合')
        ax.plot(s.N, s.L_meas, 's-', color='#c0392b', label='本底用远场实测值')
        ax.axhline(s.L_free.mean(), color='#2980b9', ls=':', lw=1)
        ax.set_title(f'{fam} 族：逐份数据独立拟合的扩散尺度 L',
                     fontproperties=FP, fontsize=11)
        ax.set_xlabel('工艺参数 N（μm）', fontproperties=FP, fontsize=10)
        ax.set_ylabel('L（μm）', fontproperties=FP, fontsize=10)
        ax.grid(alpha=0.25)
        for lab in ax.get_xticklabels() + ax.get_yticklabels():
            lab.set_fontproperties(FP)
    axes[0].legend(prop=FP, fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, 'fig2_invariance.png'), dpi=170)
    plt.close()


def fig3():
    """四族的边缘宽度对比 + 各向异性"""
    DF = pd.read_csv(os.path.join(OUT, 'exp3_isotropy.csv'))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4),
                             gridspec_kw={'width_ratios': [1.35, 1]})
    # 左：剖面形状对比（横轴换成"距边缘的距离"，用各自远场做基线）
    ax = axes[0]
    picks = [('DP_right1', f'{BASE}/DP/DP_right1.csv', 'y', (1.0, 3.0), '#c0392b'),
             ('DN_left-1', f'{BASE}/DN/DN_left-1.csv', 'y', (1.0, 3.0), '#e67e22'),
             ('PXP_left-2_right2.0', f'{BASE}/PXP/PXP_left-2_right2.0.csv', 'y',
              (1.4, 1.9), '#2980b9'),
             ('PXB_left-2_right2.0', f'{BASE}/PXB/PXB_left-2_right2.0.csv', 'y',
              (2.0, 2.8), '#27ae60')]
    for name, path, _, xb, c in picks:
        ux, uy, Z = load_grid(path)
        u, lz = prof_u(ux, uy, Z, xb)
        lz = lz - np.nanmax(lz)
        ax.plot(u, lz, color=c, lw=1.8, label=name)
    ax.set_ylim(-5.5, 0.6)
    ax.set_xlim(-12, 22)
    ax.set_yticks([0, -1, -2, -3, -4, -5])
    ax.set_yticklabels(['0', '−1', '−2', '−3', '−4', '−5'])
    ax.set_xlabel('y（μm）', fontproperties=FP, fontsize=10)
    ax.set_ylabel('相对平台的 log₁₀(z/z_平台)', fontproperties=FP, fontsize=10)
    ax.set_title('四族剖面：同样的「掉 4 个数量级」，宽度差一个数量级',
                 fontproperties=FP, fontsize=11)
    ax.grid(alpha=0.25)
    ax.legend(prop=FP, fontsize=9)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontproperties(FP)
    # 右：柱状图
    ax = axes[1]
    labs, vals = [], []
    for fam, key in [('DP', 'DP'), ('DN', 'DN')]:
        v = DF[(DF.family == fam) & (DF.dir == 'y')].width2dec
        labs.append(f'{fam} 纵向'); vals.append(v.median())
    for fam in ['PXB', 'PXP']:
        for d, tag in [('y4', '纵向'), ('x4', '横向')]:
            v = DF[(DF.family == fam) & (DF.dir == d)].width2dec
            labs.append(f'{fam} {tag}'); vals.append(v.median())
    colors = ['#c0392b', '#e67e22', '#27ae60', '#2ecc71', '#2980b9', '#5dade2']
    ax.bar(range(len(labs)), vals, color=colors)
    ax.set_xticks(range(len(labs)))
    ax.set_xticklabels(labs, fontproperties=FP, fontsize=9, rotation=20)
    ax.set_ylabel('掉 4 个数量级所需距离（μm）', fontproperties=FP, fontsize=10)
    ax.set_title('边缘宽度：半平面族 vs 窗口族', fontproperties=FP, fontsize=11)
    for i, v in enumerate(vals):
        if np.isfinite(v):
            ax.text(i, v, f'{v:.1f}', ha='center', va='bottom',
                    fontproperties=FP, fontsize=9)
    ax.grid(alpha=0.25, axis='y')
    for lab in ax.get_yticklabels():
        lab.set_fontproperties(FP)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, 'fig3_edges.png'), dpi=170)
    plt.close()


if __name__ == '__main__':
    fig1(); fig2(); fig3()
    print("图已存 out/")
