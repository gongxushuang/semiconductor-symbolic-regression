# -*- coding: utf-8 -*-
"""第一条：外推。

A 空间外推（单数据集）
   只用数据的一部分拟合，预测没见过的空间区域。三种模型同台。
B 新工艺条件外推（族内）
   只用一部分 N 的数据拟合，预测从没见过的 N（含外推到训练范围之外的 N）。
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (BASE, load_grid, prof_u, fit_physics, fit_generic,
                    fit_blackbox, mape_z, smape_z, dex, dex_max)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
os.makedirs(OUT, exist_ok=True)


def evaluate(name, u_tr, lz_tr, u_te, lz_te, x_tr=None, x_te=None, sign=1,
             n_term_list=(3, 5), z_bg_fixed=None):
    """对三类模型算内样本/外样本误差"""
    rows = []
    # --- P 物理库 ---
    pf, pp = fit_physics(u_tr, lz_tr, sign=sign)
    # --- G 通用库 ---
    gf, gp = fit_generic(u_tr, lz_tr, n_terms=3)
    # --- B 黑箱 ---
    if x_tr is not None:
        bf, _ = fit_blackbox(np.column_stack([x_tr, u_tr]), lz_tr)
    else:
        bf, _ = fit_blackbox(u_tr, lz_tr)

    def add(tag, pred_tr, pred_te):
        rows.append(dict(
            case=name, model=tag,
            train_dex=dex(lz_tr, pred_tr), train_mape=mape_z(10 ** lz_tr, 10 ** pred_tr),
            test_dex=dex(lz_te, pred_te), test_dexmax=dex_max(lz_te, pred_te),
            test_mape=mape_z(10 ** lz_te, 10 ** pred_te),
            test_smape=smape_z(10 ** lz_te, 10 ** pred_te)))

    add('P 物理库', pf(u_tr), pf(u_te))
    if z_bg_fixed is not None:
        pf2, pp2 = fit_physics(u_tr, lz_tr, sign=sign, z_bg_fixed=z_bg_fixed)
        add('P+ 物理库(本底给定)', pf2(u_tr), pf2(u_te))
    add('G 通用库(3项)', gf(u_tr), gf(u_te))
    if 5 in n_term_list:
        gf5, gp5 = fit_generic(u_tr, lz_tr, n_terms=5)
        add('G 通用库(5项)', gf5(u_tr), gf5(u_te))
    if x_tr is not None:
        add('B 黑箱', bf(np.column_stack([x_tr, u_tr])),
            bf(np.column_stack([x_te, u_te])))
    else:
        add('B 黑箱', bf(u_tr), bf(u_te))
    return rows, dict(P=pp, G_terms=gp['terms'])


def part_a():
    print("=" * 78)
    print("A. 空间外推：训练区 / 测试区不重叠")
    print("=" * 78)
    cases = [
        ('DP_right1  平台区训练(y≤8) → 尾部外推', f'{BASE}/DP/DP_right1.csv',
         (1.0, 3.0), 8.0, 1, 1e10),
        ('DP_right1  含半边衰减(y≤14) → 尾部外推', f'{BASE}/DP/DP_right1.csv',
         (1.0, 3.0), 14.0, 1, 1e10),
        ('DN_left-1  平台区训练(y≥0) → 另一侧外推', f'{BASE}/DN/DN_left-1.csv',
         (1.0, 3.0), 0.0, -1, 4.4e13),
    ]
    allrows = []
    for label, path, xband, ysplit, sgn, zbg in cases:
        ux, uy, Z = load_grid(path)
        u, lz = prof_u(ux, uy, Z, xband)
        if sgn > 0:
            m_tr = np.isfinite(lz) & (u <= ysplit)
            m_te = np.isfinite(lz) & (u > ysplit)
        else:
            m_tr = np.isfinite(lz) & (u >= ysplit)
            m_te = np.isfinite(lz) & (u < ysplit)
        rows, info = evaluate(label, u[m_tr], lz[m_tr], u[m_te], lz[m_te], sign=sgn,
                              z_bg_fixed=zbg)
        p = info['P']
        print(f"\n{label}")
        print(f"  物理库参数: z_bg={p['z_bg']:.3g}  C={p['C']:.3g}  "
              f"u0={p['u0']:.3f}  L={p['L']:.3f}")
        print(f"  通用库选中: " + ", ".join(f"{n}({c:+.2f})" for n, c in info['G_terms']))
        print(f"  {'模型':<18}{'训练 dex':>10}{'测试 dex':>10}{'测试 max':>10}{'测试 sMAPE%':>12}")
        for r in rows:
            print(f"  {r['model']:<18}{r['train_dex']:>10.3f}{r['test_dex']:>10.3f}"
                  f"{r['test_dexmax']:>10.3f}{r['test_smape']:>12.1f}")
        allrows += rows
    return allrows


def part_b():
    print("\n" + "=" * 78)
    print("B. 新工艺条件外推：只用一部分 N 拟合，预测没见过的 N（DP 族 16 份数据）")
    print("=" * 78)
    import glob, re
    files = sorted([f for f in glob.glob(f'{BASE}/DP/*.csv')
                    if re.search(r'right-?\d', os.path.basename(f)) and '副本' not in f],
                   key=lambda f: float(re.search(r'right(-?\d+(?:\.\d+)?)',
                                                 os.path.basename(f)).group(1)))
    Ns, samples = [], {}
    for f in files:
        N = float(re.search(r'right(-?\d+(?:\.\d+)?)', os.path.basename(f)).group(1))
        ux, uy, Z = load_grid(f)
        u, lz = prof_u(ux, uy, Z, (1.0, 3.0))
        keep = np.isfinite(lz)
        samples[N] = (u[keep] - N, lz[keep])       # 坐标换成 u = y - N
        Ns.append(N)
    print("可用 N:", Ns)

    def stack(nlist):
        u = np.concatenate([samples[n][0] for n in nlist])
        z = np.concatenate([samples[n][1] for n in nlist])
        return u, z

    rows = []
    # 三种情形：内插（留出中间的 N）、外推（留出最大的 N）
    for tag, tr, te in [('留出内插 N=3,4', [n for n in Ns if n not in (3.0, 4.0)], [3.0, 4.0]),
                        ('留出外推 N=7', [n for n in Ns if n != 7.0], [7.0]),
                        ('留出外推 N=7,8', [n for n in Ns if n not in (7.0, 8.0)], [7.0, 8.0])]:
        u_tr, lz_tr = stack(tr)
        u_te, lz_te = stack(te)
        r, info = evaluate(tag, u_tr, lz_tr, u_te, lz_te)
        p = info['P']
        print(f"\n{tag}  （训练 {len(tr)} 份 / 测试 {len(te)} 份）")
        print(f"  物理库: z_bg={p['z_bg']:.3g}  C={p['C']:.3g}  u0={p['u0']:.3f}  L={p['L']:.3f}")
        print(f"  通用库: " + ", ".join(f"{n}({c:+.3f})" for n, c in info['G_terms']))
        print(f"  {'模型':<18}{'训练 dex':>10}{'测试 dex':>10}{'测试 max':>10}{'测试 sMAPE%':>12}")
        for x in r:
            print(f"  {x['model']:<18}{x['train_dex']:>10.3f}{x['test_dex']:>10.3f}"
                  f"{x['test_dexmax']:>10.3f}{x['test_smape']:>12.1f}")
        rows += r

    # 变体：不给平移律（用原始 (y, N) 作输入）
    print("\n变体：黑箱只拿到原始 (y, N)（不知道平移律），预测 N=7,8")
    tr = [n for n in Ns if n not in (7.0, 8.0)]
    te = [7.0, 8.0]
    y_tr = np.concatenate([samples[n][0] + n for n in tr])
    lz_tr = np.concatenate([samples[n][1] for n in tr])
    N_tr = np.concatenate([np.full(len(samples[n][0]), n) for n in tr])
    y_te = np.concatenate([samples[n][0] + n for n in te])
    lz_te = np.concatenate([samples[n][1] for n in te])
    N_te = np.concatenate([np.full(len(samples[n][0]), n) for n in te])
    bf, _ = fit_blackbox(np.column_stack([y_tr, N_tr]), lz_tr)
    pred = bf(np.column_stack([y_te, N_te]))
    print(f"  黑箱(原始 y,N)   训练 dex={dex(lz_tr, bf(np.column_stack([y_tr, N_tr]))):.3f}"
          f"  测试 dex={dex(lz_te, pred):.3f}  测试 MAPE={mape_z(10**lz_te, 10**pred):.1f}%")
    rows.append(dict(case='变体:黑箱无平移律 N=7,8', model='B 黑箱(原始 y,N)',
                     train_dex=dex(lz_tr, bf(np.column_stack([y_tr, N_tr]))),
                     train_mape=float('nan'), test_dex=dex(lz_te, pred),
                     test_dexmax=dex_max(lz_te, pred),
                     test_mape=mape_z(10**lz_te, 10**pred)))
    return rows


if __name__ == '__main__':
    rows = part_a() + part_b()
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'exp1_extrapolation.csv'), index=False,
              encoding='utf-8-sig')
    print("\n结果已存 out/exp1_extrapolation.csv")
