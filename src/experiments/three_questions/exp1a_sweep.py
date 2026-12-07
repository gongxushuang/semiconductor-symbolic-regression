# -*- coding: utf-8 -*-
"""第一条（A）：空间外推扫描。

把训练区从"只含平台"逐步扩大到"含大部分衰减段"，看四种模型的外推误差怎么变。
测试区固定为训练区之外的剩余部分。
"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (BASE, load_grid, prof_u, fit_physics, fit_generic,
                    fit_blackbox, mape_z, smape_z, dex, dex_max)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
os.makedirs(OUT, exist_ok=True)


def run_case(label, path, xband, splits, sign, z_bg, dopeside_high):
    ux, uy, Z = load_grid(path)
    u, lz = prof_u(ux, uy, Z, xband)
    ok = np.isfinite(lz)
    u, lz = u[ok], lz[ok]
    rows = []
    for sp in splits:
        if dopeside_high:
            m_tr, m_te = u >= sp, u < sp
        else:
            m_tr, m_te = u <= sp, u > sp
        if m_tr.sum() < 40 or m_te.sum() < 40:
            continue
        u_tr, lz_tr, u_te, lz_te = u[m_tr], lz[m_tr], u[m_te], lz[m_te]

        models, pinfo = {}, {}
        models['P 物理库'], pinfo['P'] = fit_physics(u_tr, lz_tr, sign=sign)
        models['P+ 物理库(本底给定)'], pinfo['P+'] = fit_physics(
            u_tr, lz_tr, sign=sign, z_bg_fixed=z_bg)
        models['G 通用库(3项)'] = fit_generic(u_tr, lz_tr, n_terms=3)[0]
        models['G 通用库(5项)'] = fit_generic(u_tr, lz_tr, n_terms=5)[0]
        models['B 黑箱'] = fit_blackbox(u_tr, lz_tr)[0]

        for name, f in models.items():
            key = name.split()[0].rstrip('+')
            rows.append(dict(
                case=label, split=sp,
                train_frac=round(float(m_tr.sum()) / len(u), 3),
                model=name,
                train_dex=dex(lz_tr, f(u_tr)),
                test_dex=dex(lz_te, f(u_te)),
                test_dexmax=dex_max(lz_te, f(u_te)),
                test_smape=smape_z(10 ** lz_te, 10 ** f(u_te)),
                fit_z_bg=(pinfo[key]['z_bg'] if key in pinfo else float('nan')),
                fit_L=(pinfo[key]['L'] if key in pinfo else float('nan'))))
    return rows


CASES = [
    ('DP_right1 (掺杂在 -y 侧)', f'{BASE}/DP/DP_right1.csv', (1.0, 3.0),
     [-6, -2, 2, 4, 6, 8, 10, 12, 14, 16, 18], +1, 1e10, False),
    ('DN_left-1 (掺杂在 +y 侧)', f'{BASE}/DN/DN_left-1.csv', (1.0, 3.0),
     [22, 18, 14, 10, 6, 2, 0, -2, -4], -1, 4.4e13, True),
]

if __name__ == '__main__':
    allrows = []
    for label, path, xband, splits, sign, zbg, hi in CASES:
        rows = run_case(label, path, xband, splits, sign, zbg, hi)
        allrows += rows
        df = pd.DataFrame(rows)
        print("=" * 84)
        print(label)
        print(f"{'训练区':>10} | " + " | ".join(f"{m:>16}" for m in
              ['P 物理库', 'P+ 本底给定', 'G 3项', 'G 5项', 'B 黑箱']))
        for sp in splits:
            sub = df[df.split == sp]
            if sub.empty:
                continue
            vals = [sub[sub.model == m]['test_dex'].values[0] if len(
                sub[sub.model == m]) else np.nan for m in
                ['P 物理库', 'P+ 物理库(本底给定)', 'G 通用库(3项)',
                 'G 通用库(5项)', 'B 黑箱']]
            print(f"{sp:>10} | " + " | ".join(f"{v:>16.3f}" for v in vals))
        print("（表内数字＝测试区的平均 |Δlog10 z|，单位 dex；越小越好）")
    df = pd.DataFrame(allrows)
    df.to_csv(os.path.join(OUT, 'exp1a_extrapolation_sweep.csv'), index=False,
              encoding='utf-8-sig')
    print("\n结果已存 out/exp1a_extrapolation_sweep.csv")
