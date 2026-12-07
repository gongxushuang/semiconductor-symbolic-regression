# -*- coding: utf-8 -*-
"""第二条：不变性。

对每一份数据【各自独立】拟合 z = z_bg + C·erfc(sign·(y-y0)/L)，
然后看拟合出来的量是否跨数据保持不变：
  · L（扩散尺度）是否恒定 —— 这是模型的核心不变量
  · y0 - N 是否恒定（即族内参数是不是纯几何平移）
  · C（峰值附加浓度）是否恒定
同时对比"本底自由"与"本底给定"两种拟合方式的稳定性。
"""
import os, sys, glob, re
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BASE, load_grid, prof_u, fit_physics, dex

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
os.makedirs(OUT, exist_ok=True)

FAMILIES = [
    ('DP', f'{BASE}/DP', r'right(-?\d+(?:\.\d+)?)', r'right', +1, 1e10),
    ('DN', f'{BASE}/DN', r'left(-?\d+(?:\.\d+)?)', r'left', -1, 4.4e13),
]


def one(fam, path, param, sign, zbg):
    ux, uy, Z = load_grid(path)
    z_meas = float(np.nanpercentile(Z, 1))        # 远场实测量（本底的独立估计）
    u, lz = prof_u(ux, uy, Z, (1.0, 3.0))
    ok = np.isfinite(lz)
    u, lz = u[ok], lz[ok]
    out = dict(family=fam, file=os.path.basename(path), N=param)
    _, p_free = fit_physics(u, lz, sign=sign)
    _, p_fix = fit_physics(u, lz, sign=sign, z_bg_fixed=zbg)
    _, p_meas = fit_physics(u, lz, sign=sign, z_bg_fixed=max(z_meas, 1.0))
    f_free, _ = fit_physics(u, lz, sign=sign)
    f_fix, _ = fit_physics(u, lz, sign=sign, z_bg_fixed=zbg)
    f_meas, _ = fit_physics(u, lz, sign=sign, z_bg_fixed=max(z_meas, 1.0))
    out.update(L_free=p_free['L'], y0_free=p_free['u0'], C_free=p_free['C'],
               zbg_free=p_free['z_bg'], fit_dex_free=dex(lz, f_free(u)),
               L_fix=p_fix['L'], y0_fix=p_fix['u0'], C_fix=p_fix['C'],
               fit_dex_fix=dex(lz, f_fix(u)),
               z_bg_meas=z_meas, L_meas=p_meas['L'], y0_meas=p_meas['u0'],
               fit_dex_meas=dex(lz, f_meas(u)))
    return out


if __name__ == '__main__':
    rows = []
    for fam, folder, pat, key, sign, zbg in FAMILIES:
        files = [f for f in sorted(glob.glob(f'{folder}/*.csv')) if '副本' not in f]
        files = [f for f in files if re.search(pat, os.path.basename(f))]
        print(f"\n===== {fam} 族：{len(files)} 份数据 =====")
        print(f"{'文件':<22}{'N':>7}{'L_free':>9}{'L_spec':>9}{'L_meas':>9}"
              f"{'y0-N':>9}{'C_free':>11}{'z_bg_free':>12}{'本底实测':>12}")
        for f in files:
            N = float(re.search(pat, os.path.basename(f)).group(1))
            r = one(fam, f, N, sign, zbg)
            rows.append(r)
            print(f"{r['file']:<22}{N:>7.1f}{r['L_free']:>9.2f}{r['L_fix']:>9.2f}"
                  f"{r['L_meas']:>9.2f}{r['y0_free'] - N:>9.2f}{r['C_free']:>11.3g}"
                  f"{r['zbg_free']:>12.3g}{r['z_bg_meas']:>12.3g}")
        sub = pd.DataFrame([r for r in rows if r['family'] == fam])
        for tag, col in [('本底自由拟合', 'L_free'), ('本底=工艺给定', 'L_fix'),
                         ('本底=本数据远场实测', 'L_meas')]:
            v = sub[col]
            print(f"  L（{tag}）: {v.mean():.3f} ± {v.std():.3f}  "
                  f"极差 {v.max() - v.min():.3f}  相对离散 {100*v.std()/v.mean():.1f}%")
        for tag, col, ycol, dcol in [('自由', 'L_free', 'y0_free', 'fit_dex_free'),
                                     ('给定', 'L_fix', 'y0_fix', 'fit_dex_fix'),
                                     ('实测', 'L_meas', 'y0_meas', 'fit_dex_meas')]:
            sl = np.polyfit(sub.N, sub[ycol] - sub.N, 1)[0]
            print(f"  本底{tag}: y0-N 均值 {np.mean(sub[ycol] - sub.N):.3f}，"
                  f"对 N 斜率 {sl:.4f}，拟合 {sub[dcol].mean():.4f} dex")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'exp2_invariance.csv'), index=False,
              encoding='utf-8-sig')
    print("\n结果已存 out/exp2_invariance.csv")
