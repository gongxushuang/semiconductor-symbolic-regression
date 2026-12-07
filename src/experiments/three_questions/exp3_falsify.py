# -*- coding: utf-8 -*-
"""第三条：可证伪。

模型（扩散方程解 + 各向同性）给出两条【没被拟合过】的预测：
  P1 各向同性：同一个扩散核在两个方向上的边缘宽度应当相同 —— 横向边缘的 L_x
                应当等于纵向边缘的 L_y。
  P2 跨族迁移：在 DP 族上拟合出的 L，应当能直接预测 DN 族与 PXP 族的边缘。
两条都可能失败；失败本身就是结论。
"""
import os, sys, glob, re
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (BASE, load_grid, prof_u, prof_x, fit_physics,
                    dex, dex_max, smape_z)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
os.makedirs(OUT, exist_ok=True)


def fit_L(u, lz, sign, z_bg=None):
    """在给定区间上拟合单边边缘，返回 (L, y0, 拟合dex, predict)"""
    f, p = fit_physics(u, lz, sign=sign, z_bg_fixed=z_bg)
    return p['L'], p['u0'], dex(lz, f(u)), f, p


def part_p1():
    print("=" * 88)
    print("P1 边缘陡峭度：完全不依赖模型，只量「剖面上最陡处的斜率」（dex/μm）")
    print("=" * 88)

    def steep(u, lz, q=99.5):
        """滑动窗口最大斜率：取 |d(log10 z)/du| 的 q 分位数（dex/μm）"""
        u = np.asarray(u, float); lz = np.asarray(lz, float)
        ok = np.isfinite(lz)
        u, lz = u[ok], lz[ok]
        g = np.abs(np.gradient(lz, u))
        g = g[np.isfinite(g)]
        return float(np.percentile(g, q)) if len(g) else np.nan

    def drop_width(u, lz, decades=2.0, margin=0.1):
        """从剖面最高点算起，掉 `decades` 个数量级所需的距离（μm）。
        用单调包络 + 线性插值定位穿越点，避免被个别粗点或域边界干扰。"""
        u = np.asarray(u, float); lz = np.asarray(lz, float)
        ok = np.isfinite(lz)
        u, lz = u[ok], lz[ok]
        if len(u) < 10:
            return np.nan
        o = np.argsort(u); u, lz = u[o], lz[o]
        i0 = int(np.argmax(lz)); top = lz[i0]
        lo = top - margin - decades
        # 右侧（u 增大方向）
        if i0 < len(u) - 5:
            ur, lr = u[i0:], lz[i0:]
            env = np.minimum.accumulate(lr)
            if env[-1] <= lo:
                a = np.interp(top - margin, env[::-1], ur[::-1])
                b = np.interp(lo, env[::-1], ur[::-1])
                return float(b - a)
        # 左侧（u 减小方向）
        if i0 > 5:
            ul, ll = u[:i0 + 1][::-1], lz[:i0 + 1][::-1]
            env = np.minimum.accumulate(ll)
            if env[-1] <= lo:
                a = np.interp(top - margin, env[::-1], ul[::-1])
                b = np.interp(lo, env[::-1], ul[::-1])
                return float(a - b)
        return np.nan

    rows = []
    # --- 半平面族（DP/DN）：纵向一个衰减边缘；横向基本不变 ---
    for fam, pat in [('DP', f'{BASE}/DP/DP_right*.csv'),
                     ('DN', f'{BASE}/DN/DN_left*.csv')]:
        for f in [f for f in sorted(glob.glob(pat)) if '副本' not in f][:4]:
            ux, uy, Z = load_grid(f)
            u, lz = prof_u(ux, uy, Z, (1.0, 3.0))
            ux2, lzx = prof_x(ux, uy, Z, (0.0, 6.0))
            wy, wx = drop_width(u, lz), drop_width(ux2, lzx)
            wy4 = drop_width(u, lz, decades=4.0)
            wx4 = drop_width(ux2, lzx, decades=4.0)
            print(f"{fam:<4}{os.path.basename(f)[:22]:<24}纵向：掉2档 {wy:6.2f} μm，"
                  f"掉4档 {wy4:6.2f} μm   横向：掉2档 {wx:6.2f} μm，掉4档 {wx4:6.2f} μm")
            rows.append(dict(family=fam, file=os.path.basename(f).replace('.csv', ''),
                             dir='y', width2dec=wy))
            rows.append(dict(family=fam, file=os.path.basename(f).replace('.csv', ''),
                             dir='x', width2dec=wx))
            rows.append(dict(family=fam, file=os.path.basename(f).replace('.csv', ''),
                             dir='y4', width2dec=wy4))
            rows.append(dict(family=fam, file=os.path.basename(f).replace('.csv', ''),
                             dir='x4', width2dec=wx4))
    # --- 窗口族（PXB/PXP）：纵向两个边缘 + 横向两个边缘 ---
    for fam in ['PXB', 'PXP']:
        for f in sorted(glob.glob(f'{BASE}/{fam}/{fam}_left-2_right*.csv'))[:4]:
            ux, uy, Z = load_grid(f)
            name = os.path.basename(f).replace('.csv', '')
            xb = (2.0, 2.8) if fam == 'PXB' else (1.4, 1.9)
            u, lz = prof_u(ux, uy, Z, xb)             # 纵向
            ux2, lzx = prof_x(ux, uy, Z, (10.0, 14.0))  # 横向
            wy, wx = drop_width(u, lz), drop_width(ux2, lzx)
            wy4 = drop_width(u, lz, decades=4.0)
            wx4 = drop_width(ux2, lzx, decades=4.0)
            print(f"{fam:<4}{name[:26]:<28}纵向 掉2档 {wy:5.2f} / 掉4档 {wy4:5.2f} μm，"
                  f"横向 掉2档 {wx:5.2f} / 掉4档 {wx4:5.2f} μm，"
                  f"各向异性 {wx4 / wy4:4.2f}")
            rows.append(dict(family=fam, file=name, dir='y', width2dec=wy,
                             anis=wx / wy))
            rows.append(dict(family=fam, file=name, dir='x', width2dec=wx,
                             anis=wx / wy))
            rows.append(dict(family=fam, file=name, dir='y4', width2dec=wy4,
                             anis=wx4 / wy4))
            rows.append(dict(family=fam, file=name, dir='x4', width2dec=wx4,
                             anis=wx4 / wy4))
    df = pd.DataFrame(rows)
    if len(df):
        print("\n汇总（掉 2 个数量级所需距离，μm；越小＝边缘越锐）:")
        for fam in ['DP', 'DN', 'PXB', 'PXP']:
            sub = df[df.family == fam]
            if sub.empty:
                continue
            vy4 = sub[sub.dir == 'y4'].width2dec
            vx4 = sub[sub.dir == 'x4'].width2dec
            print(f"  {fam:<4} 纵向（掉4档）中位数 {vy4.median():6.2f} μm  "
                  f"横向（掉4档）中位数 {vx4.median():6.2f} μm  (n={len(vy4)})")
    return rows


def part_p2():
    print("\n" + "=" * 84)
    print("P2 跨族迁移预测：用 DP 族拟合出的 L 去预测别的族")
    print("=" * 84)
    # 1) 在 DP 全族上拟合一个 L（不需要别的族的信息）
    us, lzs = [], []
    for f in sorted(glob.glob(f'{BASE}/DP/*.csv')):
        if '副本' in f or not re.search(r'right-?\d', os.path.basename(f)):
            continue
        N = float(re.search(r'right(-?\d+(?:\.\d+)?)', os.path.basename(f)).group(1))
        ux, uy, Z = load_grid(f)
        u, lz = prof_u(ux, uy, Z, (1.0, 3.0))
        ok = np.isfinite(lz)
        us.append(u[ok] - N)
        lzs.append(lz[ok])
    u_dp, lz_dp = np.concatenate(us), np.concatenate(lzs)
    _, p_dp = fit_physics(u_dp, lz_dp, sign=+1)
    L_dp = p_dp['L']
    print(f"DP 族统一拟合：L = {L_dp:.3f} μm, u0 = {p_dp['u0']:.3f}, "
          f"C = {p_dp['C']:.3g}, z_bg = {p_dp['z_bg']:.3g}")

    cases = [
        ('DN_left-1  纵向下边缘', f'{BASE}/DN/DN_left-1.csv', 'y', -1, 1e10),
        ('PXP_left-2_right2.0  纵向下边缘', f'{BASE}/PXP/PXP_left-2_right2.0.csv',
         'y', -1, 1e10),
        ('PXP_left-2_right2.0  横向侧边缘', f'{BASE}/PXP/PXP_left-2_right2.0.csv',
         'x', +1, 1e10),
    ]
    rows = []
    print(f"\n{'情形':<36}{'自有L':>8}{'自有L误差':>11}{'用DP的L':>10}"
          f"{'迁移误差':>10}{'误差倍数':>9}")
    for label, path, axis, sign, zbg in cases:
        ux, uy, Z = load_grid(path)
        if axis == 'y':
            u, lz = prof_u(ux, uy, Z, (1.0, 3.0))
            m = np.isfinite(lz) & (u <= 12 if sign < 0 else u > 14)
        else:
            u, lz = prof_x(ux, uy, Z, (10.0, 14.0))
            m = np.isfinite(lz) & (u >= 1.2)
        u, lz = u[m], lz[m]
        # 自有 L
        f1, p1 = fit_physics(u, lz, sign=sign, z_bg_fixed=zbg)
        e1 = dex(lz, f1(u))
        # 迁移：L 固定为 DP 的 L，只拟合 z_bg/C/u0
        f2 = fit_L_fixed(u, lz, sign, zbg, L_dp)
        e2 = dex(lz, f2(u))
        print(f"{label:<36}{p1['L']:>8.2f}{e1:>11.3f}{L_dp:>10.2f}"
              f"{e2:>10.3f}{e2 / max(e1, 1e-6):>9.1f}")
        rows.append(dict(case=label, L_own=p1['L'], dex_own=e1, L_transfer=L_dp,
                         dex_transfer=e2,
                         max_dex_transfer=dex_max(lz, f2(u)),
                         smape_transfer=smape_z(10 ** lz, 10 ** f2(u))))
    return rows


def fit_L_fixed(u, lz, sign, z_bg, L):
    """固定 L 与 z_bg，只拟合 C 与 u0"""
    from scipy.optimize import least_squares
    from scipy.special import erfc
    u = np.asarray(u, float); lz = np.asarray(lz, float)

    def resid(p):
        C, u0 = 10 ** p[0], p[1]
        z = z_bg + C * erfc(sign * (u - u0) / L)
        return np.log10(np.maximum(z, 1e-30)) - lz

    best = None
    for C0 in (10 ** lz.max(), 10 ** (lz.max() - 1)):
        for u00 in (np.median(u), u[np.argmax(np.abs(np.gradient(lz, u)))]):
            try:
                r = least_squares(resid, [np.log10(max(C0, 1e-3)), u00],
                                  bounds=([-2, u.min() - 20], [20, u.max() + 20]),
                                  max_nfev=4000, loss='soft_l1', f_scale=0.1)
            except Exception:
                continue
            sse = float(np.sum(r.fun ** 2))
            if best is None or sse < best[0]:
                best = (sse, r.x)

    def predict(uu):
        C, u0 = 10 ** best[1][0], best[1][1]
        return np.log10(np.maximum(
            z_bg + C * erfc(sign * (np.asarray(uu, float) - u0) / L), 1e-30))
    return predict


if __name__ == '__main__':
    rows1 = part_p1()
    rows2 = part_p2()
    pd.DataFrame(rows1).to_csv(os.path.join(OUT, 'exp3_isotropy.csv'),
                               index=False, encoding='utf-8-sig')
    pd.DataFrame(rows2).to_csv(os.path.join(OUT, 'exp3_transfer.csv'),
                               index=False, encoding='utf-8-sig')
    print("\n结果已存 out/exp3_isotropy.csv 与 out/exp3_transfer.csv")
