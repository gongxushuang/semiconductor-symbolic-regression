#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
PhySINDy v5 —— 从一组工艺扫描数据里提取「物理规律」
===============================================================================
输入：一批 DP_right<N>.csv（N 为工艺参数，例如掩模边缘位置，单位 μm）
输出：
  1. 平移律检验  ——  z(x, y; N) ?= F(x, y - N)   （把各文件按 y-N 对齐后是否重合成一条主曲线）
  2. 主曲线      ——  母函数的形状、平台浓度、各浓度面的位置（结深律）
  3. 统一模型    ——  用全部数据拟合「一条母函数 + 平移律」，逐文件验证精度

用法：
    python physindy_v5_law.py <数据目录>
    默认目录为 ./DP   （文件名形如 DP_right-5.csv ... DP_right8.csv）
===============================================================================
"""

import os
import re
import sys
import glob
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from physindy_v3 import load_data, metrics           # 复用数据读取与指标（v4 亦可）


# -----------------------------------------------------------------------------
# 0. 解析文件名里的工艺参数 N
# -----------------------------------------------------------------------------

def parse_N(fname):
    m = re.search(r'right(-?\d+(?:\.\d+)?)', os.path.basename(fname))
    return float(m.group(1)) if m else None


def collect(dirpath, sample=20000):
    """读取目录下所有 DP_right*.csv，返回 (x, u=y-N, log10 z, [(file,N)])"""
    files = [f for f in glob.glob(os.path.join(dirpath, '*.csv')) if parse_N(f) is not None]
    files.sort(key=parse_N)
    X, T, meta = [], [], []
    for f in files:
        Xi, zi, _ = load_data(f, sample_size=sample)
        N = parse_N(f)
        X.append(np.column_stack([Xi[:, 0], Xi[:, 1] - N]))
        T.append(np.log10(zi))
        meta.append((os.path.basename(f), N))
    return np.vstack(X), np.concatenate(T), meta, files


# -----------------------------------------------------------------------------
# 1. 平移律检验：按 u = y - N 对齐后是否重合
# -----------------------------------------------------------------------------

def check_translation(dirpath, band=(1.5, 3.5), step=2.0):
    """在指定 x 带内比较各文件的横向剖面；返回主曲线与组间偏差"""
    ub = np.arange(-16, 24 + 1e-9, step)
    U = 0.5 * (ub[1:] + ub[:-1])
    prof, labels = [], []
    for f in sorted(glob.glob(os.path.join(dirpath, '*.csv')), key=lambda s: parse_N(s) or 0):
        N = parse_N(f)
        if N is None:
            continue
        X, z, _ = load_data(f, sample_size=20000)
        x, y = X[:, 0], X[:, 1]
        u = y - N
        m = (x > band[0]) & (x < band[1])
        row = [np.median(np.log10(z)[m & (u >= ub[k]) & (u < ub[k + 1])])
               if (m & (u >= ub[k]) & (u < ub[k + 1])).sum() > 5 else np.nan
               for k in range(len(U))]
        prof.append(row); labels.append(N)
    A = np.array(prof)
    master = np.nanmedian(A, axis=0)
    dev = A - master
    return U, A, labels, master, dev


def report_translation(U, A, labels, master, dev):
    print('\n' + '=' * 74)
    print('① 平移律检验：z(x,y;N) = F(x, y-N) ?')
    print('=' * 74)
    print(f'  组数={len(labels)}  N 范围=[{min(labels):g}, {max(labels):g}]')
    print(f'  对齐后各文件相对主曲线的偏差: std={np.nanstd(dev):.4f} log10 '
          f'(= {10 ** np.nanstd(dev) - 1:.1%})   max={np.nanmax(np.abs(dev)):.4f} log10 '
          f'(= {10 ** np.nanmax(np.abs(dev)) - 1:.1%})')
    print('\n  主曲线（x∈平台区）:')
    idx = ~np.isnan(master)
    print('    u :' + ' '.join(f'{v:7.0f}' for v in U[idx][::3]))
    print('    log10z:' + ' '.join(f'{v:7.2f}' for v in master[idx][::3]))
    print('\n  各浓度面的位置（相对掩模边缘 N）:')
    def cross(level):
        Uu, M = U[idx], master[idx]
        for k in range(len(Uu) - 1):
            if (M[k] - level) * (M[k + 1] - level) <= 0:
                return Uu[k] + (Uu[k + 1] - Uu[k]) * (M[k] - level) / (M[k] - M[k + 1])
        return np.nan
    for lev in (15.5, 15.0, 14.5, 14.0, 13.0, 12.0):
        print(f'    log10 z = {lev:5.1f}   →   y = N + {cross(lev):6.2f} μm')
    return master, U


# -----------------------------------------------------------------------------
# 2. 主曲线的函数形式与物理量
# -----------------------------------------------------------------------------

def fit_master_shape(U, master):
    from scipy.special import erfc
    from scipy.optimize import least_squares
    ok = ~np.isnan(master)
    Uu, M = U[ok], master[ok]

    def res(p):
        A, u0, L = p
        return A + np.log10(np.maximum(erfc((Uu - u0) / L), 1e-300)) - M

    best = None
    for u0 in (-2, 0, 2, 5, 8):
        for L in (4, 6, 8, 12, 16):
            r = least_squares(res, [16.5, u0, L])
            if best is None or r.cost < best.cost:
                best = r
    A, u0, L = best.x
    r = res(best.x)
    print('\n' + '=' * 74)
    print('② 主曲线形状：用单支 erfc 描述')
    print('=' * 74)
    print(f'  log10 z = {A:.4f} + log10 erfc( (u - {u0:.4f}) / {L:.4f} )')
    print(f'  残差 std = {r.std():.4f} log10 (= {10 ** r.std() - 1:.1%})')
    print(f'  物理含义：横向扩散特征长度 L = {L:.3f} μm（浓度每降 10 倍约需 '
          f'{L * 0.9:.2f} μm）')
    return A, u0, L


# -----------------------------------------------------------------------------
# 3. 统一模型：一条母函数 + 平移律，覆盖全部文件
# -----------------------------------------------------------------------------

def unified_model(dirpath, sample=6000, tol=0.003):
    """用 v4 的物理因子库在 (x, u=y-N) 坐标上拟合一条母函数"""
    from physindy_v4 import Scaler, build_library, optimize_kernel, stlsq_by_contribution, metrics
    X, T, meta, files = collect(dirpath, sample=sample)
    sc = Scaler(X)
    U = sc.fwd(X)
    kp = optimize_kernel(U, T, full=False, subsample=25000, n_starts=14, maxiter=200)
    c = stlsq_by_contribution(build_library(U, kp, False), T, tol=tol)
    kpp = {'y1': sc.c[1] + kp[0] * sc.h[1], 'L1': kp[1] * sc.h[1],
           'y2': sc.c[1] + kp[2] * sc.h[1], 'L2': kp[3] * sc.h[1],
           'x1': sc.c[0] + kp[4] * sc.h[0], 'Lx': kp[5] * sc.h[0]}
    print('\n' + '=' * 74)
    print('③ 统一模型：一条母函数 + 平移律（全部文件共用一套参数）')
    print('=' * 74)
    from physindy_v4 import BASE_NAMES
    print('  log10 z = ' + ' '.join(
        (f'{c[i]:+.5g}' if BASE_NAMES[i] == '1' else f'{c[i]:+.5g}·{BASE_NAMES[i]}')
        for i in np.where(np.abs(c) > 0)[0]))
    print(f'  其中 结型因子 erfc((u-{kpp["y1"]:.4g})/{kpp["L1"]:.4g})、'
          f'erfc(({kpp["y2"]:.4g}-u)/{kpp["L2"]:.4g})，表面因子 erfc(({kpp["x1"]:.4g}-x)/{kpp["Lx"]:.4g})')
    print('\n  逐文件验证：')
    print(f"  {'文件':22s}{'N':>6s}{'MAPE':>9s}{'Peak5%':>9s}{'R²':>9s}")
    rows = []
    for f in files:
        Xi, zi, _ = load_data(f, sample_size=30000)
        u = Xi[:, 1] - parse_N(f)
        zp = 10 ** (build_library(sc.fwd(np.column_stack([Xi[:, 0], u])), kp, False) @ c)
        m = metrics(zi, zp)
        rows.append(dict(file=os.path.basename(f), N=parse_N(f), **m))
        print(f"  {os.path.basename(f):22s}{parse_N(f):6.1f}{m['MAPE']:9.2f}"
              f"{m['Peak5%_MAPE']:9.2f}{m['R²']:9.4f}")
    df = pd.DataFrame(rows)
    mm = df['MAPE'].mean()
    print(f"\n  平均 MAPE = {mm:.2f}%   平均 R² = {df['R²'].mean():.4f}")
    return df


if __name__ == '__main__':
    d = sys.argv[1] if len(sys.argv) > 1 else 'DP'
    print('=' * 74)
    print('PhySINDy v5 —— 从工艺扫描数据中提取物理规律')
    print('=' * 74)
    U, A, labels, master, dev = check_translation(d)
    report_translation(U, A, labels, master, dev)
    fit_master_shape(U, master)
    df = unified_model(d)
    out = 'physindy_v5_law.csv'
    df.to_csv(out, index=False, encoding='utf-8-sig')
    print(f'\n结果已保存: {out}')
