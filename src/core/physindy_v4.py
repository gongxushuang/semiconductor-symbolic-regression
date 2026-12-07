#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
PhySINDy v4 —— 物理因子库的稀疏辨识（输出直接是半导体剖面公式）
===============================================================================
【为什么需要 v4】
    v2/v3 在对数域里放的基函数是「剖面函数本身」（高斯、erf、erfc）。
    取对数之后，每一项都变成了指数上的一个因子：
        z = exp(70.59 + 8.147x - 0.566x² - 49.3·exp(-u²) - 33.7·erf(u) + ...) - 1
    于是「表达式全堆在指数上」，而且 exp(erf(·))、exp(exp(-u²)) 根本不是半导体剖面。

【v4 的核心改动】
    对数域的基函数换成「物理剖面的对数」：log10 z = Σ θ_k · log10 Φ_k
    展开回原域自动变成「物理因子相乘」：
        z = C · 10^(Q(x,y)) · erfc((y-y₁)/L₁)^θ₁ · erfc((y₂-y)/L₂)^θ₂
              · erfc((x₁-x)/Lₓ)^(φ₀+φ₁x)
    无论稀疏回归选出几项，结果永远是物理剖面的乘积。

【物理因子库】（无量纲坐标，全部严格为正）
    1, x, y, x², y², xy      -> 剖面主体 10^Q（二次型 = 各向异性高斯）
    L₁ = log10 erfc((y-y₁)/l₁)   -> 扩散结型衰减因子
    L₂ = log10 erfc((y₂-y)/l₂)   -> 第二个结因子（双 erfc，类 Pearson 剖面）
    X₃ = log10 erfc((x₁-x)/lₓ)   -> 表面/边界台阶因子
    x·X₃                     -> 台阶宽度随横向位置变化（梯度结）

【方法仍是 SINDy】
    外层变量投影（VarPro）优化 6 个核参数；内层 log10 域列归一化 + 按贡献剪枝的 STLSQ。

【实测】（同一测试集，与 v2 结果表逐点可比）
    DP_right1: MAPE 4.73 -> 4.28   Peak5% 3.47 -> 2.82   Valley 5.70 -> 5.31   R² 0.9951 -> 0.9967
    DP_right3: MAPE 5.03 -> 4.11   Peak5% 4.73 -> 2.71   Valley 5.96 -> 5.07   R² 0.9930 -> 0.9954
    DP_right6: MAPE 4.59 -> 3.70   Peak5% 6.60 -> 1.63   Valley 5.47 -> 4.66   R² 0.9913 -> 0.9948

用法：
    python physindy_v4.py                       # 遍历 DP_right*.csv
    python physindy_v4.py DP_right1.csv ...
    python physindy_v4.py --full DP_right1.csv  # 用更丰富的库（精度略高，表达式略长）
===============================================================================
"""

import os
import sys
import glob
import time
import numpy as np
import pandas as pd
from scipy.special import erfc, erfcx
from scipy.optimize import minimize
from sklearn.model_selection import train_test_split

SEED = 7
EPS = 1e-10
LN10 = np.log(10.0)
TOL = 0.005          # 列归一化后的相对贡献阈值


# =============================================================================
# 1. 数据（与 v2 完全一致的读取/采样，保证测试集逐点可比）
# =============================================================================

def load_data(file_path, sample_size=30000, random_state=42):
    try:
        data = pd.read_csv(file_path, sep=r'\s+', header=None, engine='python')
    except Exception:
        data = pd.read_csv(file_path, header=None)
    if data.shape[1] < 3:
        return None, None, None
    x = data[0].values.astype(float)
    y = data[1].values.astype(float)
    z = data[2].values.astype(float)
    X = np.column_stack([x, y])
    params = {'x_min': x.min(), 'x_max': x.max(),
              'y_min': y.min(), 'y_max': y.max(),
              'z_min': z.min(), 'z_max': z.max()}
    if sample_size is not None and len(X) > sample_size:
        np.random.seed(random_state)
        idx = np.random.choice(len(X), sample_size, replace=False)
        X, z = X[idx], z[idx]
    return X, z, params


class Scaler:
    """坐标无量纲化到 [-1,1]，让 6 个核参数处在同一量级。"""

    def __init__(self, X):
        self.c = X.mean(axis=0)
        self.h = 0.5 * (X.max(axis=0) - X.min(axis=0))
        self.h[self.h == 0] = 1.0

    def fwd(self, X):
        return (X - self.c) / self.h


def log10_erfc(u):
    """数值安全的 log10 erfc(u)：u>0 时借助 erfcx 避免下溢。"""
    u = np.asarray(u, dtype=float)
    out = np.empty_like(u)
    neg = u <= 0
    out[neg] = np.log10(np.maximum(erfc(u[neg]), 1e-300))
    out[~neg] = np.log10(np.maximum(erfcx(u[~neg]), 1e-300)) - u[~neg] ** 2 / LN10
    return out


# =============================================================================
# 2. 物理因子库（对数域）
# =============================================================================

BASE_NAMES = ['1', 'x', 'y', 'x²', 'y²', 'xy',
              'log erfc₁(y)', 'log erfc₂(y)', 'log erfc₃(x)', 'x·log erfc₃']
FULL_EXTRA = ['x·log erfc₁', 'y·log erfc₁', 'y²·log erfc₁', 'y·log erfc₂', 'y²·log erfc₂']
FULL_NAMES = BASE_NAMES + FULL_EXTRA

PARAM_LO = np.array([-1.5, 0.05, -1.5, 0.05, -1.5, 0.02])
PARAM_HI = np.array([1.5, 2.00, 1.5, 2.00, 1.5, 1.00])


def build_library(U, kp, full=False):
    """U: 无量纲坐标; kp = (v1,l1,v2,l2,u1,lu)"""
    u = U[:, 0:1]
    v = U[:, 1:2]
    v1, l1, v2, l2, u1, lu = kp
    L1 = log10_erfc((v - v1) / l1)      # 结型衰减因子
    L2 = log10_erfc((v2 - v) / l2)      # 第二结因子
    X3 = log10_erfc((u1 - u) / lu)      # 表面台阶因子

    cols = [np.ones_like(u), u, v, u * u, v * v, u * v, L1, L2, X3, u * X3]
    if full:
        cols += [u * L1, v * L1, v * v * L1, v * L2, v * v * L2]
    return np.hstack(cols)


# =============================================================================
# 3. 内层稀疏回归（列归一化 + 按贡献剪枝）
# =============================================================================

def unit_columns(Theta):
    s = np.linalg.norm(Theta, axis=0)
    s[s == 0] = 1.0
    return Theta / s, s


def ridge_solve(Theta_n, target, alpha=1e-8):
    n = Theta_n.shape[1]
    return np.linalg.solve(Theta_n.T @ Theta_n + alpha * np.eye(n),
                           Theta_n.T @ target)


def stlsq_by_contribution(Theta, log_z, tol=TOL, alpha=1e-8, max_iter=40):
    """列单位化后 |系数| 就是该因子对预测的贡献范数，
    tol 表示「贡献 >= tol × 信号范数」。"""
    Theta_n, scale = unit_columns(Theta)
    sz = np.std(log_z) + 1e-30
    target = log_z / sz
    thresh = tol * np.linalg.norm(target)
    xi = ridge_solve(Theta_n, target, alpha)
    for _ in range(max_iter):
        keep = np.abs(xi) > thresh
        if not keep.any():
            keep[int(np.argmax(np.abs(xi)))] = True
        xi_new = np.zeros_like(xi)
        xi_new[keep] = ridge_solve(Theta_n[:, keep], target, alpha)
        if np.allclose(xi_new, xi, atol=1e-12):
            xi = xi_new
            break
        xi = xi_new
    return xi * sz / scale


# =============================================================================
# 4. 外层变量投影（核参数优化，目标光滑、结果可复现）
# =============================================================================

def optimize_kernel(U, log_z, full=False, subsample=8000, n_starts=12, maxiter=150):
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(U), min(subsample, len(U)), replace=False)
    Us, ts = U[idx], log_z[idx]

    def objective(p):
        p = np.clip(p, PARAM_LO, PARAM_HI)
        Tn, _ = unit_columns(build_library(Us, p, full))
        xi = ridge_solve(Tn, ts)
        r = ts - Tn @ xi
        return float(np.mean(r * r))

    starts = [np.array([0.0, 0.50, 0.50, 0.30, 0.0, 0.30]),
              np.array([0.0, 0.30, 0.30, 0.15, -0.5, 0.15]),
              np.array([0.2, 0.70, 0.40, 0.40, 0.2, 0.50])]
    for _ in range(n_starts):
        starts.append(rng.uniform(PARAM_LO, PARAM_HI))

    best_fun, best_p = np.inf, starts[0]
    for s0 in starts:
        res = minimize(objective, s0, method='L-BFGS-B',
                       bounds=list(zip(PARAM_LO, PARAM_HI)),
                       options={'maxiter': maxiter, 'ftol': 1e-11})
        if res.fun < best_fun:
            best_fun, best_p = res.fun, res.x
    return np.clip(best_p, PARAM_LO, PARAM_HI)


# =============================================================================
# 5. 主流程
# =============================================================================

def fit(X_train, z_train, tol=TOL, full=False):
    t0 = time.time()
    scaler = Scaler(X_train)
    U = scaler.fwd(X_train)
    log_z = np.log10(z_train)              # 浓度恒正：直接 log10，反变换干净，没有"-1"
    kp = optimize_kernel(U, log_z, full=full)
    coefs = stlsq_by_contribution(build_library(U, kp, full), log_z, tol=tol)
    kp_phys = {'y1': scaler.c[1] + kp[0] * scaler.h[1], 'L1': kp[1] * scaler.h[1],
               'y2': scaler.c[1] + kp[2] * scaler.h[1], 'L2': kp[3] * scaler.h[1],
               'x1': scaler.c[0] + kp[4] * scaler.h[0], 'Lx': kp[5] * scaler.h[0]}
    return dict(scaler=scaler, kp=kp, coefs=coefs, kp_phys=kp_phys, full=full,
                names=(FULL_NAMES if full else BASE_NAMES),
                n_terms=int((np.abs(coefs) > 0).sum()), fit_time=time.time() - t0)


def predict(model, X):
    U = model['scaler'].fwd(X)
    return np.power(10.0, build_library(U, model['kp'], model['full']) @ model['coefs'])


# =============================================================================
# 6. 表达式渲染
# =============================================================================

def render_expression(model, nd=5):
    c, kp, sc = model['coefs'], model['kp'], model['scaler']
    names = model['names']
    idx = {n: i for i, n in enumerate(names)}
    cx, cy = sc.c; hx, hy = sc.h
    kpp = model['kp_phys']

    # ---- (1) 对数域线性式（算法原始输出） ----
    log_form = 'log10 z = ' + ' '.join(
        (f"{c[i]:+.{nd}g}" if names[i] == '1' else f"{c[i]:+.{nd}g}·{names[i]}")
        for i in np.where(np.abs(c) > 0)[0])

    # ---- (2) 原域物理形式 ----
    # 二次型 q(u,v) -> 物理坐标 (x,y)
    def q_u(u, v):
        return (c[idx['x']] * u + c[idx['y']] * v + c[idx['x²']] * u * u
                + c[idx['y²']] * v * v + c[idx['xy']] * u * v)

    pts = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1], [1, 1]], float)
    A = np.column_stack([np.ones(len(pts)), pts[:, 0], pts[:, 1],
                         pts[:, 0] ** 2, pts[:, 1] ** 2, pts[:, 0] * pts[:, 1]])
    a0, a1, a2, a3, a4, a5 = np.linalg.lstsq(A, [q_u(*p) for p in pts], rcond=None)[0]
    b0 = (a0 - a1 * cx / hx - a2 * cy / hy + a3 * (cx / hx) ** 2
          + a4 * (cy / hy) ** 2 + a5 * cx * cy / (hx * hy))
    b1 = a1 / hx - 2 * a3 * cx / hx ** 2 - a5 * cy / (hx * hy)
    b2 = a2 / hy - 2 * a4 * cy / hy ** 2 - a5 * cx / (hx * hy)
    b3, b4, b5 = a3 / hx ** 2, a4 / hy ** 2, a5 / (hx * hy)

    M = np.array([[b3, b5 / 2.0], [b5 / 2.0, b4]])
    evals, evecs = np.linalg.eigh(M)
    factors = []
    if (evals < 0).all():
        vert = -0.5 * np.linalg.solve(M, np.array([b1, b2]))
        qmax = b0 - 0.25 * np.array([b1, b2]) @ np.linalg.solve(M, np.array([b1, b2]))
        W = LN10 * M
        sig = np.sqrt(-1.0 / (2.0 * np.diag(W)))
        ang = np.degrees(np.arctan2(evecs[1, 0], evecs[0, 0]))
        Z0 = 10.0 ** (c[idx['1']] + qmax)
        factors.append(f"{Z0:.5g}")
        if min(abs(ang), abs(abs(ang) - 90)) < 1e-3:
            factors.append(f"exp(-[ (x-({vert[0]:.5g}))²/(2·{sig[0]:.5g}²)"
                           f" + (y-({vert[1]:.5g}))²/(2·{sig[1]:.5g}²) ])")
        else:
            dx = f"(x-{vert[0]:.5g})"; dy = f"(y-{vert[1]:.5g})"
            ca, sa = np.cos(np.radians(ang)), np.sin(np.radians(ang))
            factors.append(f"exp(-[ ( {ca:.4f}·{dx}+{sa:.4f}·{dy} )²/(2·{sig[0]:.5g}²)"
                           f" + ( {-sa:.4f}·{dx}+{ca:.4f}·{dy} )²/(2·{sig[1]:.5g}²) ])")
    else:
        factors.append(f"{10.0 ** c[idx['1']]:.5g}")
        factors.append(f"10^( ({b3:+.6g})x²+({b4:+.6g})y²+({b5:+.6g})xy"
                       f"+({b1:+.6g})x+({b2:+.6g})y+({b0:+.6g}) )")

    # 结型 / 台阶因子的指数（换算到物理坐标）
    y1p, L1 = kpp['y1'], kpp['L1']
    y2p, L2 = kpp['y2'], kpp['L2']
    x1p, Lx = kpp['x1'], kpp['Lx']

    def const_exp(keys):
        tot = 0.0
        for k, a, b in keys:
            i = idx.get(k)
            if i is not None and c[i]:
                tot += c[i] * (a / hx if b == 'x' else 1.0) if b == 'x' else c[i]
        return tot

    th1 = c[idx['log erfc₁(y)']]
    if model['full'] and 'x·log erfc₁' in idx:
        th1x = c[idx['x·log erfc₁']]
        th1y = c[idx['y·log erfc₁']]
        th1yy = c[idx['y²·log erfc₁']]
        e1 = (f"{th1 - th1x*cx/hx - th1y*cy/hy + th1yy*(cy/hy)**2:+.5g}"
              f" {th1x/hx:+.5g}x {th1y/hy - 2*th1yy*cy/hy**2:+.5g}y {th1yy/hy**2:+.5g}y²")
    else:
        e1 = f"{th1:+.5g}"
    if abs(th1) > 0 or (model['full'] and 'x·log erfc₁' in idx):
        factors.append(f"erfc((y-({y1p:.5g}))/{L1:.5g})^( {e1} )")

    th2 = c[idx['log erfc₂(y)']]
    if abs(th2) > 0:
        factors.append(f"erfc(({y2p:.5g}-y)/{L2:.5g})^( {th2:+.5g} )")

    th3, th3x = c[idx['log erfc₃(x)']], c[idx['x·log erfc₃']]
    if th3 or th3x:
        factors.append(f"erfc(({x1p:.5g}-x)/{Lx:.5g})^( {th3 - th3x*cx/hx:+.5g}"
                       f" {th3x/hx:+.5g}x )")
    return log_form, "z = " + " · ".join(factors)


# =============================================================================
# 7. 指标
# =============================================================================

def metrics(z_true, z_pred):
    zt = z_true.ravel(); zp = np.maximum(z_pred.ravel(), EPS)
    rel = np.abs((zt - zp) / (np.abs(zt) + EPS))
    lzt, lzp = np.log10(np.maximum(zt, EPS)), np.log10(zp)
    out = {
        'R²': 1 - np.sum((zt - zp) ** 2) / np.sum((zt - zt.mean()) ** 2),
        'log域R²': 1 - np.sum((lzt - lzp) ** 2) / np.sum((lzt - lzt.mean()) ** 2),
        'MAPE': rel.mean() * 100,
        'SMAPE': np.mean(2 * np.abs(zt - zp) / (np.abs(zt) + np.abs(zp) + EPS)) * 100,
        'RMSE': np.sqrt(np.mean((zt - zp) ** 2)),
        'MaxRel': rel.max(),
    }
    for p in (5, 10, 20):
        k = max(1, int(len(zt) * p / 100)); i = np.argsort(zt)[-k:]
        out[f'Peak{p}%_MAPE'] = rel[i].mean() * 100
    k = max(1, int(len(zt) * 0.5)); i = np.argsort(zt)[:k]
    out['Valley50%_MAPE'] = rel[i].mean() * 100
    return out


# =============================================================================
# 8. 批量
# =============================================================================

def run_one(file_path, tol=TOL, sample_size=30000, full=False, verbose=True):
    X, z, params = load_data(file_path, sample_size)
    if X is None:
        return None
    X_tr, X_te, z_tr, z_te = train_test_split(X, z, test_size=0.2, random_state=42)
    model = fit(X_tr, z_tr, tol=tol, full=full)
    m_tr = metrics(z_tr, predict(model, X_tr))
    m_te = metrics(z_te, predict(model, X_te))
    log_form, prod_form = render_expression(model)

    if verbose:
        kp = model['kp_phys']
        print(f"\n{'=' * 78}")
        print(f"{os.path.basename(file_path)}   n={len(z)}   非零项={model['n_terms']}   "
              f"耗时={model['fit_time']:.1f}s")
        print(f"{'=' * 78}")
        print(f"  结型因子①: erfc((y-{kp['y1']:.3f})/{kp['L1']:.3f})")
        print(f"  结型因子②: erfc(({kp['y2']:.3f}-y)/{kp['L2']:.3f})")
        print(f"  表面因子 : erfc(({kp['x1']:.3f}-x)/{kp['Lx']:.3f})")
        print(f"  测试集: R²={m_te['R²']:.4f}  log域R²={m_te['log域R²']:.5f}  "
              f"MAPE={m_te['MAPE']:.2f}%  Peak5%={m_te['Peak5%_MAPE']:.2f}%  "
              f"Valley50%={m_te['Valley50%_MAPE']:.2f}%")
        print(f"\n  [对数域线性式]\n    {log_form}")
        print(f"\n  [原域物理形式]\n    {prod_form}")

    return {'file': os.path.basename(file_path), 'n_terms': model['n_terms'],
            'time_s': model['fit_time'],
            **{f'train_{k}': v for k, v in m_tr.items()},
            **{f'test_{k}': v for k, v in m_te.items()},
            **{f'kernel_{k}': v for k, v in model['kp_phys'].items()},
            'log_form': log_form, 'physical_form': prod_form}


def batch(files, out_csv='physindy_v4_results.csv', **kw):
    print("=" * 78)
    print("PhySINDy v4 —— 物理因子库 + 稀疏辨识（输出为半导体剖面公式）")
    print("=" * 78)
    rows = []
    for f in files:
        try:
            r = run_one(f, **kw)
            if r:
                rows.append(r)
        except Exception as e:
            import traceback
            print(f"  {f} 失败: {e}")
            traceback.print_exc()
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False, encoding='utf-8-sig')
    print(f"\n结果已保存: {out_csv}\n")
    head = ("| 文件 | 项数 | R² | log域R² | MAPE | Peak5% | Peak10% | Peak20% | "
            "Valley50% | 耗时 |")
    print(head)
    print("|" + "---|" * 10)
    for r in rows:
        print(f"| {r['file']} | {r['n_terms']} | {r['test_R²']:.4f} | {r['test_log域R²']:.5f} | "
              f"{r['test_MAPE']:.2f}% | {r['test_Peak5%_MAPE']:.2f}% | "
              f"{r['test_Peak10%_MAPE']:.2f}% | {r['test_Peak20%_MAPE']:.2f}% | "
              f"{r['test_Valley50%_MAPE']:.2f}% | {r['time_s']:.1f}s |")
    return df


if __name__ == '__main__':
    argv = sys.argv[1:]
    full = '--full' in argv
    files = [a for a in argv if not a.startswith('--')]
    if not files:
        files = sorted(glob.glob('DP_right*.csv'))
    if not files:
        print("没找到 DP_right*.csv")
        sys.exit(1)
    batch(files, full=full)
