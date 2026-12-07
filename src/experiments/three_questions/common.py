# -*- coding: utf-8 -*-
"""三问实验的公共部分：数据读取、剖面提取、三类模型、评价指标。

三类模型：
  P 物理库    z = z_bg + C·erfc((u-u0)/L)   —— 只有 4 个参数，含物理约束
  G 通用库    在 u 上的一大堆初等基函数里做稀疏选择（不含 erfc）—— 无物理先验
  B 黑箱      多层感知机（输入 u 或 (x,u)），拟合 log10 z
"""
import os, re, glob
import numpy as np
import pandas as pd
from scipy.special import erfc
from scipy.optimize import least_squares

# 数据目录：优先读环境变量 BNU_SOI_DIR，否则用默认路径
BASE = os.environ.get("BNU_SOI_DIR", "/Users/gxs/Desktop/未命名文件夹/BNU_SOI")
EPS = 1e-30


# ---------------------------------------------------------------- 数据
def load_grid(path):
    """读成 (ux, uy, Z) 网格，Z 形状 (len(uy), len(ux))"""
    d = pd.read_csv(path, sep=r'\s+', header=None, engine='python')
    x = d[0].values.astype(float)
    y = d[1].values.astype(float)
    z = d[2].values.astype(float)
    ux, uy = np.unique(x), np.unique(y)
    Z = np.full((len(uy), len(ux)), np.nan)
    Z[np.searchsorted(uy, y), np.searchsorted(ux, x)] = z
    return ux, uy, Z


def prof_u(ux, uy, Z, xband=(1.0, 3.0)):
    """沿 y 取中位剖面（x 限定在 xband 内），返回 (uy, log10 z)"""
    m = (ux >= xband[0]) & (ux <= xband[1])
    with np.errstate(all='ignore'):
        p = np.nanmedian(np.log10(np.maximum(Z[:, m], 1)), axis=1)
    return uy.copy(), p


def prof_x(ux, uy, Z, yband):
    """沿 x 取中位剖面，返回 (ux, log10 z)"""
    m = (uy >= yband[0]) & (uy <= yband[1])
    with np.errstate(all='ignore'):
        p = np.nanmedian(np.log10(np.maximum(Z[m, :], 1)), axis=0)
    return ux.copy(), p


def parse_param(fname, key):
    """从文件名里取 left/right 参数（PXB/PXP 用）"""
    m = re.search(key + r'(-?\d+(?:\.\d+)?)', os.path.basename(fname))
    return float(m.group(1)) if m else None


def parse_N(fname):
    return parse_param(fname, 'right')


# ---------------------------------------------------------------- 指标
def mape_z(z_true, z_pred):
    """相对误差（%）——与项目里 MAPE 的定义一致"""
    z_true, z_pred = np.asarray(z_true, float), np.asarray(z_pred, float)
    return float(np.mean(np.abs(z_pred - z_true) / (np.abs(z_true) + EPS)) * 100)


def dex(log_true, log_pred):
    """log10 空间平均绝对误差（数量级）"""
    return float(np.mean(np.abs(np.asarray(log_pred) - np.asarray(log_true))))


def dex_max(log_true, log_pred):
    return float(np.max(np.abs(np.asarray(log_pred) - np.asarray(log_true))))


def smape_z(z_true, z_pred):
    """对称相对误差（%），对预测为负/接近零时仍稳定"""
    z_true, z_pred = np.asarray(z_true, float), np.asarray(z_pred, float)
    return float(np.mean(2 * np.abs(z_pred - z_true) /
                         (np.abs(z_true) + np.abs(z_pred) + EPS)) * 100)


# ---------------------------------------------------------------- 模型 P：物理库
def fit_physics(u, logz, p0=None, sign=1, z_bg_fixed=None):
    """拟合 z = z_bg + C·erfc(sign·(u-u0)/L)，参数用对数尺度保证正定。
    sign=+1：掺杂在 u 小的一侧（DP）；sign=-1：掺杂在 u 大的一侧（DN）。
    z_bg_fixed：若给定，则本底浓度作为已知工艺量固定，不参与拟合。
    返回 (predict 函数, 参数字典)"""
    u = np.asarray(u, float)
    logz = np.asarray(logz, float)
    ok = np.isfinite(logz)
    u, logz = u[ok], logz[ok]
    fixed_bg = z_bg_fixed is not None

    def unpack(p):
        if fixed_bg:
            return z_bg_fixed, 10 ** p[0], p[1], 10 ** p[2]
        return 10 ** p[0], 10 ** p[1], p[2], 10 ** p[3]

    def resid(p):
        zbg, C, u0, L = unpack(p)
        z = zbg + C * erfc(sign * (u - u0) / L)
        return np.log10(np.maximum(z, EPS)) - logz

    if fixed_bg:
        lo = [-2, u.min() - 20, np.log10(0.2)]
        hi = [20, u.max() + 20, np.log10(200)]
    else:
        lo = [0, -2, u.min() - 20, np.log10(0.2)]
        hi = [20, 20, u.max() + 20, np.log10(200)]
    # 多起点：L 与 u0 的组合容易陷入局部极小，取训练误差最小的解
    k0 = float(u[np.argmax(np.abs(np.gradient(logz, u)))])
    cand = []
    zmax = float(logz.max())
    for u0g in (k0, float(np.median(u)), float(u.min()), float(u.max())):
        for Lg in (3.0, 6.0, 12.0, 24.0):
            for dC in (-0.3, 0.5):
                if fixed_bg:
                    p0 = [zmax + dC, u0g, np.log10(Lg)]
                else:
                    p0 = [max(logz.min() - 1.0, 0.0), zmax + dC,
                          u0g, np.log10(Lg)]
                p0 = np.clip(p0, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
                try:
                    rr = least_squares(resid, p0, bounds=(lo, hi), xtol=1e-12,
                                       ftol=1e-12, max_nfev=4000, loss='soft_l1',
                                       f_scale=0.1)
                except Exception:
                    continue
                cand.append((float(np.sum(rr.fun ** 2)), rr.x))
    cand.sort(key=lambda t: t[0])
    r_x = cand[0][1]
    zbg, C, u0, L = unpack(r_x)
    params = dict(z_bg=zbg, C=C, u0=u0, L=L)

    def predict(uu):
        return np.log10(np.maximum(
            zbg + C * erfc(sign * (np.asarray(uu, float) - u0) / L), EPS))

    params['sign'] = sign
    params['z_bg_fixed'] = fixed_bg
    params['train_sse'] = cand[0][0]
    return predict, params


# ---------------------------------------------------------------- 模型 G：通用库
def _library(u):
    u = np.asarray(u, float)
    cols = [np.ones_like(u), u, u ** 2, u ** 3, u ** 4, u ** 5,
            np.exp(-u / 2), np.exp(-u / 5), np.exp(-u / 10),
            np.exp(-u ** 2 / 100), np.exp(-u ** 2 / 400), np.exp(-u ** 2 / 1600),
            1.0 / (1 + (u / 10) ** 2), np.log1p(np.abs(u) / 10)]
    names = ['1', 'u', 'u^2', 'u^3', 'u^4', 'u^5',
             'exp(-u/2)', 'exp(-u/5)', 'exp(-u/10)',
             'exp(-u^2/1e2)', 'exp(-u^2/4e2)', 'exp(-u^2/1.6e3)',
             '1/(1+(u/10)^2)', 'log(1+|u|/10)']
    return np.column_stack(cols), names


def fit_generic(u, logz, n_terms=5, ridge=1e-8):
    """稀疏回归（STLSQ 思路）：先岭回归，再按系数幅度剪枝，迭代到只剩 n_terms 项"""
    u = np.asarray(u, float)
    logz = np.asarray(logz, float)
    ok = np.isfinite(logz)
    u, logz = u[ok], logz[ok]
    Theta, names = _library(u)
    # 列归一化（避免量纲差异主导剪枝）
    scale = np.linalg.norm(Theta, axis=0)
    scale[scale == 0] = 1
    Tn = Theta / scale
    keep = np.ones(len(names), bool)
    coef = np.zeros(len(names))
    for _ in range(30):
        Tk = Tn[:, keep]
        c = np.linalg.solve(Tk.T @ Tk + ridge * np.eye(Tk.shape[1]), Tk.T @ logz)
        coef[:] = 0
        coef[keep] = c
        full = coef / scale
        if keep.sum() <= n_terms:
            break
        order = np.argsort(-np.abs(full * np.linalg.norm(Theta, axis=0) / np.sqrt(len(u))))
        keep = np.zeros(len(names), bool)
        keep[order[:n_terms]] = True
    coeff = coef / scale
    terms = [(names[i], coeff[i]) for i in range(len(names)) if keep[i]]

    def predict(uu):
        T, _ = _library(uu)
        return T @ coeff

    return predict, dict(terms=terms, coef=coeff, names=names)


# ---------------------------------------------------------------- 模型 B：黑箱
def fit_blackbox(X, logz, seed=0, hidden=(64, 64), max_iter=3000):
    """多层感知机回归（输入特征 X 可以是 1 列或 2 列）"""
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    logz = np.asarray(logz, float)
    ok = np.isfinite(logz)
    X, logz = X[ok], logz[ok]
    sx = StandardScaler().fit(X)
    sy = StandardScaler().fit(logz[:, None])
    m = MLPRegressor(hidden_layer_sizes=hidden, max_iter=max_iter,
                     early_stopping=True, n_iter_no_change=30, random_state=seed)
    m.fit(sx.transform(X), sy.transform(logz[:, None]).ravel())

    def predict(XX):
        XX = np.asarray(XX, float)
        if XX.ndim == 1:
            XX = XX[:, None]
        return sy.inverse_transform(m.predict(sx.transform(XX))[:, None]).ravel()

    return predict, m
