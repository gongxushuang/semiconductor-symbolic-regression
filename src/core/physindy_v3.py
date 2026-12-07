#!/usr/bin/env python3
"""
===============================================================================
PhySINDy v3 —— 在 v2 基础上修复 4 个结构性问题后的改进版
===============================================================================
相对 v2 的改动（每一项都有明确的“病因 -> 处方”）：

  A. 函数库去共线
     v2 的 17 列里有 4 组精确线性相关：erfc(u) = 1 - erf(u)，
     导致 design 矩阵 rank = 13/17、条件数 ~1e18，
     迭代阈值化会在等价的表达式之间乱跳，系数被放大到 ±几百（DP_right4: erf=-826 / erfc=+592）。
     现在直接去掉 4 个 erfc 列 -> 13 列满秩，表达式唯一。

  B. 列归一化 + 按“贡献”剪枝
     v2 用 |系数| < 0.05 判稀疏，但 x² 列的量纲是 erf 列的 1000 倍：
     DP_right5 里被保留的 "0.05*x²" 在 log 域贡献 4.04（=10^4 倍浓度），
     而 0.05*exp(...) 只贡献 0.05。现在先把每列单位化，
     于是 |系数| 就等于该项对预测的贡献范数，阈值变成无量纲的相对量。

  C. 外层目标平滑化
     v2 在 L-BFGS-B（梯度法+数值差分）的目标函数里嵌了硬阈值 STLSQ，
     目标函数是分段常值，梯度信息几乎无效 —— 所以又慢（200s/文件）又容易卡住。
     现在外层用岭回归做平滑代理，硬阈值只在最后做一次。

  D. 坐标无量纲化 + 固定随机种子
     v2 的核参数在物理单位下优化（σx ~1、σy ~30，量纲差 30 倍），
     且 np.random.uniform 没有种子 -> 同一份数据两次运行结果不同。
     现在先把坐标映射到 [-1,1] 再优化，并固定 rng。

  E. 反变换偏差修正 + 多划分评估
     对数域最小二乘反变换后系统性偏低，用一个乘性因子按“相对误差最小”修正；
     另外新增：多次随机划分（报 mean±std）、按 y 分块留出（更接近真实泛化）两种评估。

用法：
  python physindy_v3.py                     # 遍历当前目录 DP_right*.csv
  python physindy_v3.py DP_right1.csv       # 指定文件
  python physindy_v3.py --repeats 5 --blocks 5
===============================================================================
"""

import os
import sys
import glob
import time
import numpy as np
import pandas as pd
from scipy.special import erf
from scipy.optimize import minimize
from sklearn.model_selection import train_test_split

SEED = 7            # 全局随机种子：可复现
EPS = 1e-10

# =============================================================================
# 1. 数据加载（与 v2 完全一致，保证同一个测试集）
# =============================================================================

def load_data(file_path, sample_size=30000, random_state=42):
    """读取 x y z 三列；采样方式与 v2 相同，因此测试集逐点可比。"""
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


# =============================================================================
# 2. 保号对数变换
# =============================================================================

def signed_log(z):
    """sign(z)*log10(1+|z|)：16 个数量级压缩到 ~16 个单位"""
    return np.sign(z) * np.log10(1.0 + np.abs(z))


def signed_log_inverse(u):
    return np.sign(u) * (np.power(10.0, np.abs(u)) - 1.0)


# 备选变换（值得一试）：asinh 在 0 附近近似线性、大值近似对数，
# 只有一个尺度参数 delta，比 log10(1+|z|) 更平滑：
#   f(z) = asinh(z/delta);  f^{-1}(u) = delta*sinh(u)
def asinh_transform(z, delta):
    return np.arcsinh(z / delta)


def asinh_inverse(u, delta):
    return delta * np.sinh(u)


# =============================================================================
# 3. 坐标无量纲化
# =============================================================================

class Scaler:
    """把物理坐标映射到 [-1,1]，使所有核参数处在同一量级（更好优化、更容易解释）"""

    def __init__(self, X):
        self.c = X.mean(axis=0)
        self.h = 0.5 * (X.max(axis=0) - X.min(axis=0))
        self.h[self.h == 0] = 1.0

    def fwd(self, X):
        return (X - self.c) / self.h

    def to_physical(self, p):
        u0, v0, su, sv, lu, lv = p
        return {'x0': self.c[0] + u0 * self.h[0], 'y0': self.c[1] + v0 * self.h[1],
                'sigma_x': su * self.h[0], 'sigma_y': sv * self.h[1],
                'lambda_x': lu * self.h[0], 'lambda_y': lv * self.h[1]}


# =============================================================================
# 4. 函数库（13 列，满秩；erfc 已按 erfc=1-erf 合并进常数项和 erf 项）
# =============================================================================

FEATURE_NAMES = ['1', 'x', 'y', 'x2', 'y2', 'xy',
                 'exp(-((x-x0)/sx)^2)', 'exp(-((y-y0)/sy)^2)',
                 'exp(-((x-x0)/sx)^2-((y-y0)/sy)^2)',
                 'erf((x-x0)/lx)', 'erf((y-y0)/ly)',
                 'erf((x-x0)/lx)*exp(-((y-y0)/sy)^2)',
                 'erf((y-y0)/ly)*exp(-((x-x0)/sx)^2)']


def build_library(U, p):
    """U 为无量纲坐标；p = (u0, v0, su, sv, lu, lv)"""
    u = U[:, 0:1]
    v = U[:, 1:2]
    u0, v0, su, sv, lu, lv = p
    gu = np.exp(-((u - u0) / su) ** 2)
    gv = np.exp(-((v - v0) / sv) ** 2)
    fu = erf((u - u0) / lu)
    fv = erf((v - v0) / lv)
    return np.hstack([np.ones_like(u), u, v, u * u, v * v, u * v,
                      gu, gv, gu * gv, fu, fv, fu * gv, fv * gu])


# =============================================================================
# 5. 内层：列归一化 + 岭回归 + 按贡献剪枝
# =============================================================================

def unit_columns(Theta):
    s = np.linalg.norm(Theta, axis=0)
    s[s == 0] = 1.0
    return Theta / s, s


def ridge_solve(Theta_n, target, alpha=1e-8):
    n = Theta_n.shape[1]
    return np.linalg.solve(Theta_n.T @ Theta_n + alpha * np.eye(n),
                           Theta_n.T @ target)


def stlsq_by_contribution(Theta, z_log, tol=0.02, alpha=1e-8, max_iter=40):
    """按“该项对预测的贡献”而非“系数绝对值”做稀疏化。

    设 tn = Theta / ||Theta_j||（列单位化），target = z_log / std(z_log)。
    此时第 j 项对拟合的贡献范数 = |xi_j| * ||tn_j|| = |xi_j|，
    于是阈值写成“贡献 >= tol * ||target||”，是完全无量纲的比例：
    tol=0.05 表示该项至少要贡献信号范数的 5%。

    对比 v2：它用 |xi| < 0.05 判稀疏，但 xi 是未归一化列上的系数，
    x² 列的范数是 exp(...) 列的成百上千倍，所以同一个 0.05
    对 x² 列意味着“几乎不可能被删掉”，对高斯列却“几乎总被删掉”。
    DP_right5 里保留下来的 "+0.05*x²" 在 log10 域最高贡献 4.04，
    相当于 10^4 倍的浓度差 —— 所谓“小系数”一点也不小。
    """
    Theta_n, scale = unit_columns(Theta)
    sz = np.std(z_log) + 1e-30
    target = z_log / sz
    tnorm = np.linalg.norm(target)
    thresh = tol * tnorm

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
    return xi * sz / scale          # 还原到 z_log 域


def select_tol_by_cv(Theta, z_log, z_phys, tol_grid=None, n_folds=5,
                     alpha=1e-8, relax=1.05):
    """用 K 折交叉验证沿阈值路径选稀疏度，而不是手工写死 0.05。

    STLSQ 的最终支撑集对阈值不单调（阈值更小有时反而保留更少项），
    所以只能沿一条阈值路径做模型选择。选“留出精度最优”的解，
    精度相差不到 relax 倍的解里取项数最少的（1-SE 规则）。
    """
    if tol_grid is None:
        tol_grid = (0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02)
    rng = np.random.default_rng(SEED)
    folds = np.array_split(rng.permutation(len(z_log)), n_folds)

    acc = {t: [] for t in tol_grid}
    for f in folds:
        tr = np.setdiff1d(np.arange(len(z_log)), f)
        for t in tol_grid:
            c = stlsq_by_contribution(Theta[tr], z_log[tr], tol=t, alpha=alpha)
            zp = np.maximum(signed_log_inverse(Theta[f] @ c), 0.0)
            zt = z_phys[f]
            acc[t].append(np.mean(np.abs((zt - zp) / (np.abs(zt) + EPS))) * 100)

    scored = []
    for t in tol_grid:
        c = stlsq_by_contribution(Theta, z_log, tol=t, alpha=alpha)
        scored.append((t, float(np.mean(acc[t])), int((np.abs(c) > 0).sum())))

    best = min(s[1] for s in scored)
    ok = [s for s in scored if s[1] <= best * relax]
    tol, cv_mape, n = min(ok, key=lambda s: (s[2], s[1]))
    return tol, cv_mape, n


# =============================================================================
# 6. 外层：平滑目标 + 多起点（可复现）
# =============================================================================

PARAM_LO = np.array([-1.5, -1.5, 0.03, 0.03, 0.03, 0.03])
PARAM_HI = np.array([1.5, 1.5, 3.0, 3.0, 3.0, 3.0])


def optimize_kernel(U, z_log, weights, alpha=1e-6, n_starts=6, maxiter=80,
                    verbose=False):
    """外层优化：目标是光滑的岭回归残差，而不是带硬阈值的 STLSQ。"""

    def objective(p):
        p = np.clip(p, PARAM_LO, PARAM_HI)
        Theta_n, _ = unit_columns(build_library(U, p))
        xi = ridge_solve(Theta_n, z_log, alpha)
        r = z_log - Theta_n @ xi
        return float(np.mean(weights * r * r))

    rng = np.random.default_rng(SEED)
    starts = [np.array([0.0, 0.0, 0.5, 0.5, 0.5, 0.5]),
              np.array([0.0, 0.0, 0.15, 0.5, 0.15, 0.5])]
    for _ in range(n_starts):
        starts.append(np.array([rng.uniform(-1, 1), rng.uniform(-1, 1),
                                rng.uniform(0.05, 1.5), rng.uniform(0.05, 1.5),
                                rng.uniform(0.05, 1.5), rng.uniform(0.05, 1.5)]))

    best_fun, best_p = np.inf, starts[0]
    for s0 in starts:
        res = minimize(objective, s0, method='L-BFGS-B',
                       bounds=list(zip(PARAM_LO, PARAM_HI)),
                       options={'maxiter': maxiter, 'ftol': 1e-10})
        if verbose:
            print(f"    start={np.round(s0, 2)} -> mse={res.fun:.6f}")
        if res.fun < best_fun:
            best_fun, best_p = res.fun, res.x
    return best_p, best_fun


# =============================================================================
# 7. 主拟合流程
# =============================================================================

def fit(X_train, z_train, tol=0.001, weight_p=0.0, subsample=6000,
        n_starts=6, auto_tol=False, weight_grid=(0.0, 1.0), verbose=False):
    """返回 model 字典。

    weight_grid 给出候选的自适应加权指数 p（v2 那种 1/(|z_log|+0.5)^p 权重）。
    v2 把它写死成 1.0，但它在不同数据集上的最优值并不一致
    （实测 DP_right6 用 p=1 明显更好，DP_right1/3 反而 p=0 更好），
    所以这里把 (p, 阈值) 一起交给验证集选。
    """
    t0 = time.time()
    scaler = Scaler(X_train)
    U = scaler.fwd(X_train)
    z_log = signed_log(z_train)

    rng = np.random.default_rng(SEED)
    m = rng.choice(len(U), min(subsample, len(U)), replace=False)

    candidates = []
    for wp in (weight_grid if auto_tol else (weight_p,)):
        w = np.ones_like(z_log)
        if wp > 0:
            w = 1.0 / (np.abs(z_log) + 0.5) ** wp
            w = w / w.mean()
        # 外层只用子样本估计核参数（外层对上万点的敏感性很低，速度却快一个数量级）
        p, _ = optimize_kernel(U[m], z_log[m], w[m],
                               n_starts=n_starts, verbose=verbose)
        Theta = build_library(U, p)
        if auto_tol:
            tl, mape, nterm = select_tol_by_cv(Theta, z_log, z_train)
        else:
            c = stlsq_by_contribution(Theta, z_log, tol=tol)
            mape = np.nan
            tl, nterm = tol, int((np.abs(c) > 0).sum())
        candidates.append((round(mape, 3), nterm, wp, tl, mape, p))

    # 先看验证集精度，精度接近时取项数少的，再看是否用到了加权
    if auto_tol:
        best_mape = min(c[4] for c in candidates)
        short = [c for c in candidates if c[4] <= best_mape * 1.05]
        chosen = min(short, key=lambda c: (c[1], c[4]))
    else:
        chosen = candidates[0]
    *_, wp, tol_used, val_mape, p = chosen
    Theta = build_library(U, p)
    coeffs = stlsq_by_contribution(Theta, z_log, tol=tol_used)

    # 反变换 + 乘性偏差修正（按相对误差最小求一个标量）
    z_fit = np.maximum(signed_log_inverse(Theta @ coeffs), 0.0)
    bias = float(np.sum(z_fit / (z_train + EPS)) /
                 np.sum(z_fit ** 2 / (z_train ** 2 + EPS)))

    active = np.abs(coeffs) > 0
    model = {
        'scaler': scaler, 'p': p, 'coeffs': coeffs, 'bias': bias,
        'kernel_params': scaler.to_physical(p),
        'feature_names': FEATURE_NAMES,
        'n_terms': int(active.sum()),
        'tol': tol_used,
        'weight_p': wp,
        'val_MAPE_at_tol': val_mape,
        'terms': [(FEATURE_NAMES[i], coeffs[i]) for i in np.where(active)[0]],
        'train_time': time.time() - t0,
    }
    return model


def predict(model, X):
    U = model['scaler'].fwd(X)
    z = np.maximum(signed_log_inverse(build_library(U, model['p']) @ model['coeffs']), 0.0)
    return np.maximum(model['bias'] * z, 0.0)


def expression(model, precision=4):
    parts = []
    for name, c in model['terms']:
        if name == '1':
            parts.append(f"{c:.{precision}f}")
        else:
            parts.append(f"{c:+.{precision}f}*{name}")
    return 'log10(1+z) = ' + ' '.join(parts)


# =============================================================================
# 8. 评估指标
# =============================================================================

def metrics(z_true, z_pred):
    z_true = z_true.ravel()
    z_pred = z_pred.ravel()
    nz = np.abs(z_true) + EPS
    return {
        'R2': 1 - np.sum((z_true - z_pred) ** 2) / np.sum((z_true - z_true.mean()) ** 2),
        'log_R2': 1 - np.sum((signed_log(z_true) - signed_log(z_pred)) ** 2) /
                  np.sum((signed_log(z_true) - signed_log(z_true).mean()) ** 2),
        'MAPE': np.mean(np.abs((z_true - z_pred) / nz)) * 100,
        'SMAPE': np.mean(2 * np.abs(z_true - z_pred) / (np.abs(z_true) + np.abs(z_pred) + EPS)) * 100,
        'RMSE': np.sqrt(np.mean((z_true - z_pred) ** 2)),
    }


def peak_metrics(z_true, z_pred, pcts=(5, 10, 20)):
    z_true = z_true.ravel()
    z_pred = z_pred.ravel()
    out = {}
    for p in pcts:
        n = max(1, int(len(z_true) * p / 100))
        idx = np.argsort(z_true)[-n:]
        out[f'Peak_MAPE_{p}%'] = np.mean(np.abs((z_true[idx] - z_pred[idx]) /
                                                (np.abs(z_true[idx]) + EPS))) * 100
    return out


def valley_metrics(z_true, z_pred, p=50):
    z_true = z_true.ravel()
    z_pred = z_pred.ravel()
    n = max(1, int(len(z_true) * p / 100))
    idx = np.argsort(z_true)[:n]
    return {f'Valley_MAPE_{p}%': np.mean(np.abs((z_true[idx] - z_pred[idx]) /
                                                (np.abs(z_true[idx]) + EPS))) * 100}


def evaluate(model, X, z):
    zp = predict(model, X)
    d = metrics(z, zp)
    d.update(peak_metrics(z, zp))
    d.update(valley_metrics(z, zp))
    return d


# =============================================================================
# 9. 两种划分：随机划分 / 空间分块留出
# =============================================================================

def block_split(X, n_blocks=5, axis=1, hold=2, seed=0):
    """按某个坐标把数据切成 n_blocks 段，留出其中一段作为测试集。
    随机划分会让测试点紧挨训练点（几乎逐点内插），
    分块留出更接近“换一片区域还能不能算准”的真实泛化。"""
    edges = np.quantile(X[:, axis], np.linspace(0, 1, n_blocks + 1))
    blk = np.digitize(X[:, axis], edges[1:-1])
    test_mask = (blk == hold)
    return ~test_mask, test_mask


# =============================================================================
# 10. 批量流程
# =============================================================================

def run_one(file_path, tol=0.001, weight_p=0.0, repeats=5, n_blocks=5,
            sample_size=30000, verbose=True):
    X, z, params = load_data(file_path, sample_size)
    if X is None:
        return None

    if verbose:
        print(f"\n{'=' * 72}")
        print(f"{os.path.basename(file_path)}   n={len(z)}  "
              f"z∈[{params['z_min']:.2e}, {params['z_max']:.2e}]")
        print(f"{'=' * 72}")

    # --- 固定划分（与 v2 相同）用于和旧结果逐点对比 ---
    X_tr, X_te, z_tr, z_te = train_test_split(X, z, test_size=0.2, random_state=42)
    model = fit(X_tr, z_tr, tol=tol, weight_p=weight_p, verbose=False)
    fixed = evaluate(model, X_te, z_te)

    # --- 多次随机划分，报均值和标准差（单次运行的数字不可靠）---
    rep = []
    for s in range(repeats):
        tr, te = train_test_split(np.arange(len(X)), test_size=0.2, random_state=s)
        m = fit(X_tr_ := X[tr], z[tr], tol=tol, weight_p=weight_p)
        rep.append(evaluate(m, X[te], z[te]))
    rep_df = pd.DataFrame(rep)

    # --- 空间分块留出 ---
    tr, te = block_split(X, n_blocks=n_blocks, axis=1, hold=2)
    m_blk = fit(X[tr], z[tr], tol=tol, weight_p=weight_p)
    blk = evaluate(m_blk, X[te], z[te])

    if verbose:
        kp = model['kernel_params']
        print(f"  核中心 (x0,y0)=({kp['x0']:.3f},{kp['y0']:.3f})  "
              f"σ=({kp['sigma_x']:.3f},{kp['sigma_y']:.3f})  "
              f"λ=({kp['lambda_x']:.3f},{kp['lambda_y']:.3f})")
        print(f"  非零项={model['n_terms']}  贡献阈值 tol={model['tol']:.3f}  "
              f"加权指数 p={model['weight_p']}  用时={model['train_time']:.1f}s")
        print(f"  固定划分: R²={fixed['R2']:.4f} logR²={fixed['log_R2']:.5f} "
              f"MAPE={fixed['MAPE']:.2f}% Peak5%={fixed['Peak_MAPE_5%']:.2f}% "
              f"Valley50%={fixed['Valley_MAPE_50%']:.2f}%")
        print(f"  {repeats} 次随机划分: MAPE={rep_df['MAPE'].mean():.2f}±{rep_df['MAPE'].std():.2f}%  "
              f"R²={rep_df['R2'].mean():.4f}±{rep_df['R2'].std():.4f}  "
              f"Peak5%={rep_df['Peak_MAPE_5%'].mean():.2f}±{rep_df['Peak_MAPE_5%'].std():.2f}%")
        print(f"  空间分块留出: R²={blk['R2']:.4f} MAPE={blk['MAPE']:.2f}% "
              f"Peak5%={blk['Peak_MAPE_5%']:.2f}%")
        print(f"  表达式: {expression(model)[:300]}")

    row = {
        'file': os.path.basename(file_path),
        'n_terms': model['n_terms'],
        'tol_selected': model['tol'],
        'time_s': model['train_time'],
        **{f'{k}_fixed': v for k, v in fixed.items()},
        **{f'{k}_splitmean': v for k, v in rep_df.mean().items()},
        **{f'{k}_splitstd': v for k, v in rep_df.std().items()},
        **{f'{k}_block': v for k, v in blk.items()},
        **{f'kernel_{k}': v for k, v in model['kernel_params'].items()},
        'expression': expression(model),
    }
    return row


def batch(files, out_csv='physindy_v3_results.csv', **kw):
    print("=" * 72)
    print("PhySINDy v3 —— 去共线库 + 贡献阈值 + 平滑外层 + 无量纲坐标 + 多重评估")
    print("=" * 72)
    rows = []
    for f in files:
        try:
            r = run_one(f, **kw)
            if r:
                rows.append(r)
        except Exception as e:
            print(f"  {f} 失败: {e}")
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False, encoding='utf-8-sig')
    print(f"\n结果已保存: {out_csv}")
    print("\n汇总（固定划分 / 空间分块留出）")
    print("| 文件 | 项数 | 耗时 | R²(固定) | MAPE(固定) | Peak5%(固定) | R²(分块) | MAPE(分块) |")
    print("|------|------|------|----------|------------|--------------|----------|------------|")
    for r in rows:
        print(f"| {r['file']} | {r['n_terms']} | {r['time_s']:.1f}s | "
              f"{r['R2_fixed']:.4f} | {r['MAPE_fixed']:.2f}% | {r['Peak_MAPE_5%_fixed']:.2f}% | "
              f"{r['R2_block']:.4f} | {r['MAPE_block']:.2f}% |")
    return df


if __name__ == '__main__':
    argv = sys.argv[1:]
    args, skip = [], False
    for i, a in enumerate(argv):
        if skip:
            skip = False
            continue
        if a.startswith('--'):
            skip = True                      # 跳过该选项的值
            continue
        args.append(a)
    repeats = 5
    if '--repeats' in argv:
        repeats = int(argv[argv.index('--repeats') + 1])
    files = args if args else sorted(glob.glob('DP_right*.csv'))
    if not files:
        print("没找到 DP_right*.csv，请把数据放到当前目录或显式传入文件名")
        sys.exit(1)
    batch(files, repeats=repeats)
