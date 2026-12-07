# -*- coding: utf-8 -*-
"""传统 SINDy 基线（用于替代 gplearn 作为对照）

与 PhySINDy v2 的区别只有一处：**特征库里不含任何物理先验**。
  · 库：x、y 的多项式（可选加初等函数），不含 erf / erfc / 高斯
  · 求解：标准 STLSQ（最小二乘 + 硬阈值剪枝），没有变量投影
  · 其余（数据、保号对数变换、训练/测试划分、评价指标）与 v2 完全一致

用法：
    python3 traditional_sindy.py                 # 当前目录下 DP_right0..8.csv
    python3 traditional_sindy.py --lib poly3     # 3 次多项式库
    python3 traditional_sindy.py --lib poly5     # 5 次多项式库（默认）
    python3 traditional_sindy.py --lib poly5e    # 5 次多项式 + 初等函数
"""
import os
import sys
import time
import glob
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

EPS = 1e-10


# ---------------------------------------------------------------- 数据
def load_data(path, sample_size=30000, seed=42):
    d = pd.read_csv(path, sep=r'\s+', header=None, engine='python')
    x = d[0].values.astype(float)
    y = d[1].values.astype(float)
    z = d[2].values.astype(float)
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    x, y, z = x[ok], y[ok], z[ok]
    X = np.column_stack([x, y])
    if sample_size and len(X) > sample_size:
        rng = np.random.RandomState(seed)
        idx = rng.choice(len(X), sample_size, replace=False)
        X, z = X[idx], z[idx]
    return X, z


def signed_log(z):
    return np.sign(z) * np.log10(1.0 + np.abs(z))


def signed_log_inv(v):
    return np.sign(v) * (10.0 ** np.abs(v) - 1.0)


# ---------------------------------------------------------------- 特征库
def normalize_xy(X, lo, hi):
    """把 x、y 线性映到 [-1, 1]（只为改善条件数，不引入任何物理信息）"""
    return 2.0 * (X - lo) / (hi - lo) - 1.0


def library(Xn, kind):
    x, y = Xn[:, 0:1], Xn[:, 1:2]
    one = np.ones_like(x)
    cols, names = [], []

    def add(v, nm):
        cols.append(v.ravel()); names.append(nm)

    add(one, '1')
    if kind in ('poly3', 'poly5', 'poly5e'):
        add(x, 'x'); add(y, 'y')
        add(x * x, 'x²'); add(x * y, 'xy'); add(y * y, 'y²')
        add(x ** 3, 'x³'); add(x * x * y, 'x²y')
        add(x * y * y, 'xy²'); add(y ** 3, 'y³')
    if kind in ('poly5', 'poly5e'):
        add(x ** 4, 'x⁴'); add(x ** 3 * y, 'x³y'); add(x * x * y * y, 'x²y²')
        add(x * y ** 3, 'xy³'); add(y ** 4, 'y⁴')
        add(x ** 5, 'x⁵'); add(x ** 4 * y, 'x⁴y'); add(x ** 3 * y * y, 'x³y²')
        add(x * x * y ** 3, 'x²y³'); add(x * y ** 4, 'xy⁴'); add(y ** 5, 'y⁵')
    if kind == 'poly5e':
        add(np.exp(-x * x), 'exp(-x²)'); add(np.exp(-y * y), 'exp(-y²)')
        add(np.exp(-(x * x + y * y)), 'exp(-(x²+y²))')
        add(np.sin(np.pi * x / 2), 'sin(πx/2)'); add(np.cos(np.pi * x / 2), 'cos(πx/2)')
        add(np.sin(np.pi * y / 2), 'sin(πy/2)'); add(np.cos(np.pi * y / 2), 'cos(πy/2)')
        add(np.log1p(x * x), 'log(1+x²)'); add(np.log1p(y * y), 'log(1+y²)')
    return np.column_stack(cols), names


def stlsq(Th, target, threshold, max_iter=50):
    """标准 STLSQ：列归一化 → 最小二乘 → 硬阈值剪枝 → 重拟合"""
    scale = np.linalg.norm(Th, axis=0)
    scale[scale == 0] = 1.0
    T = Th / scale
    xi = np.linalg.lstsq(T, target, rcond=None)[0]
    for _ in range(max_iter):
        small = np.abs(xi) < threshold
        if not small.any():
            break
        xi[small] = 0.0
        nz = ~small
        if not nz.any():
            break
        new = np.zeros_like(xi)
        new[nz] = np.linalg.lstsq(T[:, nz], target, rcond=None)[0]
        if np.allclose(new, xi, atol=1e-12):
            xi = new
            break
        xi = new
    return xi / scale                      # 还原到原始列尺度


# ---------------------------------------------------------------- 指标
def metrics(z_true, z_pred):
    z_true = np.ravel(z_true); z_pred = np.ravel(z_pred)
    ss_res = np.sum((z_true - z_pred) ** 2)
    ss_tot = np.sum((z_true - z_true.mean()) ** 2)
    return {
        'R2': 1 - ss_res / ss_tot if ss_tot > 0 else np.nan,
        'MAPE': np.mean(np.abs((z_true - z_pred) / (np.abs(z_true) + EPS))) * 100,
        'MaxRel': np.max(np.abs((z_true - z_pred) / (np.abs(z_true) + EPS))),
        'RMSE': float(np.sqrt(np.mean((z_true - z_pred) ** 2))),
    }


def peak_mape(z_true, z_pred, pcts=(5, 10, 20)):
    z_true = np.ravel(z_true); z_pred = np.ravel(z_pred)
    out = {}
    for p in pcts:
        n = max(1, int(len(z_true) * p / 100))
        idx = np.argsort(z_true)[-n:]
        out[f'Peak{p}'] = np.mean(
            np.abs((z_true[idx] - z_pred[idx]) / (np.abs(z_true[idx]) + EPS))) * 100
    return out


def cancellation(Th, xi):
    """抵消比 = Σ|ξ_k φ_k| / |Σ ξ_k φ_k|，中位数。越大说明大系数互相抵消越严重"""
    contrib = np.abs(Th * xi[None, :]).sum(axis=1)
    total = np.abs(Th @ xi)
    return float(np.median(contrib / (total + EPS)))


# ---------------------------------------------------------------- 单文件
def run_one(path, kind, sample_size=30000, seed=42, thresholds=None):
    X, z = load_data(path, sample_size, seed)
    lo, hi = X.min(axis=0), X.max(axis=0)
    span = hi - lo
    span[span == 0] = 1.0

    Xtr_full, Xte, ztr_full, zte = train_test_split(X, z, test_size=0.2,
                                                    random_state=seed)
    Xtr, Xva, ztr, zva = train_test_split(Xtr_full, ztr_full, test_size=0.2,
                                          random_state=seed)

    def design(Xa):
        return design_cache(Xa)

    def design_cache(Xa):
        return library(normalize_xy(Xa, lo, hi), kind)

    Xn_tr = normalize_xy(Xtr, lo, hi)
    Xn_va = normalize_xy(Xva, lo, hi)
    Xn_te = normalize_xy(Xte, lo, hi)
    Th_tr, names = library(Xn_tr, kind)
    Th_va, _ = library(Xn_va, kind)
    Th_te, _ = library(Xn_te, kind)

    ytr, yva, yte = signed_log(ztr), signed_log(zva), signed_log(zte)
    if thresholds is None:
        thresholds = np.logspace(-8, 0, 25)

    # 阈值在验证集上选，测试集完全不参与
    best = (np.inf, None)
    for th in thresholds:
        xi = stlsq(Th_tr, ytr, th)
        mse = np.mean((Th_va @ xi - yva) ** 2)
        if mse < best[0]:
            best = (mse, th)
    th_best = best[1]

    t0 = time.time()
    xi = stlsq(Th_tr, ytr, th_best)
    dt = time.time() - t0

    pred = np.maximum(signed_log_inv(Th_te @ xi), 0.0)
    m = metrics(zte, pred)
    m.update(peak_mape(zte, pred))
    m.update({
        'file': os.path.basename(path), 'lib': kind, 'n_terms': int(np.sum(xi != 0)),
        'threshold': th_best, 'fit_seconds': dt,
        'max_abs_coef': float(np.max(np.abs(xi))),
        'cancellation': cancellation(Th_te, xi),
    })
    m['expr'] = ' + '.join(f'{c:+.3e}·{n}' for c, n in zip(xi, names) if c != 0)
    return m


# ---------------------------------------------------------------- 主程序
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lib', default='poly5', choices=['poly3', 'poly5', 'poly5e'])
    ap.add_argument('--sample', type=int, default=30000)
    ap.add_argument('--pattern', default='DP_right*.csv')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    files = [f for f in sorted(glob.glob(args.pattern)) if '副本' not in f]
    if not files:
        print(f'没找到 {args.pattern}')
        sys.exit(1)

    rows = []
    for f in files:
        try:
            r = run_one(f, args.lib, args.sample)
            rows.append(r)
            print(f"{r['file']:<18} R²={r['R2']:8.4f}  MAPE={r['MAPE']:10.2f}%  "
                  f"Peak5={r['Peak5']:9.2f}%  项数={r['n_terms']:2d}  "
                  f"max|ξ|={r['max_abs_coef']:.2e}  抵消比={r['cancellation']:6.1f}")
        except Exception as e:
            print(f'{f}: 失败 {e}')

    if not rows:
        return
    df = pd.DataFrame(rows)
    out = args.out or f'traditional_sindy_{args.lib}.csv'
    df.to_csv(out, index=False, encoding='utf-8-sig')

    print('\n' + '=' * 92)
    print(f"汇总（{args.lib} 库）")
    print('=' * 92)
    print(f"{'文件':<18}{'R²':>9}{'全局MAPE%':>12}{'Peak5%':>10}{'Peak10%':>10}"
          f"{'Peak20%':>10}{'项数':>6}{'耗时s':>8}")
    for r in rows:
        print(f"{r['file']:<18}{r['R2']:>9.4f}{r['MAPE']:>12.2f}{r['Peak5']:>10.2f}"
              f"{r['Peak10']:>10.2f}{r['Peak20']:>10.2f}{r['n_terms']:>6}{r['fit_seconds']:>8.2f}")
    print(f"\n平均: R²={df.R2.mean():.4f}  MAPE={df.MAPE.mean():.2f}%  "
          f"Peak5={df.Peak5.mean():.2f}%  项数={df.n_terms.mean():.1f}  "
          f"耗时={df.fit_seconds.mean():.2f}s")
    print(f'\n结果已存 {out}')


if __name__ == '__main__':
    main()
