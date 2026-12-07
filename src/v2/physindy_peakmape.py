"""
===============================================================================
PhySINDy v2: Physics-informed Adaptive Sparse Identification with Peak MAPE
物理信息自适应稀疏辨识算法 v2 — 新增 Peak MAPE 尖峰区域误差评估
===============================================================================

在 PhySINDy v1 基础上新增：
  1. Peak MAPE 评估 — 专门统计掺杂尖峰区域（高浓度区）的拟合精度
  2. 多阈值 Peak 分析 — 前 5% / 10% / 20% 峰值区域分别统计
  3. Valley MAPE 评估 — 低幅值区域误差，与 Peak 做对比
  4. 分区域可视化数据导出 — 便于后续绘图

核心改进（继承 v1）：
  1. 保号对数变换  — 压缩16个数量级，最小二乘等价于优化相对误差
  2. 可定位物理核  — 高斯/误差函数带可学习位置(x0,y0)和尺度(σ,λ)
  3. 变量投影法    — 外层优化非线性参数，内层加权STLSQ求线性系数
  4. 自适应加权    — 对数域中小数值区域更高权重
  5. 物理约束      — 掺杂浓度非负裁剪

使用方法：
  python physindy_peakmape.py
  自动遍历 DP_right0.csv ~ DP_right8.csv
  结果保存到 physindy_v2_results.csv（含 Peak MAPE 列）
===============================================================================
"""

import os
import numpy as np
import pandas as pd
from scipy.special import erf, erfc
from scipy.optimize import minimize
from sklearn.model_selection import train_test_split
import time
import warnings

warnings.filterwarnings("ignore")


# =============================================================================
# 1. 数据加载
# =============================================================================

def load_data(file_path, sample_size=30000, random_state=42):
    try:
        data = pd.read_csv(file_path, sep=r'\s+', header=None, engine='python')
    except Exception:
        try:
            data = pd.read_csv(file_path, header=None)
        except Exception as e:
            print(f"  读取失败: {e}")
            return None, None, None

    if data.shape[1] < 3:
        return None, None, None

    for col in range(min(3, data.shape[1])):
        if data[col].dtype == 'object':
            try:
                data[col] = data[col].astype(str).str.replace('D', 'e', case=False)
                data[col] = pd.to_numeric(data[col])
            except:
                pass

    x = data[0].values.astype(float)
    y = data[1].values.astype(float)
    z = data[2].values.astype(float)
    X = np.column_stack([x, y])

    params = {
        'x_min': x.min(), 'x_max': x.max(),
        'y_min': y.min(), 'y_max': y.max(),
        'z_min': z.min(), 'z_max': z.max(),
    }

    if sample_size is not None and len(X) > sample_size:
        np.random.seed(random_state)
        indices = np.random.choice(len(X), sample_size, replace=False)
        X = X[indices]
        z = z[indices]

    return X, z, params


# =============================================================================
# 2. 保号对数变换
# =============================================================================

def signed_log_transform(z):
    """sign(z) * log10(1 + |z|)，将16个数量级压缩到约[-1, 16]"""
    return np.sign(z) * np.log10(1.0 + np.abs(z))


def signed_log_inverse(z_log):
    """反变换：sign(z_log) * (10^|z_log| - 1)"""
    return np.sign(z_log) * (np.power(10.0, np.abs(z_log)) - 1.0)


# =============================================================================
# 3. 可定位物理函数库
# =============================================================================

def build_adaptive_theta(X, kp):
    x = X[:, 0:1]
    y = X[:, 1:2]

    x0, y0 = kp['x0'], kp['y0']
    sx, sy = kp['sigma_x'], kp['sigma_y']
    lx, ly = kp['lambda_x'], kp['lambda_y']

    ones = np.ones_like(x)
    x_col, y_col = x, y
    x2, y2, xy = x ** 2, y ** 2, x * y

    gx = np.exp(-((x - x0) / sx) ** 2)
    gy = np.exp(-((y - y0) / sy) ** 2)
    gxy = gx * gy

    efx = erf((x - x0) / lx)
    efy = erf((y - y0) / ly)
    efcx = erfc((x - x0) / lx)
    efcy = erfc((y - y0) / ly)

    efx_gy = efx * gy
    efy_gx = efy * gx
    efcx_gy = efcx * gy
    efcy_gx = efcy * gx

    Theta = np.hstack([
        ones, x_col, y_col, x2, y2, xy,
        gx, gy, gxy,
        efx, efy, efcx, efcy,
        efx_gy, efy_gx, efcx_gy, efcy_gx,
    ])

    feature_names = [
        '1', 'x', 'y', 'x²', 'y²', 'xy',
        f'exp(-((x-{x0:.2f})/{sx:.2f})²)',
        f'exp(-((y-{y0:.2f})/{sy:.2f})²)',
        f'exp(-((x-{x0:.2f})/{sx:.2f})²-((y-{y0:.2f})/{sy:.2f})²)',
        f'erf((x-{x0:.2f})/{lx:.2f})',
        f'erf((y-{y0:.2f})/{ly:.2f})',
        f'erfc((x-{x0:.2f})/{lx:.2f})',
        f'erfc((y-{y0:.2f})/{ly:.2f})',
        f'erf((x-{x0:.2f})/{lx:.2f})*exp(-((y-{y0:.2f})/{sy:.2f})²)',
        f'erf((y-{y0:.2f})/{ly:.2f})*exp(-((x-{x0:.2f})/{sx:.2f})²)',
        f'erfc((x-{x0:.2f})/{lx:.2f})*exp(-((y-{y0:.2f})/{sy:.2f})²)',
        f'erfc((y-{y0:.2f})/{ly:.2f})*exp(-((x-{x0:.2f})/{sx:.2f})²)',
    ]

    return Theta, feature_names


# =============================================================================
# 4. 加权 STLSQ（对数域）
# =============================================================================

def weighted_stlsq(Theta, z_log, weights=None, threshold=0.05, max_iter=100):
    if weights is not None:
        sqrt_w = np.sqrt(weights)
        Theta_w = Theta * sqrt_w[:, np.newaxis]
        z_w = z_log * sqrt_w
    else:
        Theta_w = Theta
        z_w = z_log

    xi = np.linalg.lstsq(Theta_w, z_w, rcond=None)[0]

    for _ in range(max_iter):
        small = np.abs(xi) < threshold
        if not np.any(small):
            break
        xi[small] = 0
        nonzero = np.abs(xi) > threshold
        if np.sum(nonzero) == 0:
            break
        xi_new = np.zeros_like(xi)
        xi_new[nonzero] = np.linalg.lstsq(Theta_w[:, nonzero], z_w, rcond=None)[0]
        if np.allclose(xi, xi_new, atol=1e-10):
            xi = xi_new
            break
        xi = xi_new

    return xi


def compute_adaptive_weights(z_log, p=1.0):
    """对数域中值越小（原始值越接近0）权重越大"""
    weights = 1.0 / (np.abs(z_log) + 0.5) ** p
    return weights / weights.mean()


# =============================================================================
# 5. 变量投影优化器
# =============================================================================

def _vp_objective(params, X, z_log, weights, threshold):
    x0, y0, sx, sy, lx, ly = params
    sx, sy = max(sx, 0.05), max(sy, 0.05)
    lx, ly = max(lx, 0.05), max(ly, 0.05)

    kp = {'x0': x0, 'y0': y0, 'sigma_x': sx, 'sigma_y': sy,
          'lambda_x': lx, 'lambda_y': ly}

    try:
        Theta, _ = build_adaptive_theta(X, kp)
        coeffs = weighted_stlsq(Theta, z_log, weights, threshold=threshold)
        z_pred = Theta @ coeffs
        return np.mean(weights * (z_log - z_pred) ** 2)
    except Exception:
        return 1e10


def optimize_kernel_params(X, z_log, weights, threshold, kp, x_range, y_range,
                           n_restarts=2):
    best_mse = np.inf
    best_kp = kp.copy()

    x_min, x_max = x_range
    y_min, y_max = y_range

    init_points = [
        [kp['x0'], kp['y0'], kp['sigma_x'], kp['sigma_y'],
         kp['lambda_x'], kp['lambda_y']],
        [(x_min + x_max) / 2, (y_min + y_max) / 2, 1.0, 5.0, 1.0, 5.0],
        [x_min + 0.5, (y_min + y_max) / 2, 0.5, 3.0, 0.5, 3.0],
    ]
    for _ in range(n_restarts):
        init_points.append([
            np.random.uniform(x_min, x_max),
            np.random.uniform(y_min, y_max),
            np.random.uniform(0.3, 3.0),
            np.random.uniform(1.0, 10.0),
            np.random.uniform(0.3, 3.0),
            np.random.uniform(1.0, 10.0),
        ])

    bounds = [
        (x_min - 10, x_max + 10),
        (y_min - 10, y_max + 10),
        (0.05, 15.0),
        (0.05, 30.0),
        (0.05, 15.0),
        (0.05, 30.0),
    ]

    for x0_init in init_points:
        try:
            res = minimize(
                _vp_objective, x0_init,
                args=(X, z_log, weights, threshold),
                method='L-BFGS-B', bounds=bounds,
                options={'maxiter': 50, 'ftol': 1e-8}
            )
            if res.fun < best_mse:
                best_mse = res.fun
                p = res.x
                best_kp = {
                    'x0': p[0], 'y0': p[1],
                    'sigma_x': max(p[2], 0.05),
                    'sigma_y': max(p[3], 0.05),
                    'lambda_x': max(p[4], 0.05),
                    'lambda_y': max(p[5], 0.05),
                }
        except Exception:
            continue

    return best_kp, best_mse


# =============================================================================
# 6. PhySINDy 主流程
# =============================================================================

def physindy_fit(X_train, z_train, params, threshold=0.05, weight_p=1.0,
                 n_outer_iter=5, verbose=True):
    z_log = signed_log_transform(z_train)
    weights = compute_adaptive_weights(z_log, p=weight_p)

    x_range = (params['x_min'], params['x_max'])
    y_range = (params['y_min'], params['y_max'])

    kp = {
        'x0': (x_range[0] + x_range[1]) / 2,
        'y0': (y_range[0] + y_range[1]) / 2,
        'sigma_x': 1.0, 'sigma_y': 5.0,
        'lambda_x': 1.0, 'lambda_y': 5.0,
    }

    best_mse = np.inf
    best_coeffs = None
    best_kp = kp.copy()
    feature_names = []

    for it in range(n_outer_iter):
        Theta, feature_names = build_adaptive_theta(X_train, kp)
        coeffs = weighted_stlsq(Theta, z_log, weights, threshold=threshold)
        z_pred_log = Theta @ coeffs
        mse = np.mean(weights * (z_log - z_pred_log) ** 2)

        if verbose:
            nz = np.sum(np.abs(coeffs) > 1e-6)
            r2l = 1 - np.sum((z_log - z_pred_log) ** 2) / np.sum(
                (z_log - np.mean(z_log)) ** 2)
            print(f"  迭代 {it + 1}/{n_outer_iter}: "
                  f"对数域MSE={mse:.6f}, 对数域R²={r2l:.6f}, 非零项={nz}")

        if mse < best_mse:
            best_mse = mse
            best_coeffs = coeffs.copy()
            best_kp = kp.copy()

        if it < n_outer_iter - 1:
            kp, _ = optimize_kernel_params(
                X_train, z_log, weights, threshold, kp,
                x_range, y_range, n_restarts=2
            )

    Theta, feature_names = build_adaptive_theta(X_train, best_kp)
    best_coeffs = weighted_stlsq(Theta, z_log, weights, threshold=threshold)

    return best_coeffs, best_kp, feature_names


def physindy_predict(X, coeffs, kp):
    Theta, _ = build_adaptive_theta(X, kp)
    z_pred_log = Theta @ coeffs
    z_pred = signed_log_inverse(z_pred_log)
    z_pred = np.maximum(z_pred, 0.0)
    return z_pred


# =============================================================================
# 7. 评估指标（含 Peak MAPE）
# =============================================================================

def compute_metrics(z_true, z_pred):
    """全区域指标"""
    z_true = z_true.flatten()
    z_pred = z_pred.flatten()
    ss_res = np.sum((z_true - z_pred) ** 2)
    ss_tot = np.sum((z_true - np.mean(z_true)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
    rmse = np.sqrt(np.mean((z_true - z_pred) ** 2))
    mae = np.mean(np.abs(z_true - z_pred))
    eps = 1e-10
    mape = np.mean(np.abs((z_true - z_pred) / (np.abs(z_true) + eps))) * 100
    max_err = np.max(np.abs(z_true - z_pred))
    max_rel = np.max(np.abs(z_true - z_pred) / (np.abs(z_true) + eps))
    return {'R²': r2, 'RMSE': rmse, 'MAE': mae, 'MAPE': mape,
            'Max Abs Error': max_err, 'Max Rel Error': max_rel}


def compute_peak_metrics(z_true, z_pred, peak_percentiles=(5, 10, 20)):
    """
    Peak MAPE — 专门统计掺杂尖峰区域的拟合精度

    原理：
      按 z_true 的值从大到小排序，取前 p% 的样本作为"尖峰区域"，
      在该区域内单独计算 MAPE、RMSE 等指标。

    参数：
      peak_percentiles: 尖峰区域的百分比阈值列表，默认 (5, 10, 20)
                       即分别取浓度最高的 5%、10%、20% 样本

    返回：
      dict，包含各阈值下的 Peak MAPE / Peak RMSE / Peak MAE / Peak R²
    """
    z_true = z_true.flatten()
    z_pred = z_pred.flatten()
    eps = 1e-10

    results = {}
    n_total = len(z_true)

    for p in peak_percentiles:
        # 取 z_true 最大的前 p% 样本
        n_peak = max(1, int(n_total * p / 100))
        peak_idx = np.argsort(z_true)[-n_peak:]

        zt_peak = z_true[peak_idx]
        zp_peak = z_pred[peak_idx]

        # Peak 区域指标
        peak_mape = np.mean(
            np.abs((zt_peak - zp_peak) / (np.abs(zt_peak) + eps))
        ) * 100
        peak_rmse = np.sqrt(np.mean((zt_peak - zp_peak) ** 2))
        peak_mae = np.mean(np.abs(zt_peak - zp_peak))

        ss_res = np.sum((zt_peak - zp_peak) ** 2)
        ss_tot = np.sum((zt_peak - np.mean(zt_peak)) ** 2)
        peak_r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

        peak_max_rel = np.max(
            np.abs((zt_peak - zp_peak) / (np.abs(zt_peak) + eps))
        )

        results[f'Peak_MAPE_{p}%'] = peak_mape
        results[f'Peak_RMSE_{p}%'] = peak_rmse
        results[f'Peak_MAE_{p}%'] = peak_mae
        results[f'Peak_R²_{p}%'] = peak_r2
        results[f'Peak_MaxRel_{p}%'] = peak_max_rel

    return results


def compute_valley_metrics(z_true, z_pred, valley_percentile=50):
    """
    Valley MAPE — 低幅值区域误差，与 Peak 做对比

    取 z_true 最小的前 valley_percentile% 样本（接近0的区域），
    计算该区域的 MAPE。这是全局 MAPE 的主要贡献来源。
    """
    z_true = z_true.flatten()
    z_pred = z_pred.flatten()
    eps = 1e-10

    n_valley = max(1, int(len(z_true) * valley_percentile / 100))
    valley_idx = np.argsort(z_true)[:n_valley]

    zt_val = z_true[valley_idx]
    zp_val = z_pred[valley_idx]

    valley_mape = np.mean(
        np.abs((zt_val - zp_val) / (np.abs(zt_val) + eps))
    ) * 100
    valley_rmse = np.sqrt(np.mean((zt_val - zp_val) ** 2))

    return {
        f'Valley_MAPE_{valley_percentile}%': valley_mape,
        f'Valley_RMSE_{valley_percentile}%': valley_rmse,
    }


def expr_to_string(coeffs, feature_names, threshold=1e-6):
    terms = []
    for coeff, name in zip(coeffs, feature_names):
        if abs(coeff) > threshold:
            if abs(coeff - 1.0) < 1e-6:
                cs = ""
            elif abs(coeff + 1.0) < 1e-6:
                cs = "-"
            else:
                cs = f"{coeff:.4e}*"
            if name == '1':
                terms.append(f"{coeff:.4e}")
            else:
                terms.append(f"{cs}{name}")
    if not terms:
        return "0"
    expr = " + ".join(terms).replace("+ -", "- ")
    return expr


# =============================================================================
# 8. 单文件处理（含 Peak MAPE）
# =============================================================================

def process_one_file(file_path, sample_size=30000, threshold=0.05,
                     weight_p=1.0, n_outer_iter=5, verbose=True):
    if verbose:
        print(f"\n{'=' * 70}")
        print(f"PhySINDy v2 (Peak MAPE) - {os.path.basename(file_path)}")
        print(f"{'=' * 70}")

    X, z, params = load_data(file_path, sample_size)
    if X is None:
        return None

    if verbose:
        print(f"  样本数: {len(z)}")
        print(f"  Z范围: [{params['z_min']:.2e}, {params['z_max']:.2e}]")

    X_train, X_test, z_train, z_test = train_test_split(
        X, z, test_size=0.2, random_state=42
    )

    start = time.time()
    coeffs, kp, fnames = physindy_fit(
        X_train, z_train, params,
        threshold=threshold, weight_p=weight_p,
        n_outer_iter=n_outer_iter, verbose=verbose
    )
    elapsed = time.time() - start

    # 全区域预测
    z_pred_train = physindy_predict(X_train, coeffs, kp)
    z_pred_test = physindy_predict(X_test, coeffs, kp)

    # 全区域指标
    mt = compute_metrics(z_train, z_pred_train)
    me = compute_metrics(z_test, z_pred_test)

    # Peak MAPE（测试集）
    peak_test = compute_peak_metrics(z_test, z_pred_test,
                                     peak_percentiles=(5, 10, 20))
    # Peak MAPE（训练集）
    peak_train = compute_peak_metrics(z_train, z_pred_train,
                                      peak_percentiles=(5, 10, 20))
    # Valley MAPE（测试集）
    valley_test = compute_valley_metrics(z_test, z_pred_test,
                                         valley_percentile=50)

    nz = np.sum(np.abs(coeffs) > 1e-6)
    expr = expr_to_string(coeffs, fnames)

    if verbose:
        print(f"\n  最优核中心: ({kp['x0']:.4f}, {kp['y0']:.4f})")
        print(f"  高斯尺度: σx={kp['sigma_x']:.4f}, σy={kp['sigma_y']:.4f}")
        print(f"  训练耗时: {elapsed:.2f}s, 非零项: {nz}")
        print(f"\n  === 全区域指标（测试集）===")
        print(f"    R²={me['R²']:.4f}, MAPE={me['MAPE']:.2f}%, "
              f"MaxRel={me['Max Rel Error']:.2f}")
        print(f"\n  === Peak MAPE（尖峰区域，测试集）===")
        for p in [5, 10, 20]:
            print(f"    前{p}%峰值: "
                  f"Peak_MAPE={peak_test[f'Peak_MAPE_{p}%']:.2f}%, "
                  f"Peak_R²={peak_test[f'Peak_R²_{p}%']:.4f}, "
                  f"Peak_RMSE={peak_test[f'Peak_RMSE_{p}%']:.4e}")
        print(f"\n  === Valley MAPE（低幅值区域，测试集）===")
        print(f"    后50%: Valley_MAPE={valley_test['Valley_MAPE_50%']:.2f}%")
        print(f"\n  表达式: z = {expr[:200]}...")

    return {
        'file': os.path.basename(file_path),
        'expression': expr,
        'metrics_train': mt,
        'metrics_test': me,
        'peak_test': peak_test,
        'peak_train': peak_train,
        'valley_test': valley_test,
        'n_nonzero': nz,
        'coeffs': coeffs,
        'kernel_params': kp,
        'feature_names': fnames,
        'time': elapsed,
    }


# =============================================================================
# 9. 批量测试
# =============================================================================

def batch_test():
    print("=" * 70)
    print("PhySINDy v2: Physics-informed Adaptive Sparse Identification")
    print("物理信息自适应稀疏辨识算法 v2 — Peak MAPE 评估")
    print("=" * 70)
    print("\n核心改进:")
    print("  1. 保号对数变换 + 可定位物理核 + 变量投影法 (继承v1)")
    print("  2. 新增 Peak MAPE — 尖峰区域(前5%/10%/20%)精度评估")
    print("  3. 新增 Valley MAPE — 低幅值区域误差对比")
    print("  4. 扩大核参数搜索边界 (v2修复)")
    print("=" * 70)

    results = []
    for i in range(9):
        fname = f"DP_right{i}.csv"
        if not os.path.exists(fname):
            print(f"\n警告: {fname} 不存在，跳过")
            continue
        try:
            r = process_one_file(fname, sample_size=30000, threshold=0.05,
                                 weight_p=1.0, n_outer_iter=5, verbose=True)
            if r:
                results.append(r)
        except Exception as e:
            print(f"  错误: {e}")
            import traceback
            traceback.print_exc()

    # ===== 汇总表1：全区域 + Peak MAPE =====
    print("\n" + "=" * 70)
    print("汇总表1 — 全区域指标 + Peak MAPE（测试集）")
    print("=" * 70)
    print("\n| 文件 | R² | 全局MAPE | Peak5% | Peak10% | Peak20% | Valley50% | 非零项 |")
    print("|------|-----|---------|--------|---------|---------|-----------|--------|")
    for r in results:
        m = r['metrics_test']
        pk = r['peak_test']
        vl = r['valley_test']
        print(f"| {r['file']} | {m['R²']:.4f} | {m['MAPE']:.2f}% | "
              f"{pk['Peak_MAPE_5%']:.2f}% | {pk['Peak_MAPE_10%']:.2f}% | "
              f"{pk['Peak_MAPE_20%']:.2f}% | {vl['Valley_MAPE_50%']:.2f}% | "
              f"{r['n_nonzero']} |")

    # ===== 汇总表2：Peak 区域详细指标 =====
    print("\n" + "=" * 70)
    print("汇总表2 — Peak 区域详细指标（前10%峰值，测试集）")
    print("=" * 70)
    print("\n| 文件 | Peak_R² | Peak_MAPE | Peak_RMSE | Peak_MaxRel |")
    print("|------|---------|-----------|-----------|-------------|")
    for r in results:
        pk = r['peak_test']
        print(f"| {r['file']} | {pk['Peak_R²_10%']:.4f} | "
              f"{pk['Peak_MAPE_10%']:.2f}% | "
              f"{pk['Peak_RMSE_10%']:.4e} | "
              f"{pk['Peak_MaxRel_10%']:.2f} |")

    # ===== 保存 CSV =====
    rows = []
    for r in results:
        row = {
            'file': r['file'],
            'R2_test': r['metrics_test']['R²'],
            'RMSE_test': r['metrics_test']['RMSE'],
            'MAE_test': r['metrics_test']['MAE'],
            'MAPE_test': r['metrics_test']['MAPE'],
            'Max_Rel_test': r['metrics_test']['Max Rel Error'],
            'n_nonzero': r['n_nonzero'],
            'x0': r['kernel_params']['x0'],
            'y0': r['kernel_params']['y0'],
            'sigma_x': r['kernel_params']['sigma_x'],
            'sigma_y': r['kernel_params']['sigma_y'],
            'lambda_x': r['kernel_params']['lambda_x'],
            'lambda_y': r['kernel_params']['lambda_y'],
            'time_s': r['time'],
            'expression': r['expression'],
        }
        # Peak 指标
        for p in [5, 10, 20]:
            row[f'Peak_MAPE_{p}pct'] = r['peak_test'][f'Peak_MAPE_{p}%']
            row[f'Peak_R2_{p}pct'] = r['peak_test'][f'Peak_R²_{p}%']
            row[f'Peak_RMSE_{p}pct'] = r['peak_test'][f'Peak_RMSE_{p}%']
            row[f'Peak_MAE_{p}pct'] = r['peak_test'][f'Peak_MAE_{p}%']
            row[f'Peak_MaxRel_{p}pct'] = r['peak_test'][f'Peak_MaxRel_{p}%']
        # Valley 指标
        row['Valley_MAPE_50pct'] = r['valley_test']['Valley_MAPE_50%']
        row['Valley_RMSE_50pct'] = r['valley_test']['Valley_RMSE_50%']
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv('physindy_v2_results.csv', index=False, encoding='utf-8-sig')
    print(f"\n详细结果已保存: physindy_v2_results.csv")

    # ===== Peak vs Valley 对比分析 =====
    print("\n" + "=" * 70)
    print("Peak vs Valley 误差分解分析")
    print("=" * 70)
    for r in results:
        m = r['metrics_test']
        pk = r['peak_test']
        vl = r['valley_test']
        peak_contribution = pk['Peak_MAPE_10%'] / m['MAPE'] * 100
        valley_contribution = vl['Valley_MAPE_50%'] / m['MAPE'] * 100
        print(f"\n  {r['file']}:")
        print(f"    全局MAPE={m['MAPE']:.2f}%")
        print(f"    尖峰区(前10%)MAPE={pk['Peak_MAPE_10%']:.2f}% "
              f"({peak_contribution:.1f}% of global)")
        print(f"    低幅值区(后50%)MAPE={vl['Valley_MAPE_50%']:.2f}% "
              f"({valley_contribution:.1f}% of global)")

    return df


# =============================================================================
# 10. 与原始 SINDy 的 Peak MAPE 对比
# =============================================================================

def compare_peak_mape(file_path="DP_right0.csv", sample_size=30000):
    """单文件对比 PhySINDy vs 原始SINDy 的 Peak MAPE"""
    print(f"\n{'=' * 70}")
    print(f"Peak MAPE 对比实验: {os.path.basename(file_path)}")
    print(f"{'=' * 70}")

    X, z, params = load_data(file_path, sample_size)
    if X is None:
        return
    X_train, X_test, z_train, z_test = train_test_split(
        X, z, test_size=0.2, random_state=42
    )

    # 原始SINDy
    def base_theta(X):
        x, y = X[:, 0:1], X[:, 1:2]
        return np.hstack([
            np.ones_like(x), x, y, x ** 2, y ** 2, x * y,
            erf(x), erf(y), erfc(x), erfc(y),
            np.exp(-x ** 2), np.exp(-y ** 2), np.exp(-(x ** 2 + y ** 2)),
            erf(x) * np.exp(-y ** 2), erf(y) * np.exp(-x ** 2),
            erfc(x) * np.exp(-y ** 2), erfc(y) * np.exp(-x ** 2),
        ])

    Th_tr = base_theta(X_train)
    Th_te = base_theta(X_test)
    xi = np.linalg.lstsq(Th_tr, z_train, rcond=None)[0]
    for _ in range(100):
        s = np.abs(xi) < 0.1
        if not np.any(s):
            break
        xi[s] = 0
        nz = np.abs(xi) > 0.1
        if np.sum(nz) == 0:
            break
        xn = np.zeros_like(xi)
        xn[nz] = np.linalg.lstsq(Th_tr[:, nz], z_train, rcond=None)[0]
        if np.allclose(xi, xn, atol=1e-8):
            xi = xn
            break
        xi = xn
    z_pred_base = Th_te @ xi

    # PhySINDy
    coeffs, kp, _ = physindy_fit(X_train, z_train, params, threshold=0.05,
                                 weight_p=1.0, n_outer_iter=5, verbose=False)
    z_pred_phy = physindy_predict(X_test, coeffs, kp)

    print(f"\n{'区域':<20} {'原始SINDy':<15} {'PhySINDy':<15} {'提升':<10}")
    print("-" * 60)

    # 全区域
    mb = compute_metrics(z_test, z_pred_base)
    mp = compute_metrics(z_test, z_pred_phy)
    print(f"{'全局MAPE':<20} {mb['MAPE']:<15.2f} {mp['MAPE']:<15.2f} "
          f"{(mp['MAPE']-mb['MAPE'])/mb['MAPE']*100:+.1f}%")

    # Peak 区域
    pb = compute_peak_metrics(z_test, z_pred_base, peak_percentiles=(5, 10, 20))
    pp = compute_peak_metrics(z_test, z_pred_phy, peak_percentiles=(5, 10, 20))
    for p in [5, 10, 20]:
        key = f'Peak_MAPE_{p}%'
        print(f"{'Peak MAPE 前'+str(p)+'%':<20} {pb[key]:<15.2f} {pp[key]:<15.2f} "
              f"{(pp[key]-pb[key])/pb[key]*100:+.1f}%")

    # Valley
    vb = compute_valley_metrics(z_test, z_pred_base, valley_percentile=50)
    vp = compute_valley_metrics(z_test, z_pred_phy, valley_percentile=50)
    print(f"{'Valley MAPE 后50%':<20} {vb['Valley_MAPE_50%']:<15.2f} "
          f"{vp['Valley_MAPE_50%']:<15.2f} "
          f"{(vp['Valley_MAPE_50%']-vb['Valley_MAPE_50%'])/vb['Valley_MAPE_50%']*100:+.1f}%")


if __name__ == "__main__":
    batch_test()
    # 取消下行注释可做单文件 Peak MAPE 对比
    # compare_peak_mape("DP_right0.csv")
