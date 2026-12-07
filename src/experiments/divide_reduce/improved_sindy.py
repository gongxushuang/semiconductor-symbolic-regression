"""
improved_sindy.py
面向半导体掺杂浓度尖峰数据的 Physics-informed Divide-and-Reduce Symbolic Regression

核心：
1. 物理函数库：polynomial + erf/erfc + exponential/Gaussian
2. Robust/weighted STLSQ：提高尖峰区域权重
3. Divide-and-Reduce：global/base + peak residual
4. Gaussian gate：让局部尖峰修正只作用于尖峰附近
5. Batch symbolic regression：多个随机 batch 独立搜索，再进行候选筛选
6. 多目标选择：MAPE + Peak MAPE + RMSE + 稀疏度 + 物理惩罚
7. Ablation study：baseline / library / weighted / divide-reduce
8. 输出公式、指标、批量汇总和预测 CSV

数据要求：
CSV 前三列默认为 x, y, z；如果有列名 x/y/z，也会优先使用。
"""

import os
import time
import json
import math
import warnings
import numpy as np
import pandas as pd

from func_load_data import func_load_data
from scipy.special import erf, erfc
from scipy.optimize import lsq_linear
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")


# ============================================================
# 0. 配置
# ============================================================

CONFIG = {
    "data_dir": ".",
    "file_prefix": "DP_right",
    "file_suffix": ".csv",
    "indices": range(0, 9),

    # 每个文件训练使用的总样本数
    "sample_size": 30000,

    # batch 数量；如果想先快速测试，设成 3
    "n_batches": 5,
    "batch_size": 12000,

    # peak 定义
    "peak_quantile": 0.95,

    # STLSQ 候选 threshold
    "thresholds": [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2],

    # STLSQ 最大迭代
    "max_iter": 15,

    # ridge 稳定项
    "ridge_alpha": 1e-8,

    # 尖峰权重
    "peak_weight": 15.0,

    # 物理惩罚
    "negative_penalty": 5.0,
    "far_field_penalty": 1.0,

    # 公式中保留的最小系数
    "display_threshold": 1e-7,

    "random_state": 42,
}


# ============================================================
# 1. 数据读取
# ============================================================

def load_data(file_path, sample_size=None, random_state=42):
    # 直接复用 func_load_data，兼容 Excel 和 逗号/空格分隔的 CSV
    raw, norm, params = func_load_data(file_path, sheet_name=None)
    x = raw['x']
    y = raw['y']
    z = raw['z']

    # 采样逻辑
    if sample_size is not None and len(z) > sample_size:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(len(z), sample_size, replace=False)
        x, y, z = x[idx], y[idx], z[idx]

    X = np.column_stack([x, y])
    return X, z.astype(float)


# ============================================================
# 2. 归一化
# ============================================================

class MinMaxScaler2D:
    def fit(self, X, z):
        self.x_min = X.min(axis=0)
        self.x_range = X.max(axis=0) - self.x_min
        self.x_range[self.x_range == 0] = 1.0

        self.z_min = float(np.min(z))
        self.z_range = float(np.max(z) - self.z_min)
        if self.z_range == 0:
            self.z_range = 1.0

        return self

    def transform_X(self, X):
        return (X - self.x_min) / self.x_range

    def transform_z(self, z):
        return (z - self.z_min) / self.z_range

    def inverse_z(self, zn):
        return zn * self.z_range + self.z_min


# ============================================================
# 3. 物理函数库
# ============================================================

def safe_exp(a):
    return np.exp(np.clip(a, -50.0, 50.0))


def build_library(X, mode="physical", gaussian_center=None):
    """
    mode:
        basic    : polynomial
        physical : polynomial + erf/erfc + exp/Gaussian
        peak     : physical + centered Gaussian peak terms
    """
    x = X[:, 0:1]
    y = X[:, 1:2]

    cols = []
    names = []

    def add(v, name):
        v = np.asarray(v, dtype=float)
        v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
        cols.append(v)
        names.append(name)

    add(np.ones_like(x), "1")
    add(x, "x")
    add(y, "y")
    add(x**2, "x^2")
    add(y**2, "y^2")
    add(x*y, "x*y")
    add(x**3, "x^3")
    add(y**3, "y^3")
    add(x**2*y, "x^2*y")
    add(x*y**2, "x*y^2")

    if mode in ("physical", "peak"):
        add(erf(x), "erf(x)")
        add(erf(y), "erf(y)")
        add(erfc(x), "erfc(x)")
        add(erfc(y), "erfc(y)")

        add(safe_exp(-x), "exp(-x)")
        add(safe_exp(-y), "exp(-y)")
        add(safe_exp(-x**2), "exp(-x^2)")
        add(safe_exp(-y**2), "exp(-y^2)")
        add(safe_exp(-(x**2 + y**2)), "exp(-(x^2+y^2))")

        add(erf(x) * safe_exp(-y**2), "erf(x)*exp(-y^2)")
        add(erf(y) * safe_exp(-x**2), "erf(y)*exp(-x^2)")
        add(erfc(x) * safe_exp(-y**2), "erfc(x)*exp(-y^2)")
        add(erfc(y) * safe_exp(-x**2), "erfc(y)*exp(-x^2)")

    if mode == "peak":
        if gaussian_center is None:
            gaussian_center = np.array([0.5, 0.5])

        cx, cy = gaussian_center

        dx = x - cx
        dy = y - cy

        # 【已修改】Gaussian 库瘦身：删掉 GaussianX/GaussianY，只保留 Gaussian2D
        for sigma in [0.05, 0.10, 0.20]:
            g = safe_exp(-(dx**2 + dy**2) / (2*sigma**2))
            add(g, f"Gaussian2D(s={sigma:.2f})")
            add(x*g, f"x*Gaussian2D(s={sigma:.2f})")
            add(y*g, f"y*Gaussian2D(s={sigma:.2f})")

    Theta = np.hstack(cols)

    # 防止数值异常
    Theta = np.nan_to_num(Theta, nan=0.0, posinf=1e10, neginf=-1e10)

    return Theta, names


# ============================================================
# 4. 特征标准化
# ============================================================

def normalize_library(Theta):
    scale = np.linalg.norm(Theta, axis=0)
    scale[scale < 1e-14] = 1.0
    return Theta / scale, scale


# ============================================================
# 5. 加权最小二乘
# ============================================================

def weighted_least_squares(Theta, z, weights, alpha=1e-8):
    """
    Ridge-stabilized weighted least squares.
    """
    w = np.sqrt(np.maximum(weights, 1e-12))

    A = Theta * w[:, None]
    b = z * w

    if alpha > 0:
        reg = math.sqrt(alpha) * np.eye(Theta.shape[1])
        A = np.vstack([A, reg])
        b = np.concatenate([b, np.zeros(Theta.shape[1])])

    result = lsq_linear(
        A,
        b,
        bounds=(-np.inf, np.inf),
        lsmr_tol="auto",
        verbose=0,
    )

    return result.x





def screen_library(Theta, names, z, max_terms=8):
    scores = []
    z_centered = z - np.mean(z)
    z_norm = np.linalg.norm(z_centered)
    for j in range(Theta.shape[1]):
        phi = Theta[:, j]
        phi_centered = phi - np.mean(phi)
        phi_norm = np.linalg.norm(phi_centered)
        if phi_norm < 1e-12:
            score = 0.0
        else:
            score = abs(np.dot(phi_centered, z_centered)) / (phi_norm * z_norm + 1e-12)
        scores.append(score)
    scores = np.asarray(scores)
    selected = set([i for i, name in enumerate(names) if name == "1"])
    order = np.argsort(scores)[::-1]
    for idx in order:
        if idx not in selected:
            selected.add(idx)
        if len(selected) >= max_terms:
            break
    selected = sorted(selected)
    Theta_new = Theta[:, selected]
    names_new = [names[i] for i in selected]
    return Theta_new, names_new, selected, scores[selected]



# ============================================================
# 6. Weighted STLSQ
# ============================================================

def stlsq(Theta, z, weights=None, threshold=1e-3,
          max_iter=15, ridge_alpha=1e-8):

    n, p = Theta.shape

    if weights is None:
        weights = np.ones(n)

    # 列标准化
    Theta_n, scale = normalize_library(Theta)

    coef_n = weighted_least_squares(
        Theta_n, z, weights, alpha=ridge_alpha
    )

    for _ in range(max_iter):
        small = np.abs(coef_n) < threshold

        if np.all(small):
            # 保留最大项，避免模型退化成 0
            idx = int(np.argmax(np.abs(coef_n)))
            small[idx] = False

        active = ~small

        coef_new = np.zeros_like(coef_n)

        coef_new[active] = weighted_least_squares(
            Theta_n[:, active],
            z,
            weights,
            alpha=ridge_alpha
        )

        if np.linalg.norm(coef_new - coef_n) < 1e-9:
            coef_n = coef_new
            break

        coef_n = coef_new

    # 还原列尺度
    coef = coef_n / scale

    return coef


# ============================================================
# 7. Peak detection
# ============================================================

def detect_peak(z, quantile=0.95):
    threshold = np.quantile(z, quantile)
    peak_mask = z >= threshold

    # 避免极端情况下 peak 太少
    if np.sum(peak_mask) < 20:
        top_k = min(100, len(z))
        idx = np.argsort(z)[-top_k:]
        peak_mask[:] = False
        peak_mask[idx] = True

    return peak_mask, threshold


def estimate_peak_center(X, peak_mask):
    xp = X[peak_mask]
    if len(xp) == 0:
        return np.mean(X, axis=0)
    return np.average(xp, axis=0)


# ============================================================
# 8. 指标
# ============================================================

def compute_metrics(z_true, z_pred, peak_mask=None):
    z_true = np.asarray(z_true).flatten()
    z_pred = np.asarray(z_pred).flatten()
    err = z_true - z_pred
    abs_err = np.abs(err)
    rmse = np.sqrt(np.mean(err ** 2))
    mae = np.mean(abs_err)
    ss_res = np.sum(err ** 2)
    ss_tot = np.sum((z_true - np.mean(z_true)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    eps = 1e-12
    raw_relative_error = abs_err / (np.abs(z_true) + eps)
    raw_mape = np.mean(raw_relative_error) * 100

    positive_values = np.abs(z_true)
    scale = np.percentile(positive_values, 5)
    scale = max(scale, 1e-8 * np.max(positive_values))
    denominator = np.maximum(np.abs(z_true), scale)
    safe_relative_error = abs_err / denominator
    safe_mape = np.mean(safe_relative_error) * 100

    valid_mask = np.abs(z_true) >= scale
    if np.any(valid_mask):
        filtered_mape = np.mean(abs_err[valid_mask] / np.abs(z_true[valid_mask])) * 100
    else:
        filtered_mape = safe_mape

    if peak_mask is not None and np.any(peak_mask):
        peak_true = z_true[peak_mask]
        peak_pred = z_pred[peak_mask]
        peak_error = np.abs(peak_true - peak_pred)
        peak_denominator = np.maximum(np.abs(peak_true), scale)
        peak_mape = np.mean(peak_error / peak_denominator) * 100
        peak_mae = np.mean(peak_error)
    else:
        peak_mape = np.nan
        peak_mae = np.nan

    max_abs = np.max(abs_err)
    max_rel = np.max(safe_relative_error) * 100

    return {
        "R2": r2, "RMSE": rmse, "MAE": mae,
        "Raw_MAPE": raw_mape, "MAPE": safe_mape, "Filtered_MAPE": filtered_mape,
        "Peak_MAPE": peak_mape, "Peak_MAE": peak_mae,
        "Max_Abs_Error": max_abs, "Max_Rel_Error": max_rel
    }

# ============================================================
# 9. 物理评分
# ============================================================

def physics_penalty(z_pred, X, peak_center=None):
    """
    不把物理约束硬塞进线性求解，而是在候选公式筛选阶段加入：
    1. 非负性惩罚
    2. 远离 peak 后不应出现大量异常大值的惩罚
    """
    z_pred = np.asarray(z_pred)

    negative_ratio = np.mean(z_pred < 0)

    penalty_negative = negative_ratio * 100.0

    if peak_center is None:
        far_penalty = 0.0
    else:
        dist = np.linalg.norm(X - peak_center[None, :], axis=1)
        far_mask = dist > np.quantile(dist, 0.75)

        if np.any(far_mask):
            far_scale = np.percentile(np.abs(z_pred), 90) + 1e-12
            far_bad = np.mean(np.maximum(np.abs(z_pred[far_mask]) - far_scale, 0))
            far_penalty = far_bad / (far_scale + 1e-12)
        else:
            far_penalty = 0.0

    return penalty_negative + far_penalty


# ============================================================
# 10. 表达式
# ============================================================

def expression_string(coeffs, names, threshold=1e-7):
    terms = []

    for c, name in zip(coeffs, names):
        if abs(c) <= threshold:
            continue

        if name == "1":
            terms.append(f"{c:.8e}")
        else:
            terms.append(f"({c:.8e})*{name}")

    if not terms:
        return "0"

    expr = " + ".join(terms)
    return expr.replace("+ (-", "- (")


def count_nonzero(coeffs, threshold=1e-7):
    return int(np.sum(np.abs(coeffs) > threshold))


# ============================================================
# 11. 单模型训练 + 自动 threshold 选择
# ============================================================

def fit_sparse_model(
        X_train,
        z_train,
        X_val,
        z_val,
        library_mode,
        weights_train,
        peak_center,
        thresholds,
        max_iter,
        ridge_alpha,
):
    # 构建原始函数库
    Theta_train, names = build_library(X_train, mode=library_mode, gaussian_center=peak_center)

    # 使用 screen_library 筛选相关特征（保留前12个）
    Theta_train, names, selected, screening_scores = screen_library(Theta_train, names, z_train, max_terms=12)

    # 验证集也要使用相同的特征列
    Theta_val_full, _ = build_library(X_val, mode=library_mode, gaussian_center=peak_center)
    Theta_val = Theta_val_full[:, selected]

    best = None

    for threshold in thresholds:

        coef = stlsq(
            Theta_train,
            z_train,
            weights=weights_train,
            threshold=threshold,
            max_iter=max_iter,
            ridge_alpha=ridge_alpha
        )

        pred = Theta_val @ coef

        peak_mask_val, _ = detect_peak(z_val, CONFIG["peak_quantile"])

        metrics = compute_metrics(
            z_val,
            pred,
            peak_mask=peak_mask_val
        )

        penalty = physics_penalty(
            pred,
            X_val,
            peak_center=peak_center
        )

        complexity = count_nonzero(coef)

        # 【已修改】ChatGPT Step 5: 增加复杂度惩罚，降低Peak MAPE权重
        score = (
                0.45 * metrics["Peak_MAPE"]
                + 0.30 * metrics["MAPE"]
                + 0.15 * complexity
                + 0.10 * penalty
        )

        candidate = {
            "coef": coef,
            "names": names,
            "selected": selected,
            "threshold": threshold,
            "metrics": metrics,
            "score": score,
            "complexity": complexity,
            "penalty": penalty,
        }

        if best is None or score < best["score"]:
            best = candidate

    return best


# ============================================================
# 12. Divide-and-Reduce
# ============================================================

def fit_divide_reduce(X_train, z_train, X_val, z_val, config):
    """
    第一层：
        global/base model

    第二层：
        peak residual model

    最终：
        z_hat = base + gate * correction

    gate 为固定 Gaussian，
    使 correction 主要作用于尖峰区域。
    """

    peak_mask_train, peak_threshold = detect_peak(
        z_train,
        config["peak_quantile"]
    )

    peak_mask_val, _ = detect_peak(
        z_val,
        config["peak_quantile"]
    )

    peak_center = estimate_peak_center(
        X_train,
        peak_mask_train
    )

    # --------------------------------------------------------
    # A. Base model
    # --------------------------------------------------------

    weights_base = np.ones(len(z_train))

    weights_base[peak_mask_train] = config["peak_weight"] * 0.5

    base = fit_sparse_model(
        X_train,
        z_train,
        X_val,
        z_val,
        library_mode="physical",
        weights_train=weights_base,
        peak_center=peak_center,
        thresholds=config["thresholds"],
        max_iter=config["max_iter"],
        ridge_alpha=config["ridge_alpha"]
    )

    Theta_train_base, _ = build_library(
        X_train,
        mode="physical",
        gaussian_center=peak_center
    )
    Theta_train_base = Theta_train_base[:, base["selected"]]

    Theta_val_base, _ = build_library(
        X_val,
        mode="physical",
        gaussian_center=peak_center
    )
    Theta_val_base = Theta_val_base[:, base["selected"]]

    base_train = Theta_train_base @ base["coef"]
    base_val = Theta_val_base @ base["coef"]

    # --------------------------------------------------------
    # B. Residual
    # --------------------------------------------------------

    residual_train = z_train - base_train
    residual_val = z_val - base_val

    residual_weights = np.ones(len(z_train)) * 0.25
    residual_weights[peak_mask_train] = config["peak_weight"]

    peak_model = fit_sparse_model(
        X_train,
        residual_train,
        X_val,
        residual_val,
        library_mode="peak",
        weights_train=residual_weights,
        peak_center=peak_center,
        thresholds=config["thresholds"],
        max_iter=config["max_iter"],
        ridge_alpha=config["ridge_alpha"]
    )

    Theta_train_peak, _ = build_library(
        X_train,
        mode="peak",
        gaussian_center=peak_center
    )
    Theta_train_peak = Theta_train_peak[:, peak_model["selected"]]

    Theta_val_peak, _ = build_library(
        X_val,
        mode="peak",
        gaussian_center=peak_center
    )
    Theta_val_peak = Theta_val_peak[:, peak_model["selected"]]

    residual_pred_train = Theta_train_peak @ peak_model["coef"]
    residual_pred_val = Theta_val_peak @ peak_model["coef"]

    # --------------------------------------------------------
    # C. Gaussian gate
    # --------------------------------------------------------

    dist2_val = np.sum(
        (X_val - peak_center[None, :])**2,
        axis=1
    )

    dist2_train = np.sum(
        (X_train - peak_center[None, :])**2,
        axis=1
    )

    peak_dist = np.sqrt(dist2_train[peak_mask_train])

    if len(peak_dist) > 0:
        sigma_gate = max(
            np.median(peak_dist) * 2.0,
            0.03
        )
    else:
        sigma_gate = 0.1

    gate_train = np.exp(
        -dist2_train / (2*sigma_gate**2)
    )

    gate_val = np.exp(
        -dist2_val / (2*sigma_gate**2)
    )

    final_val = base_val + gate_val * residual_pred_val

    metrics = compute_metrics(
        z_val,
        final_val,
        peak_mask=peak_mask_val
    )

    penalty = physics_penalty(
        final_val,
        X_val,
        peak_center=peak_center
    )

    # 【已修改】ChatGPT Step 5: 增加复杂度惩罚，降低Peak MAPE权重
    score = (
        0.45 * metrics["Peak_MAPE"]
        + 0.30 * metrics["MAPE"]
        + 0.15 * (
            base["complexity"] +
            peak_model["complexity"]
        )
        + 0.10 * penalty
    )

    return {
        "base": base,
        "peak": peak_model,
        "peak_center": peak_center,
        "peak_threshold": peak_threshold,
        "sigma_gate": sigma_gate,
        "metrics": metrics,
        "score": score,
        "peak_mask_val": peak_mask_val,
        "final_pred_val": final_val,
    }


# ============================================================
# 13. 生成可读公式
# ============================================================

def divide_reduce_expression(result):
    base_expr = expression_string(
        result["base"]["coef"],
        result["base"]["names"],
        CONFIG["display_threshold"]
    )

    peak_expr = expression_string(
        result["peak"]["coef"],
        result["peak"]["names"],
        CONFIG["display_threshold"]
    )

    cx, cy = result["peak_center"]
    sigma = result["sigma_gate"]

    gate = (
        f"exp(-((x-{cx:.6f})^2+(y-{cy:.6f})^2)"
        f"/(2*{sigma:.6f}^2))"
    )

    return (
        "z = [BASE] + [" + gate + "]*[PEAK_RESIDUAL]\n\n"
        "BASE = " + base_expr + "\n\n"
        "PEAK_RESIDUAL = " + peak_expr
    )


# ============================================================
# 14. Ablation Study
# ============================================================

def run_ablation(X_train, z_train, X_val, z_val, config):

    results = []

    peak_mask_train, _ = detect_peak(
        z_train,
        config["peak_quantile"]
    )

    peak_center = estimate_peak_center(
        X_train,
        peak_mask_train
    )

    # --------------------------------------------------------
    # A: Basic SINDy
    # --------------------------------------------------------

    basic_weights = np.ones(len(z_train))

    basic = fit_sparse_model(
        X_train,
        z_train,
        X_val,
        z_val,
        library_mode="basic",
        weights_train=basic_weights,
        peak_center=peak_center,
        thresholds=config["thresholds"],
        max_iter=config["max_iter"],
        ridge_alpha=config["ridge_alpha"]
    )

    results.append({
        "method": "A_Baseline",
        **basic["metrics"],
        "score": basic["score"],
        "complexity": basic["complexity"],
        "expression": expression_string(
            basic["coef"],
            basic["names"],
            config["display_threshold"]
        )
    })

    # --------------------------------------------------------
    # B: Physical Library
    # --------------------------------------------------------

    physical_weights = np.ones(len(z_train))

    physical = fit_sparse_model(
        X_train,
        z_train,
        X_val,
        z_val,
        library_mode="physical",
        weights_train=physical_weights,
        peak_center=peak_center,
        thresholds=config["thresholds"],
        max_iter=config["max_iter"],
        ridge_alpha=config["ridge_alpha"]
    )

    results.append({
        "method": "B_Physical_Library",
        **physical["metrics"],
        "score": physical["score"],
        "complexity": physical["complexity"],
        "expression": expression_string(
            physical["coef"],
            physical["names"],
            config["display_threshold"]
        )
    })

    # --------------------------------------------------------
    # C: Physical + Peak Weight
    # --------------------------------------------------------

    weighted = fit_sparse_model(
        X_train,
        z_train,
        X_val,
        z_val,
        library_mode="physical",
        weights_train=np.where(
            peak_mask_train,
            config["peak_weight"],
            1.0
        ),
        peak_center=peak_center,
        thresholds=config["thresholds"],
        max_iter=config["max_iter"],
        ridge_alpha=config["ridge_alpha"]
    )

    results.append({
        "method": "C_Physical_PeakWeighted",
        **weighted["metrics"],
        "score": weighted["score"],
        "complexity": weighted["complexity"],
        "expression": expression_string(
            weighted["coef"],
            weighted["names"],
            config["display_threshold"]
        )
    })

    # --------------------------------------------------------
    # D: Divide-and-Reduce
    # --------------------------------------------------------

    dr = fit_divide_reduce(
        X_train,
        z_train,
        X_val,
        z_val,
        config
    )

    results.append({
        "method": "D_Divide_Reduce",
        **dr["metrics"],
        "score": dr["score"],
        "complexity": (
            dr["base"]["complexity"]
            + dr["peak"]["complexity"]
        ),
        "expression": divide_reduce_expression(dr)
    })

    return results


# ============================================================
# 15. Batch Symbolic Regression
# ============================================================

def run_batch_search(X, z, config):
    """
    多个随机 batch 搜索：
    每个 batch 独立做 Divide-and-Reduce，
    最后在统一 validation set 上比较。
    """

    rng = np.random.default_rng(config["random_state"])

    X_train_full, X_test, z_train_full, z_test = train_test_split(
        X,
        z,
        test_size=0.2,
        random_state=config["random_state"]
    )

    candidates = []

    batch_size = min(
        config["batch_size"],
        len(X_train_full)
    )

    for b in range(config["n_batches"]):

        if len(X_train_full) <= batch_size:
            idx = np.arange(len(X_train_full))
        else:
            idx = rng.choice(
                len(X_train_full),
                batch_size,
                replace=False
            )

        X_batch = X_train_full[idx]
        z_batch = z_train_full[idx]

        X_tr, X_val, z_tr, z_val = train_test_split(
            X_batch,
            z_batch,
            test_size=0.2,
            random_state=config["random_state"] + b
        )

        start = time.time()

        dr = fit_divide_reduce(
            X_tr,
            z_tr,
            X_val,
            z_val,
            config
        )

        elapsed = time.time() - start

        # 在统一测试集上评价
        peak_center = dr["peak_center"]

        Theta_base_test, _ = build_library(
            X_test,
            mode="physical",
            gaussian_center=peak_center
        )

        Theta_peak_test, _ = build_library(
            X_test,
            mode="peak",
            gaussian_center=peak_center
        )

        # 【必须加的修复】—— 强制使用筛选后的列，否则维度不匹配报错
        Theta_base_test = Theta_base_test[:, dr["base"]["selected"]]
        Theta_peak_test = Theta_peak_test[:, dr["peak"]["selected"]]

        base_test = Theta_base_test @ dr["base"]["coef"]
        residual_test = Theta_peak_test @ dr["peak"]["coef"]

        dist2 = np.sum(
            (X_test - peak_center[None, :])**2,
            axis=1
        )

        gate = np.exp(
            -dist2 / (2*dr["sigma_gate"]**2)
        )

        pred_test = base_test + gate * residual_test

        peak_mask_test, _ = detect_peak(
            z_test,
            config["peak_quantile"]
        )

        metrics_test = compute_metrics(
            z_test,
            pred_test,
            peak_mask_test
        )

        candidates.append({
            "batch": b + 1,
            "model": dr,
            "metrics": metrics_test,
            "time": elapsed,
        })

        print(
            f"  Batch {b+1}: "
            f"MAPE={metrics_test['MAPE']:.4f}, "
            f"Peak MAPE={metrics_test['Peak_MAPE']:.4f}, "
            f"R2={metrics_test['R2']:.6f}"
        )

    candidates.sort(
        key=lambda item: (
            item["metrics"]["Peak_MAPE"],
            item["metrics"]["MAPE"]
        )
    )

    return candidates, X_test, z_test


# ============================================================
# 16. 保存结果
# ============================================================

def save_ablation(results, output_dir, file_stem):
    os.makedirs(output_dir, exist_ok=True)

    rows = []

    for r in results:
        row = {
            "method": r["method"],
            "R2": r["R2"],
            "RMSE": r["RMSE"],
            "MAE": r["MAE"],
            "MAPE": r["MAPE"],
            "Peak_MAPE": r["Peak_MAPE"],
            "Peak_MAE": r["Peak_MAE"],
            "Max_Abs_Error": r["Max_Abs_Error"],
            "Max_Rel_Error": r["Max_Rel_Error"],
            "score": r["score"],
            "complexity": r["complexity"],
            "expression": r["expression"],
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    path = os.path.join(
        output_dir,
        f"{file_stem}_ablation.csv"
    )
    df.to_csv(path, index=False, encoding="utf-8-sig")

    return path


def save_candidate(candidate, output_dir, file_stem):
    model = candidate["model"]

    result = {
        "batch": candidate["batch"],
        "metrics": candidate["metrics"],
        "time_seconds": candidate["time"],
        "peak_center": model["peak_center"].tolist(),
        "peak_threshold_normalized": model["peak_threshold"],
        "sigma_gate": model["sigma_gate"],
        "expression": divide_reduce_expression(model),
    }

    path = os.path.join(
        output_dir,
        f"{file_stem}_best_model.json"
    )

    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    return path


# ============================================================
# 17. 单文件完整流程
# ============================================================

def process_one_file(file_path, config):

    print("\n" + "=" * 80)
    print("处理:", os.path.basename(file_path))
    print("=" * 80)

    X, z = load_data(
        file_path,
        sample_size=config["sample_size"],
        random_state=config["random_state"]
    )

    print("有效样本:", len(z))
    print("z min:", np.min(z))
    print("z max:", np.max(z))

    # --------------------------------------------------------
    # Normalize
    # --------------------------------------------------------

    scaler = MinMaxScaler2D().fit(X, z)

    Xn = scaler.transform_X(X)
    zn = scaler.transform_z(z)

    # --------------------------------------------------------
    # Ablation
    # --------------------------------------------------------

    X_train, X_test, z_train, z_test = train_test_split(
        Xn,
        zn,
        test_size=0.2,
        random_state=config["random_state"]
    )

    print("\n[1] Ablation Study")

    start = time.time()

    ablation_results = run_ablation(
        X_train,
        z_train,
        X_test,
        z_test,
        config
    )

    ablation_time = time.time() - start

    for r in ablation_results:
        print(
            f"{r['method']:25s} "
            f"R2={r['R2']:.6f} "
            f"MAPE={r['MAPE']:.4f} "
            f"Peak_MAPE={r['Peak_MAPE']:.4f}"
        )

    # --------------------------------------------------------
    # Batch
    # --------------------------------------------------------

    print("\n[2] Batch Divide-and-Reduce")

    candidates, X_test2, z_test2 = run_batch_search(
        Xn,
        zn,
        config
    )

    best = candidates[0]

    print("\n最佳 Batch:")
    print("Batch =", best["batch"])
    print("R2 =", best["metrics"]["R2"])
    print("MAPE =", best["metrics"]["MAPE"])
    print("Peak MAPE =", best["metrics"]["Peak_MAPE"])

    print("\n最佳公式:")
    print(divide_reduce_expression(best["model"]))

    # --------------------------------------------------------
    # 转回原始物理量
    # --------------------------------------------------------

    model = best["model"]

    peak_center = model["peak_center"]

    Theta_base_test, _ = build_library(
        X_test2,
        mode="physical",
        gaussian_center=peak_center
    )

    Theta_peak_test, _ = build_library(
        X_test2,
        mode="peak",
        gaussian_center=peak_center
    )

    # 【关键修复】使用筛选后的列索引，防止维度不匹配报错
    Theta_base_test = Theta_base_test[:, model["base"]["selected"]]
    Theta_peak_test = Theta_peak_test[:, model["peak"]["selected"]]

    base_test = Theta_base_test @ model["base"]["coef"]
    residual_test = Theta_peak_test @ model["peak"]["coef"]

    dist2 = np.sum(
        (X_test2 - peak_center[None, :])**2,
        axis=1
    )

    gate = np.exp(
        -dist2 / (2*model["sigma_gate"]**2)
    )

    pred_norm = base_test + gate * residual_test

    z_test_original = scaler.inverse_z(z_test2)
    pred_original = scaler.inverse_z(pred_norm)

    peak_mask_original, _ = detect_peak(
        z_test_original,
        config["peak_quantile"]
    )

    original_metrics = compute_metrics(
        z_test_original,
        pred_original,
        peak_mask_original
    )

    print("\n原始物理量尺度测试结果:")
    for k, v in original_metrics.items():
        print(f"{k:18s}: {v:.8e}")

    # --------------------------------------------------------
    # 输出
    # --------------------------------------------------------

    output_dir = os.path.join(
        config["data_dir"],
        "sindy_improved_results"
    )

    os.makedirs(output_dir, exist_ok=True)

    stem = os.path.splitext(
        os.path.basename(file_path)
    )[0]

    ablation_path = save_ablation(
        ablation_results,
        output_dir,
        stem
    )

    best_path = save_candidate(
        best,
        output_dir,
        stem
    )

    prediction_path = os.path.join(
        output_dir,
        f"{stem}_prediction.csv"
    )

    pd.DataFrame({
        "x_norm": X_test2[:, 0],
        "y_norm": X_test2[:, 1],
        "z_true": z_test_original,
        "z_pred": pred_original,
        "abs_error": np.abs(
            z_test_original - pred_original
        ),
        "relative_error": np.abs(
            z_test_original - pred_original
        ) / (np.abs(z_test_original) + 1e-12),
        "is_peak": peak_mask_original.astype(int),
    }).to_csv(
        prediction_path,
        index=False,
        encoding="utf-8-sig"
    )

    return {
        "file": os.path.basename(file_path),
        "ablation": ablation_results,
        "best_batch": best["batch"],
        "normalized_metrics": best["metrics"],
        "original_metrics": original_metrics,
        "expression": divide_reduce_expression(model),
        "ablation_time": ablation_time,
        "batch_time": sum(c["time"] for c in candidates),
        "ablation_path": ablation_path,
        "best_model_path": best_path,
        "prediction_path": prediction_path,
    }


# ============================================================
# 18. 主程序
# ============================================================

def main():

    print("=" * 80)
    print("Physics-informed Divide-and-Reduce SINDy")
    print("Semiconductor Peak-aware Symbolic Regression")
    print("=" * 80)

    results = []

    for idx in CONFIG["indices"]:

        file_name = (
            f"{CONFIG['file_prefix']}"
            f"{idx}"
            f"{CONFIG['file_suffix']}"
        )

        file_path = os.path.join(
            CONFIG["data_dir"],
            file_name
        )

        if not os.path.exists(file_path):
            print("跳过，不存在:", file_path)
            continue

        try:
            result = process_one_file(
                file_path,
                CONFIG
            )
            results.append(result)

        except Exception as e:
            print(
                f"\n处理 {file_name} 失败: {e}"
            )
            import traceback
            traceback.print_exc()

    # --------------------------------------------------------
    # 总汇总
    # --------------------------------------------------------

    if not results:
        print("没有成功处理任何数据。")
        return

    rows = []

    for r in results:
        m = r["original_metrics"]

        rows.append({
            "file": r["file"],
            "best_batch": r["best_batch"],
            "R2": m["R2"],
            "RMSE": m["RMSE"],
            "MAE": m["MAE"],
            "MAPE": m["MAPE"],
            "Peak_MAPE": m["Peak_MAPE"],
            "Peak_MAE": m["Peak_MAE"],
            "Max_Abs_Error": m["Max_Abs_Error"],
            "Max_Rel_Error": m["Max_Rel_Error"],
            "expression": r["expression"],
            "ablation_time": r["ablation_time"],
            "batch_time": r["batch_time"],
        })

    df = pd.DataFrame(rows)

    output_dir = os.path.join(
        CONFIG["data_dir"],
        "sindy_improved_results"
    )

    os.makedirs(output_dir, exist_ok=True)

    summary_path = os.path.join(
        output_dir,
        "sindy_improved_summary.csv"
    )

    df.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 80)
    print("最终汇总")
    print("=" * 80)

    print(
        df[
            [
                "file",
                "R2",
                "MAPE",
                "Peak_MAPE",
                "Max_Rel_Error"
            ]
        ].to_string(index=False)
    )

    print("\n汇总文件:", summary_path)


if __name__ == "__main__":
    main()
