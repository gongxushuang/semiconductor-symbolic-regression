# -*- coding: utf-8 -*-
"""传统 SINDy（多项式库）vs 物理模型：空间外推对比"""
import numpy as np, sys
sys.path.insert(0, '.')
import traditional_sindy as T
from scipy.special import erfc
from scipy.optimize import least_squares

def dex(a, b): return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))

X, z = T.load_data('DP_right1.csv', sample_size=None)
y = X[:, 1]
tr, te = y <= 14.0, y > 14.0
Xtr, Xte, ztr, zte = X[tr], X[te], z[tr], z[te]

# ---- 模型 A：poly5e，归一化用训练集范围（部署时的真实情形）----
lo, hi = Xtr.min(axis=0), Xtr.max(axis=0); span = np.where(hi-lo==0, 1, hi-lo)
def norm(A): return 2.0*(A-lo)/span - 1.0
Th_tr, names = T.library(norm(Xtr), 'poly5e')
Th_te, _ = T.library(norm(Xte), 'poly5e')
ytr = T.signed_log(ztr)
# 阈值在训练集内用 5 折挑太小，这里直接扫一遍取训练误差最小
best = (np.inf, None)
for th in np.logspace(-8, 0, 25):
    xi = T.stlsq(Th_tr, ytr, th)
    e = np.mean((Th_tr @ xi - ytr)**2)
    if e < best[0]: best = (e, th, xi)
_, th, xi = best
pred_poly = np.maximum(T.signed_log_inv(Th_te @ xi), 0)
dz_poly = dex(np.log10(np.maximum(zte,1)), np.log10(np.maximum(pred_poly,1)))

# ---- 模型 B：物理 erfc（本底给定 1e10）----
zbg = 1e10
def resid(p):
    C, u0, L = 10**p[0], p[1], 10**p[2]
    return np.log10(np.maximum(zbg + C*erfc((Xtr[:,1]-u0)/L), 1e-30)) - np.log10(np.maximum(ztr,1))
from scipy.optimize import least_squares
best = None
for u0g in (5, 10, 15):
    for Lg in (3, 8, 20):
        r = least_squares(resid, [np.log10(5e15), u0g, np.log10(Lg)],
                          bounds=([0, -20, np.log10(0.2)], [20, 40, np.log10(200)]),
                          max_nfev=4000, loss='soft_l1', f_scale=0.1)
        s = float(np.sum(r.fun**2))
        if best is None or s < best[0]: best = (s, r.x)
C, u0, L = 10**best[1][0], best[1][1], 10**best[1][2]
pred_phy = np.maximum(zbg + C*erfc((Xte[:,1]-u0)/L), 0)
dz_phy = dex(np.log10(np.maximum(zte,1)), np.log10(np.maximum(pred_phy,1)))

print(f"训练区 y<=14（{tr.sum()} 点）  测试区 y>14（{te.sum()} 点）")
print(f"poly5e : 项数={int((xi!=0).sum())}  L={'-':>6}   测试 dex={dz_poly:6.3f}  (≈{10**dz_poly:5.1f} 倍)")
print(f"物理 erfc: 项数=1        C={C:.2e} L={L:.2f}  测试 dex={dz_phy:6.3f}  (≈{10**dz_phy:5.1f} 倍)")
print(f"\n多项式在测试区的输入范围: y_norm ∈ [{norm(Xte).min():.2f}, {norm(Xte).max():.2f}]  （训练时只在 [-1,1]）")
