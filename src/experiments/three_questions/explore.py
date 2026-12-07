# -*- coding: utf-8 -*-
"""摸清四族数据的几何结构"""
import numpy as np, pandas as pd, os

BASE = "/Users/gxs/Desktop/未命名文件夹/BNU_SOI"

def load_grid(path):
    d = pd.read_csv(path, sep=r'\s+', header=None, engine='python')
    x = d[0].values.astype(float); y = d[1].values.astype(float); z = d[2].values.astype(float)
    ux = np.unique(x); uy = np.unique(y)
    Z = np.full((len(uy), len(ux)), np.nan)
    Z[np.searchsorted(uy, y), np.searchsorted(ux, x)] = z
    return ux, uy, Z

def prof_y(ux, uy, Z, xlo=1.0, xhi=3.0):
    m = (ux >= xlo) & (ux <= xhi)
    return np.nanmedian(np.log10(np.maximum(Z[:, m], 1)), axis=1)

def prof_x(ux, uy, Z, ylo, yhi):
    m = (uy >= ylo) & (uy <= yhi)
    return np.nanmedian(np.log10(np.maximum(Z[m, :], 1)), axis=0)

for fam, fn in [('DP', 'DP/DP_right1.csv'), ('DN', 'DN/DN_left-1.csv'),
                ('PXB', 'PXB/PXB_left-2_right2.0.csv'), ('PXP', 'PXP/PXP_left-2_right2.0.csv')]:
    ux, uy, Z = load_grid(os.path.join(BASE, fn))
    print("=" * 70)
    print(f"{fam}  {fn}  shape={Z.shape}  x:[{ux[0]},{ux[-1]}] step={ux[1]-ux[0]:.3f}"
          f"  y:[{uy[0]},{uy[-1]}] step={uy[1]-uy[0]:.2f}  NaN={np.isnan(Z).sum()}")
    py = prof_y(ux, uy, Z)
    print("  纵向剖面 log10z (每 3μm 取一点):")
    for yy in np.arange(uy[0], uy[-1] + 1e-9, 3.0):
        k = np.argmin(np.abs(uy - yy))
        print(f"    y={uy[k]:7.1f}  log10z={py[k]:7.3f}")
    # x 方向
    ylo, yhi = (uy.min(), uy.min() + 8) if fam in ('DP', 'DN') else (uy.min(), uy.min() + 8)
    px = prof_x(ux, uy, Z, ylo, yhi)
    print(f"  横向剖面 log10z (y∈[{ylo:.0f},{yhi:.0f}]):")
    for xx in [0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.5]:
        k = np.argmin(np.abs(ux - xx))
        print(f"    x={ux[k]:5.2f}  log10z={px[k]:7.3f}")
