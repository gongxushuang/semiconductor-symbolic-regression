# -*- coding: utf-8 -*-
import numpy as np, pandas as pd, os
BASE = "/Users/gxs/Desktop/未命名文件夹/BNU_SOI"

def load_grid(path):
    d = pd.read_csv(path, sep=r'\s+', header=None, engine='python')
    x = d[0].values.astype(float); y = d[1].values.astype(float); z = d[2].values.astype(float)
    ux = np.unique(x); uy = np.unique(y)
    Z = np.full((len(uy), len(ux)), np.nan)
    Z[np.searchsorted(uy, y), np.searchsorted(ux, x)] = z
    return ux, uy, Z

def logz(ux, uy, Z, x=None, y=None):
    if y is not None:
        k = np.argmin(np.abs(uy - y)); return ux, np.log10(np.maximum(Z[k, :], 1))
    if x is not None:
        k = np.argmin(np.abs(ux - x)); return uy, np.log10(np.maximum(Z[:, k], 1))

print("############ PXB_left-2_right2.0 ############")
ux, uy, Z = load_grid(f"{BASE}/PXB/PXB_left-2_right2.0.csv")
for y0 in [0, 2, 3, 4, 5, 8, 12, 16, 18, 19, 20]:
    _, v = logz(ux, uy, Z, y=y0)
    print(f"y={y0:5.1f}: " + " ".join(f"{v[np.argmin(np.abs(ux-x))]:6.2f}" for x in [0.3,0.8,1.2,1.6,2.0,2.4,3.0,4.0,5.0,6.0,7.9]))
print("      x=    0.30   0.80   1.20   1.60   2.00   2.40   3.00   4.00   5.00   6.00   7.90")
print()
print("纵向（在不同 x 处）:")
for x0 in [0.6, 1.5, 3.0, 5.0, 7.5]:
    _, v = logz(ux, uy, Z, x=x0)
    print(f"x={x0:4.1f}: " + " ".join(f"{v[np.argmin(np.abs(uy-y))]:6.2f}" for y in [-10,-5,0,2,3,4,6,10,14,17,18,19,20,22,26,29]))
print("      y=  " + " ".join(f"{y:6.0f}" for y in [-10,-5,0,2,3,4,6,10,14,17,18,19,20,22,26,29]))

print()
print("############ PXP_left-2_right2.0 ############")
ux, uy, Z = load_grid(f"{BASE}/PXP/PXP_left-2_right2.0.csv")
for y0 in [0, 3, 5, 8, 12, 16, 18, 19, 20, 22]:
    _, v = logz(ux, uy, Z, y=y0)
    print(f"y={y0:5.1f}: " + " ".join(f"{v[np.argmin(np.abs(ux-x))]:6.2f}" for x in [0.3,0.8,1.2,1.6,2.0,2.4,3.0,4.0,5.0,6.0,7.9]))
print()
print("############ DP_right1 纵向细节 ############")
ux, uy, Z = load_grid(f"{BASE}/DP/DP_right1.csv")
m = (ux >= 1.0) & (ux <= 3.0)
py = np.nanmedian(np.log10(np.maximum(Z[:, m], 1)), axis=1)
for y in np.arange(-10, 30.1, 2.0):
    k = np.argmin(np.abs(uy - y)); print(f"  y={uy[k]:6.1f} log10z={py[k]:7.3f}")
print("############ DN_left-1 纵向细节 ############")
ux, uy, Z = load_grid(f"{BASE}/DN/DN_left-1.csv")
m = (ux >= 1.0) & (ux <= 3.0)
py = np.nanmedian(np.log10(np.maximum(Z[:, m], 1)), axis=1)
for y in np.arange(-10, 30.1, 2.0):
    k = np.argmin(np.abs(uy - y)); print(f"  y={uy[k]:6.1f} log10z={py[k]:7.3f}")
