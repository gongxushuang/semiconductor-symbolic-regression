"""
加权非负矩阵分解 (WNMF):  z - z_floor ≈ Σ_{k=1..K} u_k(y)·v_k(x),  u,v >= 0
   权重 w = 1/z²  (直接优化相对误差)
   乘性更新规则 (Lee-Seung 加权版)
"""
import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grid import load_grid
import physindy_v4 as V4
def wnmf(A,W,K,n_iter=800,seed=0,tol=1e-11):
    ny,nx=A.shape; rng=np.random.default_rng(seed)
    U=np.abs(rng.normal(0,1,(ny,K)))+0.5
    V=np.abs(rng.normal(0,1,(nx,K)))+0.5
    prev=None
    for it in range(n_iter):
        P=U@V.T; WA=W*A; WP=W*P
        U*= (WA@V)/ (WP@V+1e-300); U=np.maximum(U,1e-15)
        P=U@V.T; WP=W*P
        V*= ((U.T@WA).T/ (U.T@WP).T+0)[0:0] if False else (U.T@WA).T/((U.T@WP).T+1e-300)
        V=np.maximum(V,1e-15)
        if it%40==0:
            e=np.sum(W*(A-U@V.T)**2)
            if prev is not None and abs(prev-e)<tol*max(e,1e-30): break
            prev=e
    return U,V
def run(path,tag,Ks=(1,2,3,4,5,6,8,10)):
    ux,uy,Z=load_grid(path); G=np.isfinite(Z)
    zf=np.nanmin(Z)*0.99
    A=np.where(G,np.maximum(Z-zf,0),0.0);  A=A/A.max()
    W=np.where(G,1.0/np.maximum(Z,1e-30)**2,0.0); W=W/np.median(W[G])
    z=Z[G]; z5=np.argsort(z)[-max(1,int(len(z)*0.05)):]
    for K in Ks:
        U,V=wnmf(A,W,K)
        pred=(U@V.T)* (np.nanmax(Z)-zf) + zf
        p=np.maximum(pred[G],0); r=np.abs((z-p)/z)
        print(f"  K={K:2d}:  MAPE={r.mean()*100:7.2f}%   Peak5%={r[z5].mean()*100:7.2f}%   Valley50%={r[np.argsort(z)[:len(z)//2]].mean()*100:7.2f}%   负值={int((pred<-1e-6*np.nanmax(Z)).sum())}")
if __name__=='__main__':
    base=os.environ.get("BNU_SOI_DIR", "/Users/gxs/Desktop/未命名文件夹/BNU_SOI")
    for f,t in [('PXB/PXB_left-2_right2.0.csv','PXB L=-2 R=2.0'),
                ('PXP/PXP_left-2_right4.csv','PXP L=-2 R=4'),
                ('DP/DP_right7.csv','DP right=7'),('DN/DN_left-1.csv','DN left=-1')]:
        print(f"\n{'='*72}\n{t}   [WNMF: z-zf = sum_k u_k(y)v_k(x), u,v>=0]")
        run(f'{base}/{f}',t)
