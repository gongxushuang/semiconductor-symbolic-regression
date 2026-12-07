"""把规则网格数据重塑成 775x400 图像"""
import os
import numpy as np, pandas as pd
def load_grid(path):
    d=pd.read_csv(path,sep=r'\s+',header=None,engine='python')
    x=d[0].values.astype(float); y=d[1].values.astype(float); z=d[2].values.astype(float)
    ux=np.unique(x); uy=np.unique(y)
    ix=np.searchsorted(ux,x); iy=np.searchsorted(uy,y)
    Z=np.full((len(uy),len(ux)),np.nan)
    Z[iy,ix]=z
    return ux,uy,Z
if __name__=='__main__':
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    base=os.environ.get("BNU_SOI_DIR", "/Users/gxs/Desktop/未命名文件夹/BNU_SOI")
    fig,axes=plt.subplots(2,2,figsize=(17,10))
    for ax,(f,t) in zip(axes.ravel(),[('PXB/PXB_left-2_right2.0.csv','PXB_left-2_right2.0'),
                                       ('PXB/PXB_left-2_right-1.csv','PXB_left-2_right-1'),
                                       ('DP/DP_right7.csv','DP_right7'),('DN/DN_left-1.csv','DN_left-1')]):
        ux,uy,Z=load_grid(f'{base}/{f}')
        L=np.log10(np.maximum(Z,1))
        im=ax.imshow(L,origin='lower',aspect='auto',cmap='turbo',
                     extent=[ux[0],ux[-1],uy[0],uy[-1]])
        ax.set_title('%s   shape=%s   NaN=%d'%(t,Z.shape,np.isnan(Z).sum()))
        ax.set_xlabel('x'); ax.set_ylabel('y'); plt.colorbar(im,ax=ax)
    plt.tight_layout(); plt.savefig('grid_images.png',dpi=100)
    print('saved grid_images.png')
    ux,uy,Z=load_grid(f'{base}/PXB/PXB_left-2_right2.0.csv')
    print('网格形状',Z.shape,' 缺失点',np.isnan(Z).sum())
