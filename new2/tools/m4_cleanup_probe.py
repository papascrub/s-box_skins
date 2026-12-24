import sys; sys.path.insert(0,'/home/claude/render')
import skinlib as SL, numpy as np, uvrender as U; from PIL import Image; from scipy import ndimage as nd; from scipy.spatial import cKDTree
O='/home/claude/model/m4.obj'
pos,nrm,isl,cov,lo,hi=SL.texspace(O,'/home/claude/render/i_islands.png')
base=np.asarray(Image.open('/home/claude/kit/base/m4.png').convert('RGB').resize((1024,1024))).astype(float) if __import__('os').path.exists('/home/claude/kit/base/m4.png') else None
X,Y,Z=pos[...,0],pos[...,1],pos[...,2]; nx=np.abs(nrm[...,0])/np.maximum(np.linalg.norm(nrm,axis=-1),1e-9)
def view_isl(vw,box):   # islands seen in a box of the 1500 side view
    u,v,s,m=U.uvbuf(O,vw,1500); a,b,c,d=box; tx=(u[b:d,a:c]*1024).astype(int).clip(0,1023); ty=(v[b:d,a:c]*1024).astype(int).clip(0,1023); i=isl[ty,tx][m[b:d,a:c]]; k,n=np.unique(i,return_counts=True); return sorted(zip(n.tolist(),k.tolist()),reverse=True)
if __name__=='__main__':
    print('ranges',lo,hi); print('assist',view_isl('right',(930,120,1030,155))); print('recv up',view_isl('right',(700,80,900,105))); print('left up',view_isl('left',(480,630,820,700) if 0 else (480,85,820,150)))
    for i in (2,5,10,13,32,52,3,7,15,21,25,30,6,11,16,17,19,23,27,34,58,4,71):
        m=(isl==i)&cov; print(i,m.sum(),'x',X[m].min().round(),X[m].max().round(),'y',Y[m].min().round(),Y[m].max().round(),'z',Z[m].min().round(),Z[m].max().round(),'nx',nx[m].mean().round(2))
