import sys; sys.path.insert(0,'/home/claude/vrf'); sys.path.insert(0,'/home/claude/render')
from pose import *; from PIL import Image, ImageDraw
def raster(meshes,W,H,cam):   # cam: verts -> (sx,sy,depth); returns id,u,v,shade
    zb=np.full((H,W),1e9); ID=np.full((H,W),-1); U=np.zeros((H,W)); Vv=np.zeros((H,W)); SH=np.zeros((H,W)); TR=np.full((H,W),-1)
    L=np.array([0.45,0.75,-0.55]); L/=np.linalg.norm(L)
    for k,(n,P,uv,F,m) in enumerate(meshes):
        sx,sy,dz=cam(P); 
        # smooth normals by position
        key=np.round(P,5); _,inv=np.unique(key,axis=0,return_inverse=True); inv=inv.ravel(); fn=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]); vn=np.zeros((inv.max()+1,3))
        for c in range(3): np.add.at(vn,inv[F[:,c]],fn)
        vn/=np.linalg.norm(vn,axis=1,keepdims=True)+1e-12; vn=vn[inv]
        for ti,(a,b,c) in enumerate(F):
            if min(dz[a],dz[b],dz[c])<0.02: continue
            x=sx[[a,b,c]]; y=sy[[a,b,c]]; xa,xb=int(max(0,x.min())),int(min(W-1,x.max()+1)); ya,yb=int(max(0,y.min())),int(min(H-1,y.max()+1))
            if xb<xa or yb<ya: continue
            den=(y[1]-y[2])*(x[0]-x[2])+(x[2]-x[1])*(y[0]-y[2])
            if abs(den)<1e-9: continue
            gx,gy=np.meshgrid(np.arange(xa,xb+1)+.5,np.arange(ya,yb+1)+.5)
            w0=((y[1]-y[2])*(gx-x[2])+(x[2]-x[1])*(gy-y[2]))/den; w1=((y[2]-y[0])*(gx-x[2])+(x[0]-x[2])*(gy-y[2]))/den; w2=1-w0-w1
            q=np.stack([w0/dz[a],w1/dz[b],w2/dz[c]]); s=q.sum(0); z=1/s; q=q*z
            M=(w0>=-1e-4)&(w1>=-1e-4)&(w2>=-1e-4)&(z<zb[ya:yb+1,xa:xb+1])
            if not M.any(): continue
            nn=q[0][...,None]*vn[a]+q[1][...,None]*vn[b]+q[2][...,None]*vn[c]; nn/=np.linalg.norm(nn,axis=-1,keepdims=True)+1e-9
            sh=0.42+0.62*np.clip(nn@L,0,1)
            for B,val in ((zb,z),(ID,k),(TR,ti),(SH,sh),(U,q[0]*uv[a,0]+q[1]*uv[b,0]+q[2]*uv[c,0]),(Vv,q[0]*uv[a,1]+q[1]*uv[b,1]+q[2]*uv[c,1])):
                s_=B[ya:yb+1,xa:xb+1]; s_[M]=val[M] if hasattr(val,'shape') else val
    return ID,U,Vv,SH,TR
def fpcam(W,H,vfov):
    f=H/2/np.tan(np.radians(vfov)/2)
    def c(P): z=P[:,2]; zz=np.maximum(z,1e-3); return W/2-P[:,0]/zz*f, H/2-P[:,1]/zz*f, z
    return c
def paint(buf,tex,W,H,bg,skin=(196,150,118)):
    ID,U,V,SH,TR=buf; t=np.asarray(tex.convert('RGB')).astype(float); h,w=t.shape[:2]; o=np.asarray(bg.convert('RGB').resize((W,H))).astype(float).copy() if hasattr(bg,'convert') else np.full((H,W,3),bg,float)
    m=ID==1; x=(U%1)*w-.5; y=(V%1)*h-.5; x0=np.floor(x).astype(int); y0=np.floor(y).astype(int); fx=(x-x0)[...,None]; fy=(y-y0)[...,None]
    g=lambda yy,xx:t[yy%h,xx%w]
    c=(g(y0,x0)*(1-fx)+g(y0,x0+1)*fx)*(1-fy)+(g(y0+1,x0)*(1-fx)+g(y0+1,x0+1)*fx)*fy
    o[m]=(c*SH[...,None]*1.15)[m]; a=ID==0; o[a]=(np.array(skin)*SH[...,None])[a]; return Image.fromarray(o.clip(0,255).astype('uint8'))
