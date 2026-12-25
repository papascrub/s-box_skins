import sys; sys.path.insert(0,'/home/claude/vrf')
from fp import *; import cv2
def rest(tool): return [a for a in posed(f'/home/claude/vrf/gl/vm_{tool}.glb') if a[0].endswith('_weapon')][0]
def maps(tool,W,H):   # per texel: position (own axes: long, up, side) in cm, normal
    n,P,uv,F,m=rest(tool); u=np.unique(F); 
    return P,uv,F
def frame(tool):
    n,P,uv,F,m=rest(tool); a=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]); ar=np.linalg.norm(a,axis=1); nn=a/np.maximum(ar[:,None],1e-12)
    u=np.unique(F); C=P[u].mean(0); w,v=np.linalg.eigh(np.cov((P[u]-C).T)); side=v[:,0]; handle=v[:,2]; third=np.cross(handle,side); return P,uv,F,nn,ar,C,side,handle,third,w
if __name__=='__main__':
    for t in('hatchet','pickaxe'):
        P,uv,F,nn,ar,C,s,h,th,w=frame(t); im=np.asarray(Image.open(f'/tmp/tl/{t}_ravenwood.png').convert('RGB')).copy(); H,W=im.shape[:2]
        Q=np.c_[(P-C)@th,(P-C)@h,(P-C)@s]*100; print(t,(W,H),'extent long/handle/side',Q[np.unique(F)].min(0).round(1),Q[np.unique(F)].max(0).round(1),'side axis',s.round(2))
        ns=np.abs(nn@s); o=np.zeros((H,W,3),np.uint8)
        for k,f in enumerate(F):
            c=int(255*ns[k]); p=(uv[f]*[W,H]).astype(np.int32); z=Q[f,1].mean(); cv2.fillPoly(o,[p],(c,int(np.clip((z+30)*4,0,255)),60))
        o2=np.vstack([im,o]); Image.fromarray(o2).resize((W if W<1500 else 1500,(2*H) if W<1500 else int(1500*2*H/W))).save(f'/tmp/tl/map_{t}.png')
