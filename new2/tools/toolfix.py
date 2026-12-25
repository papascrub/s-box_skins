# Tool skins of the user (common/Tool-Skins): the thin faces of the metal heads (top, back, underside), where the side art was
# stretched into stripes, become plain painted metal. Side art, blades and handles are not touched.  usage: toolfix.py <in dir> <out dir>
from toolmap import *
from scipy import ndimage as nd
def smooth(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def noise(p,scale,seed):   # value noise in 3D (cm)
    q=p/scale; i=np.floor(q).astype(np.int64); f=q-i; f=f*f*(3-2*f); o=0
    def h(a): v=np.sin(a[...,0]*127.1+a[...,1]*311.7+a[...,2]*74.7+seed*53.3)*43758.5453; return v-np.floor(v)
    for dx in(0,1):
        for dy in(0,1):
            for dz in(0,1): o=o+h(i+[dx,dy,dz])*np.abs(1-dx-f[...,0])*np.abs(1-dy-f[...,1])*np.abs(1-dz-f[...,2])
    return o
def fields(tool,W,H):
    P,uv,F,nn,ar,C,s,h,th,w=frame(tool); Q=np.c_[(P-C)@th,(P-C)@h,(P-C)@s]*100; ns=np.abs(nn@s)
    pos=np.zeros((H,W,3)); N=np.full((H,W),-1.); 
    for k,f in enumerate(F):
        x=uv[f,0]*W; y=uv[f,1]*H; xa,xb=int(max(0,x.min()-1)),int(min(W-1,x.max()+1)); ya,yb=int(max(0,y.min()-1)),int(min(H-1,y.max()+1)); den=(y[1]-y[2])*(x[0]-x[2])+(x[2]-x[1])*(y[0]-y[2])
        if abs(den)<1e-9: continue
        gx,gy=np.meshgrid(np.arange(xa,xb+1)+.5,np.arange(ya,yb+1)+.5); a=((y[1]-y[2])*(gx-x[2])+(x[2]-x[1])*(gy-y[2]))/den; b=((y[2]-y[0])*(gx-x[2])+(x[0]-x[2])*(gy-y[2]))/den; c=1-a-b; M=(a>=-.01)&(b>=-.01)&(c>=-.01)
        S=pos[ya:yb+1,xa:xb+1]; S[M]=(a[...,None]*Q[f[0]]+b[...,None]*Q[f[1]]+c[...,None]*Q[f[2]])[M]; N[ya:yb+1,xa:xb+1][M]=ns[k]
    return pos,N
HEAD={'hatchet':[(.2,.4)],'pickaxe':[(.11,.67),(.285,.65),(.8,.52)]}   # a point on each metal piece
def fix(tool,style,im,base):
    a=np.asarray(im.convert('RGB')).astype(np.float64); H,W=a.shape[:2]; pos,N=fields(tool,W,H); cov=N>=0; head=np.zeros((H,W),bool)
    lb,nb=nd.label(cov); own=np.zeros(nb+1,bool)
    for u,v in HEAD[tool]: own[lb[int(v*H),int(u*W)]]=1
    own[0]=0; ix0=nd.distance_transform_edt(~cov,return_distances=False,return_indices=True); head=own[lb][tuple(ix0)]   # the metal pieces and the margin nearest to them
    idx=nd.distance_transform_edt(~cov,return_distances=False,return_indices=True); N=N[tuple(idx)]; pos=pos[tuple(idx)]; near=nd.distance_transform_edt(~cov)<14
    lum=a.mean(-1); sat=a.max(-1)-a.min(-1); L=nd.uniform_filter(lum,(9,9)); Ss=nd.uniform_filter(sat,(9,9)); side=head&cov&(N>.85)
    silver=(L>165)&(Ss<34); lab,n=nd.label(silver&head); sz=nd.sum(silver&head,lab,range(n+1)); blade=(sz>W*H*.006)[lab]; blade=nd.binary_dilation(blade,iterations=5)   # the ground blade / tip
    q=a[side&~blade]; r,g,b=q.T; l=q.mean(1)
    if style=='ravenwood': col=np.median(q[(l<88)&(b>r)],0)*1.02
    if style=='orchard': col=np.median(q[(r>2.2*g)&(r>95)],0)
    if style=='salvage': col=np.median(q[(g>r+12)&(l>75)],0); org=np.median(q[(r>170)&(b<75)&(g<135)],0)
    m=smooth(.52,.34,N)*head*near*(~blade); m=nd.gaussian_filter(m,1.2)
    # painted metal: soft mottling, hammered detail and the wear of the game's own steel texture
    n1=noise(pos,2.6,1); n2=noise(pos,.7,2); n3=noise(pos,.22,3); bl=np.asarray(base.convert('L').resize((W,H),Image.LANCZOS)).astype(np.float64); det=np.clip(bl/np.maximum(nd.gaussian_filter(bl,14),12),.7,1.35)
    k=(1+.26*(n1-.5)+.24*(n2-.5)+.2*(n3-.5))*(1+(det-1)*.55)
    c=np.broadcast_to(col,a.shape).copy()
    if style=='salvage':
        o=((a[...,0]>1.75*a[...,1])&(a[...,0]>120)&(a[...,2]<95)&head).astype(float); o=smooth(.42,.58,nd.gaussian_filter(o*(N<.5),18)/np.maximum(nd.gaussian_filter((head&(N<.5)&cov).astype(float),18),1e-3)); c=c*(1-o[...,None])+org*o[...,None]
        rust=smooth(.60,.72,.55*n1+.30*n2+.15*n3); c=c*(1-.8*rust[...,None])+np.array([92,62,44.])*.8*rust[...,None]
    c=c*k[...,None]
    e=nd.distance_transform_edt(m>.5); chip=smooth(7,1,e)*smooth(.52,.66,.5*n2+.5*n3)*(m>.02); c=c*(1-.55*chip[...,None])+np.array([150,146,140.])*(.55*chip)[...,None]
    out=a*(1-m[...,None])+c*m[...,None]; return Image.fromarray(out.clip(0,255).astype(np.uint8)),m,col
CAP={'hatchet':(.485,.2),'pickaxe':(.43,.56)}
def cap(tool,im,rav):   # Salvage: the wooden end keeps its colour, with the plain ring grain of the Ravenwood one
    a=np.asarray(im.convert('RGB')).astype(np.float64); r=np.asarray(rav.convert('RGB')).astype(np.float64); H,W=a.shape[:2]; cov=fields(tool,W,H)[1]>=0; lb,n=nd.label(cov); u,v=CAP[tool]
    d,ix=nd.distance_transform_edt(~cov,return_indices=True); M=(lb[tuple(ix)]==lb[int(v*H),int(u*W)])&(d<9); o=a.copy(); o[M]=(r*np.array([78/75,58/49,45/34]))[M]; return Image.fromarray(o.clip(0,255).astype(np.uint8))
if __name__=='__main__':
    for t in('hatchet','pickaxe'):
        base=Image.open(f'/home/claude/kit/base/metal{t}.png')
        for s in('ravenwood','orchard','salvage'):
            o,m,c=fix(t,s,Image.open(f'{sys.argv[1]}/{t}_{s}.png'),base); o=cap(t,o,Image.open(f'{sys.argv[1]}/{t}_ravenwood.png')) if s=='salvage' else o; o.save(f'{sys.argv[2]}/{t}_{s}_v2.png'); print(t,s,'changed',round(float((m>.02).mean()),3),c.round())
