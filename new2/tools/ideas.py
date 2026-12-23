# Concept skins 2026-12-23: glass, comic, blueprint, abalone, meteorite.   usage: ideas.py <style> <gun> <out.png>
import sys; sys.path.insert(0,'/home/claude/render')
from ns import *
from gold import edges
from scipy.spatial import cKDTree
from PIL import ImageDraw, ImageFont
def nn_(d): return d['fN']/np.maximum(np.linalg.norm(d['fN'],axis=1),1e-9)[:,None]
def lines_(d,r=5): return detail(d['L'],r*d['RS'],0.2,1.8).ravel()[d['idx']]
def cells(P,step,seed,stretch=(1,1,1)):
    r=np.random.default_rng(seed); Q=P*np.array(stretch); lo,hi=Q.min(0)-step,Q.max(0)+step
    g=np.stack(np.meshgrid(*[np.arange(a,b,step) for a,b in zip(lo,hi)],indexing='ij'),-1).reshape(-1,3); g=g+r.uniform(-.42,.42,g.shape)*step
    dd,ii=cKDTree(g).query(Q,k=2); s1,s2=g[ii[:,0]],g[ii[:,1]]
    return ii[:,0],(dd[:,1]**2-dd[:,0]**2)/(2*np.linalg.norm(s2-s1,axis=1)),dd[:,0],g,ii
def glass(d):
    P=d['fP']; S=d['S']; n=nn_(d); dark=M(d,'grip')|M(d,'barrel')|d['fsmall']
    if d['gun']=='p250': dark=M(d,'poly')|d['fsmall']
    Q=P.copy(); a=.5; Q[:,1],Q[:,2]=P[:,1]*np.cos(a)-P[:,2]*np.sin(a),P[:,1]*np.sin(a)+P[:,2]*np.cos(a)
    Q=Q*np.array([.6,.62,1.25])
    k_=np.array([.6,.62,1.25]); i,sd,cd,g,ii=cells(Q,.047*S,5)
    m=g[ii[:,1]]-g[ii[:,0]]; m/=np.linalg.norm(m,axis=1)[:,None]                 # seam normal (cell space) -> real space
    m=m*k_; my=m[:,1]*np.cos(a)+m[:,2]*np.sin(a); mz=-m[:,1]*np.sin(a)+m[:,2]*np.cos(a); m=np.stack([m[:,0],my,mz],1)
    tl=np.sqrt(np.maximum((m**2).sum(1)-(m*n).sum(1)**2,0)); sd=sd/np.maximum(tl,.12)       # true distance along the surface
    r=np.random.default_rng(3); h=r.random((len(g),3))
    t=np.clip(d['ft']+(h[i,0]-.5)*.55,0,1)
    C=[[206,12,34],[236,70,8],[250,176,18],[10,150,96],[6,132,190],[20,58,206],[128,22,180]]
    col=ramp(t,np.linspace(0,1,7),C)
    pale=h[i,1]>.88; col[pale]=[236,226,196]
    col*= (0.74+.5*h[i,2])[:,None]
    st=fbm3(np.stack([Q[:,0]*120,Q[:,1]*25,Q[:,2]*120],1)/S,3,8)
    glow=1.18-.55*np.clip(cd/(.034*S),0,1); col=col*(glow*(.82+.42*st))[:,None]
    e=sstep(.0,.012*S,sd); col=col*(.62+.38*e)[:,None]
    col=col*(.5+.5*np.clip(d['fdet'],.4,1.4))[:,None]*1.12
    lw=.0019*max(S,.72); aa=.0006
    lead=1-sstep(lw,lw+aa,sd); lc=np.array([46,46,50])*(1+1.1*np.clip(1-np.abs(sd-lw*.35)/(lw*.35),0,1))[:,None]
    col=col*(1-lead)[:,None]+lc*lead[:,None]
    col=np.where(dark[:,None],black_metal(d,(30,30,33)),col); return grade(col,.93,0)
def comic(d):
    P=d['fP'];S=d['S'];n=nn_(d);gun=d['gun']
    acc=M(d,'grip')|M(d,'mag')|M(d,'hand')
    if gun=='p250': acc=M(d,'poly')
    if gun=='m4': acc=M(d,'mag')|M(d,'grip')|M(d,'stock')
    paper=np.array([238,228,200.]);red=np.array([222,34,32.]);yel=np.array([250,196,26.])
    col=np.where(acc[:,None],red,paper)
    if gun!='p250': 
        b=(d['ft']<.36)&~acc; col[b]=yel
    else:
        k=P[:,1]+.5*P[:,2]; k=(k-k.min())/np.ptp(k); b=(k<.36)&~acc; col[b]=yel
    # halftone: 45 degree dots, bigger toward the bottom / in shade
    ax=np.where((np.abs(n[:,0])>=np.abs(n[:,2]))[:,None],P[:,[1,2]],P[:,[1,0]]); p=.0062*max(S,.62)
    u=(ax[:,0]+ax[:,1])/p/1.414; v=(ax[:,0]-ax[:,1])/p/1.414
    dd=np.hypot(u-np.round(u),v-np.round(v))*p
    zloc=1-d['fzn']; shade=np.clip(.15+.75*zloc-.35*n[:,2],0,1); 
    rad=p*.5*np.clip(shade*1.15,0,.86); dot=1-sstep(rad-.0004,rad+.0004,dd); dot*=rad>.0006
    col=col*(1-dot[:,None])+col*np.array([.62,.5,.45])*dot[:,None]
    hi=(n[:,2]>.55); col[hi]=np.minimum(col[hi]*1.12+10,250)
    # ink: real edges and the grooves of the model
    e=np.clip(blur(unflat(d,edges(d)),1.0*d['RS']).ravel()[d['idx']]*2.6,0,1)
    L=lines_(d,7); gr=1-sstep(.52,.72,L)
    dens=blur(unflat(d,gr),10*d['RS']).ravel()[d['idx']]; gr=gr*(1-.75*sstep(.35,.6,dens))
    under=sstep(.45,.7,-n[:,2]); hatch=(sstep(.35,.45,np.abs(((P[:,1]+P[:,2])/(.0055*max(S,.6)))%1-.5)*2))
    ink=np.clip(np.maximum(np.maximum(sstep(.35,.75,e),gr),under*(.45+.55*hatch)),0,1)
    col=col*(1-ink[:,None])+np.array([16,14,18.])*ink[:,None]
    sm=d['fsmall']; col[sm]=black_metal(d,(24,22,26))[sm]
    return grade(col,.88,.02)
def side_canvas(d,draw,px=5200):
    """draw(ctx,W,H,s) on a side view; read by both sides, un-mirrored on each"""
    lo,hi=np.array(d['lo']),np.array(d['hi']); W=int((hi[1]-lo[1])*px);H=int((hi[2]-lo[2])*px); out=np.zeros(len(d['fP']),np.float32); n=nn_(d)
    im=Image.new('L',(W,H),0); draw(ImageDraw.Draw(im),W,H,px); a=np.asarray(im.filter(ImageFilter.GaussianBlur(1.2)),np.float32)/255
    im2=Image.new('L',(W,H),0); draw(ImageDraw.Draw(im2),W,H,px); a2=np.asarray(im2.filter(ImageFilter.GaussianBlur(1.2)),np.float32)[:,::-1]/255
    y=np.clip((hi[2]-d['fP'][:,2])*px,0,H-1).astype(int); x=np.clip((d['fP'][:,1]-lo[1])*px,0,W-1).astype(int)
    R=n[:,0]>.55; Lf=n[:,0]<-.55; out[R]=a[y[R],x[R]]; out[Lf]=a2[y[Lf],x[Lf]]; return out
def blueprint(d):
    P=d['fP'];S=d['S'];n=nn_(d); q=max(S,.6)
    base=np.array([16,66,150.]); v=fbm3(P3(d,.07),4,3); col=base*(.82+.36*v)[:,None]
    col=col*(.62+.38*np.clip(d['fdet'],.4,1.25))[:,None]
    pal=M(d,'grip')|M(d,'barrel') if d['gun']!='p250' else M(d,'poly')
    col[pal]*=np.array([.62,.60,.62])
    an=np.abs(n); def_=[(0,(1,2)),(1,(0,2)),(2,(0,1))]; g1=np.zeros(len(P));g2=g1.copy(); ax=an.argmax(1)
    for k,(a,b) in def_:
        m=ax==k
        for c in(a,b):
            w=P[m][:,c]
            for step,lw,G in((.0125*q,.00045,g1),(.05*q,.0009,g2)):
                ds=np.abs(w/step-np.round(w/step))*step; G[m]=np.maximum(G[m],1-sstep(lw,lw+.0005,ds))
    col+= (g1*26+g2*44)[:,None]*np.array([.8,1,1.1])
    e=np.clip(blur(unflat(d,edges(d)),.7*d['RS']).ravel()[d['idx']]*2.4,0,1); L=lines_(d,6)
    ln=np.maximum(sstep(.35,.7,e),.75*(1-sstep(.55,.75,L))*(blur(unflat(d,(L<.65).astype(np.float32)),10*d['RS']).ravel()[d['idx']]<.45))
    F_='/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf'
    def draw(c,W,H,s):
        k=s*q; f=lambda m:ImageFont.truetype(F_,int(m*k)); lw=int(.0016*k)
        def circ(x,y,r):
            for rr in(r,r*.62): c.ellipse([x-rr*k,y-rr*k,x+rr*k,y+rr*k],outline=255,width=lw)
            for a,b in((1,0),(0,1)): c.line([x-a*r*1.35*k,y-b*r*1.35*k,x+a*r*1.35*k,y+b*r*1.35*k],fill=255,width=max(2,lw//2))
        def dim(x0,x1,y,t):
            c.line([x0,y,x1,y],fill=255,width=lw)
            for x,sg in((x0,1),(x1,-1)): c.polygon([(x,y),(x+sg*.008*k,y-.003*k),(x+sg*.008*k,y+.003*k)],fill=255); c.line([x,y-.007*k,x,y+.007*k],fill=255,width=lw)
            w=c.textlength(t,font=f(.011)); m=(x0+x1)/2; c.rectangle([m-w/2-9,y-.008*k,m+w/2+9,y+.008*k],fill=0); c.text((m-w/2,y-.0068*k),t,font=f(.011),fill=255)
        if d['gun']=='p250':
            dim(.10*W,.52*W,.10*H,'86.4'); circ(.74*W,.62*H,.028); c.text((.66*W,.80*H),'FIG.2',font=f(.016),fill=255)
        elif d['gun']=='mp5':
            circ(.60*W,.36*H,.022); dim(.22*W,.46*W,.40*H,'142.0'); dim(.40*W,.475*W,.80*H,'62')
        else:
            circ(.545*W,.44*H,.02); dim(.25*W,.43*W,.33*H,'184.5'); c.text((.80*W,.36*H),'FIG.1',font=f(.024),fill=255); dim(.46*W,.55*W,.72*H,'62.5')
    ln=np.maximum(ln,side_canvas(d,draw)); col=col*(1-ln[:,None])+np.array([226,238,250.])*ln[:,None]
    return grade(col,.9,.0)
def abalone(d):
    P=d['fP'];S=d['S']
    shell=M(d,'slide') if d['gun']=='p250' else ~(M(d,'grip')|M(d,'barrel')|M(d,'mag')|M(d,'stock'))
    shell&=~d['fsmall']
    Q=warp3(P3(d,.06),1.5,11); h=fbm3(Q*np.array([1,.8,1]),4,5); h=(h-h.min())/np.ptp(h); w=fbm3(Q*2.2+9,4,21); w=(w-w.min())/np.ptp(w)
    X=np.linspace(0,1,9); C=[[8,40,74],[10,104,132],[24,168,150],[96,206,140],[30,140,170],[54,72,176],[138,76,184],[222,122,170],[236,196,190]]
    v=(h*2.3+.35*w)%1; v=1-np.abs(2*v-1); col=ramp(v,X,C)
    f=h*13+1.6*w; f=np.abs(f-np.round(f)); vein=1-sstep(.03,.13,f); col=col*(1-.72*vein)[:,None]
    sh=fbm3(np.stack([Q[:,0]*3,Q[:,1]*7,Q[:,2]*3],1),3,31); col*= (.62+.85*sh)[:,None]; pe=sstep(.62,.78,w); col=col*(1-.35*pe)[:,None]+np.array([214,232,226])*.35*pe[:,None]
    col=col*(.4+.6*np.clip(d['fdet'],.4,1.4))[:,None]+gloss(d,.25)
    blk=black_metal(d,(17,17,21)); e=edges(d)
    blk+= (e*70)[:,None]*np.array([.9,.95,1]); col=np.where(shell[:,None],col+(e*60)[:,None],blk); return grade(col,.92,0)
def meteorite(d):
    P=d['fP'];S=d['S'];q=max(S,.65); Ns=np.array([[1,1,1],[1,-1,1],[1,1,-1],[-1,1,1.]])/3**.5; B=P+.0*P
    val=np.full(len(P),.42); rim=np.zeros(len(P)); r=np.random.default_rng(4)
    for rep in range(3):
        for k in range(4):
            wd=(.0075-.0017*rep)*q; x=B@Ns[k]/wd+rep*17.3; i=np.floor(x).astype(int); f=x-i; i0=i-i.min(); T=r.random((i0.max()+1,3))
            al=np.cross(Ns[k],Ns[(k+1)%4]); s=B@al/(.055*q)+T[i0,1]*9; j=np.floor(s).astype(int); j0=j-j.min(); U=r.random((i0.max()+1,j0.max()+1))
            on=U[i0,j0]<(.30-.05*rep); val=np.where(on,[.30,.62,.50,.78][k]+.16*(T[i0,2]-.5),val); ed=np.minimum(f,1-f); rim=np.where(on,1-sstep(.05,.14,ed),rim)
    val+= .10*(fbm3(P3(d,.004),2,7)-.5); col=ramp(val-.0*rim,[.1,.35,.6,.95],[[34,38,46],[78,86,98],[138,146,156],[214,218,222]])
    col=col*(1-.55*rim)[:,None]+np.array([206,150,60])*(.42*rim)[:,None]
    dark=(M(d,'grip')|M(d,'mag')|M(d,'butt')) if d['gun']!='p250' else M(d,'poly')
    dark|=d['fsmall']; e=edges(d); col=col*(.35+.65*np.clip(d['fdet'],.4,1.3))[:,None]+(e*46)[:,None]
    b=black_metal(d,(24,24,27)); b+= (e*90)[:,None]*np.array([1,.74,.3]); return grade(np.where(dark[:,None],b,col),.86,0)
if __name__=='__main__':
    s,g,o=sys.argv[1:4]; d=prep(g); finish(d,globals()[s](d),keep_original=False).save(o)
