# Tool skin concepts 2026-12-24: gold, comic, runic, lumberjack, candy.  usage: tools2.py <style> <hatchet|pickaxe> <out.png>
# Both sides of each tool share mirrored texels: everything here is mirror-safe ("WOW" reads the same mirrored).
import sys; import toolreg
from ns import *
from gold import edges
from PIL import ImageDraw, ImageFont
def setup(g):
    d=prep(g); d['gun']=g; P=d['fP']; I=lambda *k:np.isin(d['fisl'],k)
    if g=='hatchet': head,hand,col=I(2),I(1,3,4),I(99); d['edge']=sstep(.118,.136,P[:,1])*head; ax=P[:,1]
    else: head,hand,col=I(2,5),I(1,6),I(3); d['edge']=sstep(.235,.275,np.abs(P[:,0]))*head; ax=np.abs(P[:,0])
    band=I(4) if g=='pickaxe' else I(99)
    z=P[:,2]; q=np.clip(((z-z.min())/np.ptp(z)*60).astype(int),0,59); cy=np.zeros(60); cx=np.zeros(60); ry=np.ones(60)*.02; rx=np.ones(60)*.016
    m0=hand|band|col
    for b in range(60):
        m=m0&(q==b)
        if m.sum()>20: cy[b]=(P[m][:,1].min()+P[m][:,1].max())/2; ry[b]=max(np.ptp(P[m][:,1])/2,.004); cx[b]=(P[m][:,0].min()+P[m][:,0].max())/2; rx[b]=max(np.ptp(P[m][:,0])/2,.004)
    zc=np.linspace(z.min(),z.max(),60); f=lambda a:np.interp(z,zc,ndimage.gaussian_filter1d(a,1.5))
    th=np.arctan2((P[:,1]-f(cy))/f(ry),np.abs(P[:,0]-f(cx))/f(rx)) if g=='hatchet' else np.arctan2((P[:,0]-f(cx))/f(rx),np.abs(P[:,1]-f(cy))/f(ry))
    d.update(head=head,hand=hand,col=col,band=band,th=th,s=th*(.022 if g=='hatchet' else .031),z=z,ax=ax,nn=d['fN']/np.maximum(np.linalg.norm(d['fN'],axis=1),1e-9)[:,None])
    return d
RX=[0,.28,.52,.74,.92,1.12]; RC=[[38,19,2],[104,58,7],[184,120,20],[230,166,42],[250,204,88],[255,238,172]]
def side_uv(d):
    """2D coordinates (metres) on the head's flat side"""
    P=d['fP']; return (P[:,1],P[:,2]) if d['gun']=='hatchet' else (P[:,0],P[:,2])
def gold(d):
    P=d['fP'];n=d['nn'];z=d['z']
    env=np.interp(n[:,2],[-1,-.45,-.1,.12,.32,.6,1],[.34,.44,.60,.64,.40,.86,.95]).astype(np.float32)
    k=(P[:,1]+P[:,2]*.8)/.085 if d['gun']=='hatchet' else (np.abs(P[:,0])+P[:,2]*.8)/.16
    f=k-np.floor(k); band=sstep(.08,.2,f)*(1-sstep(.36,.52,f))+.6*sstep(.58,.62,f)*(1-sstep(.67,.71,f)); env+=(.30*band-.12)*d['head']
    a=np.abs(d['th']); g_=np.interp(a,[0,.4,.75,1.05,1.3,1.57],[.80,.56,.92,.55,.70,.45]); h=d['hand']|d['band']|d['col']; env=np.where(h,g_,env)
    # knurled grip: crossed diagonal grooves on the lower handle
    lo,hi=(.10,.235) if d['gun']=='hatchet' else (-.255,-.06); w=.0085 if d['gun']=='hatchet' else .014
    u,v=(d['s']+z)/w,(d['s']-z)/w; g1=np.minimum(np.abs(u-np.round(u)),np.abs(v-np.round(v))); kn=d['hand']*sstep(lo,lo+.004,z)*(1-sstep(hi-.004,hi,z))
    env=env*(1-kn)+kn*(env*.85+.16)*(.42+.62*sstep(.05,.17,g1))
    for q in(lo,hi): env*=1-.6*d['hand']*(1-sstep(.0008,.002,np.abs(z-q)))
    env+=.22*d['edge']; env*=np.where(d['hand'],1.,.55+.45*np.clip(d['fdet'],.55,1.1)); env=.60+(env-.565)*1.35
    return grade(ramp(np.clip(env,.06,1.12),RX,RC),.88,0)
INK=np.array([16,14,18.])
def comic(d):
    P=d['fP'];n=d['nn'];z=d['z'];RED,YEL,PAP=np.array([222,34,32.]),np.array([250,196,26.]),np.array([238,228,200.])
    col=np.where(d['head'][:,None],PAP,RED); col=np.where((d['col']|d['band'])[:,None],YEL,col)
    y,zz=side_uv(d); hx=d['head']; e=d['edge']>.5; col[e]=YEL
    a=np.where(hx,y,d['s']); p=.0062 if d['gun']=='hatchet' else .0105
    u,v=(a+zz)/p/1.414,(a-zz)/p/1.414; dd=np.hypot(u-np.round(u),v-np.round(v))*p
    sh=np.where(hx,np.clip((d['z'].max()-z)/(.10 if d['gun']=='hatchet' else .05),0,1),np.clip(.35+.5*np.abs(d['th'])/1.57,0,1)); r=p*.5*np.clip(.12+.62*sh,0,.8)
    dot=1-sstep(r-.0003,r+.0003,dd); col=col*(1-dot[:,None])+col*np.array([.62,.5,.45])*dot[:,None]
    ink=np.zeros(len(P))
    if d['gun']=='hatchet':
        ink=np.maximum(ink,hx*(1-sstep(.0009,.0017,np.abs(P[:,1]-.127))))
        bnd=hx&(np.abs(n[:,0])<.5); ink=np.maximum(ink,sstep(.4,.8,blur(unflat(d,edges(d)),1.4).ravel()[d['idx']]*2.2)*hx)
        # WOW burst
        K=16000; W,H=int(.125*K),int(.088*K); im=Image.new('RGBA',(W,H),(0,0,0,0)); c=ImageDraw.Draw(im); I_=(16,14,18,255)
        def star(k,cc): N=14; c.polygon([(W/2+np.sin(np.pi*i/N)*W*k*(1.08 if i%2==0 else .74),H/2-np.cos(np.pi*i/N)*H*k*(1.08 if i%2==0 else .74)) for i in range(2*N)],fill=cc)
        star(.46,I_);star(.425,(250,196,26,255));star(.355,(250,240,214,255)); f=ImageFont.truetype('Bangers.ttf',int(H*.46)); st=int(H*.026); Q=3*H
        for x,t,an,dy in ((-.225,'W',9,.03),(.225,'W',-9,.03),(0,'O',0,-.02)):
            L=Image.new('RGBA',(Q,Q),(0,0,0,0)); q=ImageDraw.Draw(L); q.text((Q/2,Q/2+st*1.2),t,font=f,anchor='mm',fill=I_,stroke_width=int(st*1.5),stroke_fill=I_); q.text((Q/2,Q/2),t,font=f,anchor='mm',fill=(222,34,32,255),stroke_width=st,stroke_fill=I_)
            L=L.rotate(an,resample=Image.BICUBIC); C_=Image.new('RGBA',(W,H),(0,0,0,0)); C_.paste(L,(int(W/2+x*W-Q/2),int(H/2+dy*H-Q/2))); im.alpha_composite(C_)
        A=np.asarray(im.filter(ImageFilter.GaussianBlur(3)),np.float32); X=((P[:,1]-.054+.0625)*K).astype(int); Y=((.392+.044-P[:,2])*K).astype(int); m=hx&(n[:,0]>.4)&(X>=0)&(X<W)&(Y>=0)&(Y<H)
        B=np.zeros((len(P),4),np.float32); B[m]=A[Y[m],X[m]]; al=B[:,3:]/255; col=col*(1-al)+B[:,:3]*al; ink*=1-al[:,0]
        rings=[.085,.345]
    else:
        ink=np.maximum(ink,hx*(1-sstep(.0014,.0026,np.abs(np.abs(P[:,0])-.255)))); ink=np.maximum(ink,sstep(.45,.85,blur(unflat(d,edges(d)),1.4).ravel()[d['idx']]*2.0)*(hx|d['col']))
        for q in(.327,.316): ink=np.maximum(ink,d['col']*(1-sstep(.0012,.0022,np.abs(z-q))))
        rings=[-.24,.27]
        for q in(-.030,.0255): ink=np.maximum(ink,(d['band'])*(1-sstep(.002,.0032,np.abs(z-q))))
    for q in rings: ink=np.maximum(ink,d['hand']*(1-sstep(.0011,.0020,np.abs(z-q))))
    # hatching down the back edges of the handle
    ha=d['hand']*sstep(1.05,1.2,np.abs(d['th']))*sstep(.30,.42,np.abs(((z+d['s'])/(.007 if d['gun']=='hatchet' else .012))%1-.5)*2); ink=np.maximum(ink,ha)
    g=np.clip(1-lines(d),0,1); col=col*(1-ink[:,None])+INK*ink[:,None]; return grade(col,.88,.02)
def lines(d): return detail(d['L'],7,0.2,1.8).ravel()[d['idx']]
RUNES=[[(0,0,0,1),(0,1,.6,.7),(0,.6,.6,.35)],[(0,0,0,1),(.6,0,.6,1),(0,.7,.6,.35)],[(.3,0,.3,1),(.3,1,0,.65),(.3,1,.6,.65)],[(0,0,.6,1),(0,1,.6,0)],[(0,0,0,1),(0,1,.6,.75),(.6,.75,0,.5),(0,.5,.6,0)],[(0,.5,.3,1),(.3,1,.6,.5),(.6,.5,.3,0),(.3,0,0,.5)],[(.6,1,0,.5),(0,.5,.6,0)],[(.3,0,.3,1),(0,.3,.6,.7)]]
SYM=[[(0,.5,.3,1),(.3,1,.6,.5),(.6,.5,.3,0),(.3,0,0,.5)],[(0,0,.6,1),(0,1,.6,0)],[(.3,0,.3,1),(.3,1,0,.62),(.3,1,.6,.62)],[(0,0,0,1),(.6,0,.6,1),(0,.5,.6,.5)],[(0,0,0,1),(.6,0,.6,1),(0,1,.3,.6),(.6,1,.3,.6)],[(.3,0,.3,1),(.3,.5,0,1),(.3,.5,.6,1)]]
def symrow(u,v,h,gap,seed):
    pit=h+gap; k=np.floor(u/pit).astype(int); y=(u-k*pit-gap/2)/h; x=v/h+.3; D=np.full(len(u),9.); r=np.random.default_rng(seed).permutation(np.arange(60)%len(SYM))
    for i in range(len(SYM)):
        m=r[k%60]==i
        for s in SYM[i]: D[m]=np.minimum(D[m],segd(x[m],y[m],s)) if m.any() else D[m]
    return D*h
def segd(x,y,s): 
    ax,ay,bx,by=s; vx,vy=bx-ax,by-ay; t=np.clip(((x-ax)*vx+(y-ay)*vy)/(vx*vx+vy*vy),0,1); return np.hypot(x-ax-t*vx,y-ay-t*vy)
def runes(u,v,h,gap,seed):
    """distance (in units of glyph height) to a row of glyphs along u, height h, centred on v=0"""
    pit=h*.6+gap; k=np.floor(u/pit).astype(int); x=(u-k*pit-gap/2)/h; y=v/h+.5; D=np.full(len(u),9.); r=np.random.default_rng(seed).integers(0,len(RUNES),64)
    for i in range(len(RUNES)):
        m=r[k%64]==i
        if m.any():
            for s in RUNES[i]: D[m]=np.minimum(D[m],segd(x[m],y[m],s))
    return D*h
def runic(d):
    P=d['fP'];z=d['z'];hat=d['gun']=='hatchet'; Pn=P3(d,.05); st=fbm3(Pn*3,4,3); chip=fbm3(Pn*9,3,8)
    stone=np.array([74,80,90.])*(.55+.75*st)[:,None]*(.85+.3*chip)[:,None]; tex=d['tex'].reshape(-1,3)[d['idx']]; L=tex.mean(1); med=np.median(L[d['hand']])
    wood=np.array([52,38,32.])*(1+.75*np.clip((L-med)/60,-1,1))[:,None]; iron=black_metal(d,(34,36,42))
    col=np.where(d['head'][:,None],stone,np.where(d['hand'][:,None],wood,iron)); D=np.full(len(P),1.)
    y,zz=side_uv(d)
    if hat:
        m=d['head']; D[m]=runes(y[m]+.034,zz[m]-(.392-.06*np.clip(y[m]-.05,0,1)),.040,.012,5); D=D+m*(1.6*np.maximum(y-.106,0)+1.6*np.maximum(-.031-y,0))
        ln=np.minimum(np.abs(zz-.424-.02*np.clip(y-.03,0,1)),np.abs(zz-.360+.25*np.clip(y-.05,0,1))); D[m]=np.minimum(D[m],ln[m]+.0004+.5*np.maximum(y[m]-.108,0)); w=.0021
        hz=d['hand']; mm=hz&(np.abs(d['s'])<.013)&(z>.116)&(z<.3236); D[mm]=runes(z[mm]-.116,-d['s'][mm],.018,.010,11); w2=.0014; rr=[.108,.334]
    else:
        m=d['col']; D[m]=1; w=.0026; w2=.0026
        hz=d['hand']; mm=hz&(np.abs(d['s'])<.024)&(z>.048)&(z<.282); D[mm]=symrow(z[mm]-.048,d['s'][mm],.034,.0128,4); rr=[.040,.288]
        c=np.abs(P[:,0]); a=d['head']; cr=np.abs(fbm3(Pn*np.array([.8,1.6,1.6]),4,21)-.5); D[a]=np.minimum(D[a],cr[a]*.10+.0005)
    for q in rr: D=np.where(d['hand'],np.minimum(D,np.abs(z-q)+.0004),D)
    W=np.where(d['hand'],w2,w); core=1-sstep(W*.55,W,D); halo=np.exp(-np.maximum(D-W*.6,0)/(W*2.6))*(D<.9)
    e0,e1=(.112,.150) if hat else (.225,.312); te=np.clip((d['ax']-e0)/(e1-e0),0,1)*d['head']; ck=1-sstep(.010,.030,np.abs(fbm3(Pn*np.array([1,1.4,1.4]),4,33)-.5))
    core=np.maximum(core,np.clip(te**2.2*1.15+ck*sstep(.02,.35,te)*(.35+.65*te),0,1)); halo=np.maximum(halo,sstep(.0,.9,te)*.85*d['head'])
    cy=np.array([40,190,235.]); wt=np.array([205,250,255.]); col=col*(.6+.4*np.clip(d['fdet'],.5,1.4))[:,None]+edges(d)[:,None]*34*(d['head']|d['col'])[:,None]
    col=col*(1-.5*halo)[:,None]+cy*(.62*halo)[:,None]; col=col*(1-core[:,None])+(cy*.35+wt*.65)*core[:,None]; return grade(col,.94,0)
def lumber(d):
    P=d['fP'];z=d['z'];hat=d['gun']=='hatchet'; Pn=P3(d,.05); n=d['nn']
    q=.017 if hat else .030; a=((d['s']/q+.25)%1)<.5; b=((z/q)%1)<.5; tw=.5+.5*np.sign(np.sin((d['s']+z)*2*np.pi/(q/7)))
    R,K=np.array([186,26,24.]),np.array([20,17,18.]); mid=R*.42+K*.5; pl=np.where((a&b)[:,None],K,np.where((a^b)[:,None],R*(.30+.32*tw)[:,None]+K*(.5-.2*tw)[:,None],R)); pl=pl*(.9+.16*fbm3(Pn*30,2,3))[:,None]*(1-.35*(np.abs(d['th'])/1.57)**3)[:,None]
    tex=d['tex'].reshape(-1,3)[d['idx']]; L=tex.mean(1); med=np.median(L[d['hand']]); wood=np.array([150,96,48.])*(1+.55*np.clip((L-med)/60,-1,1))[:,None]
    lo,hi=(.085,.300) if hat else (-.245,.235); wr=d['hand']*(z>lo)*(z<hi); col=np.where(wr[:,None]>0,pl,wood)
    for x in(lo,hi): s=d['hand']*(1-sstep(.0022,.0030,np.abs(z-x)))*(1. if hat else 1); col=col*(1-s[:,None])+np.array([34,24,18.])*s[:,None]
    br=fbm3(np.stack([P[:,0]*30,P[:,1]*(12 if hat else 60),P[:,2]*(260 if hat else 60)],1),3,5); steel=np.array([150,154,160.])*(.74+.5*br)[:,None]
    y,zz=side_uv(d); bev=d['edge'][:,None]; hd=steel
    if hat: pm=d['head']*(1-sstep(.074,.0752,y)); st=d['head']*(1-sstep(.0028,.0036,np.abs(y-.0785)))
    else: pm=d['head']*(1-sstep(.160,.163,d['ax'])); st=d['head']*(1-sstep(.005,.0065,np.abs(d['ax']-.172)))
    wear=sstep(.66,.70,fbm3(Pn*7,4,9)+.20*np.clip(blur(unflat(d,edges(d)),3).ravel()[d['idx']]*2.5,0,1)); paint=np.array([172,24,22.])*(.86+.25*fbm3(Pn*2,2,4))[:,None]; pm=pm*(1-wear*.9)
    hd=hd*(1-pm[:,None])+paint*pm[:,None]; hd=hd*(1-st[:,None])+np.array([232,226,210.])*st[:,None]; hd=hd*(1-bev)+np.array([216,220,226.])*(.86+.2*br)[:,None]*bev
    col=np.where(d['head'][:,None],hd,col); blk=black_metal(d,(30,29,30)); col=np.where((d['col']|d['band'])[:,None],blk,col)
    f=np.where(d['hand'],.75+.25*d['fdet'],.5+.5*np.clip(d['fdet'],.5,1.35)); return grade(col*f[:,None]+gloss(d,.16)*d['head'][:,None],.92,0)
def candy(d):
    P=d['fP'];z=d['z'];hat=d['gun']=='hatchet'; Pn=P3(d,.05); n=d['nn']; per=.052 if hat else .085; k=((z+d['s']*1.15)/per)%1
    f=lambda c,w,s=.02:1-sstep(w-s,w+s,np.abs(k-c)); red=np.maximum(f(.25,.17),np.maximum(f(.62,.030),f(.72,.030))); W_,R=np.array([246,242,238.]),np.array([206,18,34.]); col=W_*(1-red[:,None])+R*red[:,None]
    gl=np.interp(np.abs(d['th']),[0,.35,.55,.75,1.57],[.98,.95,1.10,.94,.66]); col=col*gl[:,None]
    y,zz=side_uv(d); t=np.clip((y+.044)/.196,0,1) if hat else np.clip(d['ax']/.31,0,1); gr=ramp(np.clip(t+.18*(fbm3(Pn*2,3,3)-.5),0,1),[0,.55,.85,1],[[12,92,52],[24,138,78],[150,220,186],[240,250,246]])
    fl=np.zeros(len(P)); sc=1. if hat else .62
    for fx,fz,R0,ro in (((.050,.383,.0215,.1),(.013,.376,.0125,.5),(.094,.366,.0125,.3),(-.022,.392,.0085,0),(.078,.404,.0075,.2)) if hat else ((.105,.340,.017,.1),(.165,.336,.012,.4),(.215,.332,.009,0))):
        dx,dz=((y if hat else d['ax'])-fx),(zz-fz); rr=np.hypot(dx,dz); an=(np.arctan2(dz,dx)+ro)%(np.pi/3); an=np.minimum(an,np.pi/3-an); u,v=rr*np.cos(an),rr*np.sin(an); lw=max(R0*.075,.00085); D=np.where(u<R0,v,9)
        for b0,bl in((.42,.30),(.70,.24)): w_=(u-b0*R0); D=np.minimum(D,np.where((w_>=0)&(w_<bl*R0),np.abs(v-w_*1.2)*.64,9))
        fl=np.maximum(fl,1-sstep(lw,lw+.0007,D))
    fl*=sstep(.45,.6,np.abs(n[:,0] if hat else n[:,1]))
    gr=gr*(1-.92*fl[:,None])+np.array([240,248,250.])*.92*fl[:,None]
    top=(zz-(.418 if hat else .348))/.03; dr=fbm3(np.stack([y*(60 if hat else 30),y*0,y*0+3],1),2,8)-.5; snow=d['head']*sstep(-.04,.06,top+dr*1.5+(.2 if hat else 0)); snow=np.maximum(snow,sstep(.45,.7,n[:,2])*(d['head']|d['col']))
    hd=gr*(1-snow[:,None])+np.array([244,248,253.])*(.88+.14*fbm3(Pn*12,2,2))[:,None]*snow[:,None]
    col=np.where(d['head'][:,None],hd,col); gd=ramp(np.clip(.60+.35*n[:,2]+.25*edges(d)+.2*np.cos(d['th']*3),0,1.1),RX,RC); col=np.where((d['col']|d['band'])[:,None],gd*(1-snow[:,None]*d['col'][:,None])+np.array([244,248,253.])*(snow*d['col'])[:,None],col)
    sm=np.where(d['hand'],1.,.72+.28*np.clip(d['fdet'],.5,1.3)); return grade(col*sm[:,None]+gloss(d,.12)*(~d['hand'])[:,None],.93,0)
if __name__=='__main__':
    s,g,o=sys.argv[1:4]; d=setup(g); finish(d,globals()[s](d),keep_original=False).save(o)
