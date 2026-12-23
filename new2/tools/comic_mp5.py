# Comic Book MP5 (2026-12-23): flat comic colours, halftone dots, ink on the gun's real edges, a BLAM! burst on the handguard.
# usage: comic_mp5.py <out.png>
import sys; sys.path.insert(0,'/home/claude/render')
from ideas import *
FONT=sys.argv[2] if len(sys.argv)>2 else '/usr/share/fonts/truetype/google-fonts/ofl/anton/Anton-Regular.ttf'
RED=np.array([222,34,32.]);YEL=np.array([250,196,26.]);PAP=np.array([238,228,200.]);INK=np.array([16,14,18.])
def clean(d,m,px):
    """drop ink specks (and pinholes) smaller than px texels"""
    a=unflat(d,m)>.5
    for inv in(0,1):
        b=~a if inv else a; l,n=ndimage.label(b,np.ones((3,3))); c=np.bincount(l.ravel()); small=(c<(px//3 if inv else px)); small[0]=False; s=small[l]; a=(a|s) if inv else (a&~s)
    return np.minimum(blur(a.astype(np.float32),.55).ravel()[d['idx']],1)
def burst(d):
    """RGBA art per texel for the handguard sides"""
    P=d['fP'];n=nn_(d);k2=d['fisl']==2; y0,y1=P[k2][:,1].min(),P[k2][:,1].max(); z0,z1=P[k2][:,2].min(),P[k2][:,2].max()
    s=9000; W=int((y1-y0)*s);H=int((z1-z0)*s); out=np.zeros((len(P),4),np.float32)
    im=Image.new('RGBA',(W,H),(0,0,0,0)); c=ImageDraw.Draw(im); cx,cy=W*.56,H*.485; r=np.random.default_rng(2)
    def star(fx,fy,col):
        p=[]; N=17
        for i in range(2*N):
            a=np.pi*i/N; R=(1.0+.12*np.sin(i*2.7)) if i%2==0 else .70; p.append((cx+np.cos(a)*fx*R,cy+np.sin(a)*fy*R))
        c.polygon(p,fill=col)
    ink=tuple(int(v) for v in INK)+(255,)
    star(W*.43,H*.50,ink); star(W*.405,H*.435,(250,196,26,255)); star(W*.35,H*.355,(250,240,214,255))
    f=ImageFont.truetype(FONT,int(H*.46)); T='BLAM!'; ws=[c.textlength(t,font=f)*1.5+H*.035 for t in T]; x=cx-sum(ws)/2
    for i,t in enumerate(T):
        g=Image.new('RGBA',(int(H*.9),int(H*.9)),(0,0,0,0)); q=ImageDraw.Draw(g); o=int(H*.45); st=int(H*.034)
        q.text((o+st*.9,o+st*.9),t,font=f,anchor='mm',fill=ink,stroke_width=st,stroke_fill=ink); q.text((o,o),t,font=f,anchor='mm',fill=(222,34,32,255),stroke_width=st,stroke_fill=ink)
        g=g.resize((int(g.width*1.5),g.height),Image.BICUBIC); ow=int(o*1.5); g=g.rotate([7,-4,5,-6,-9][i],resample=Image.BICUBIC); im.alpha_composite(g,(int(max(0,x+ws[i]/2-ow)),int(max(0,cy-o+[-6,8,-8,6,-4][i]*H/300)))) ; x+=ws[i]
    a=np.asarray(im.filter(ImageFilter.GaussianBlur(s*.00025)),np.float32)
    v=np.clip((z1-P[:,2])*s,0,H-1).astype(int); u=np.clip((P[:,1]-y0)*s,0,W-1).astype(int)
    R=k2&(n[:,0]>.45); Lf=k2&(n[:,0]<-.45); out[R]=a[v[R],u[R]]; b=a
    # left side: viewed from the other side, so the text is flipped to read correctly; same burst place
    ul=np.clip(2*cx-u,0,W-1).astype(int); out[Lf]=b[v[Lf],ul[Lf]]; return out
def comic_mp5(d):
    P=d['fP'];n=nn_(d);an=np.abs(n);S=d['S'];isl=d['fisl']
    red=M(d,'grip')|M(d,'mag')|M(d,'hand')|np.isin(isl,[19]); yel=np.isin(isl,[9,11,12,23,37,54,66,5,77,56])
    col=np.where(red[:,None],RED,PAP); col[yel]=YEL
    ax=np.where((an.argmax(1)==0)[:,None],P[:,[1,2]],np.where((an.argmax(1)==1)[:,None],P[:,[0,2]],P[:,[1,0]])); p=.0062*S
    u=(ax[:,0]+ax[:,1])/p/1.414; v=(ax[:,0]-ax[:,1])/p/1.414; dd=np.hypot(u-np.round(u),v-np.round(v))*p
    shade=np.clip(.15+.75*(1-d['fzn'])-.35*n[:,2],0,1); shade[isl==19]=.12+.75*(1-d['fzn'][isl==19])
    rad=p*.5*np.clip(shade*1.15,0,.86); dot=(1-sstep(rad-.0004,rad+.0004,dd))*(rad>.0006)
    col=col*(1-dot[:,None])+col*np.array([.62,.5,.45])*dot[:,None]
    hi=n[:,2]>.55; col[hi]=np.minimum(col[hi]*1.12+10,250)
    B=burst(d); al=B[:,3:]/255; col=col*(1-al)+B[:,:3]*(al>0)*al
    e=np.clip(blur(unflat(d,edges(d)),1.0*d['RS']).ravel()[d['idx']]*2.6,0,1); L=lines_(d,7); gr=1-sstep(.52,.72,L)
    dens=blur(unflat(d,gr),10*d['RS']).ravel()[d['idx']]; gr=gr*(1-.75*sstep(.35,.6,dens))
    gr=clean(d,gr,60); e=clean(d,sstep(.35,.75,e),45)
    gr[(al[:,0]>.5)]=0
    under=sstep(.45,.7,-n[:,2]); hatch=sstep(.35,.45,np.abs(((P[:,1]+P[:,2])/(.0055*S))%1-.5)*2)
    ink=np.clip(np.maximum(np.maximum(e,gr),under*(.45+.55*hatch)),0,1)[:,None]; col=col*(1-ink)+INK*ink
    keep=yel|np.isin(isl,[19]); sm=d['fsmall']&~keep; col[sm]=black_metal(d,(24,22,26))[sm]
    return grade(col,.88,.02)
if __name__=='__main__': d=prep('mp5'); finish(d,comic_mp5(d),keep_original=False).save(sys.argv[1])
