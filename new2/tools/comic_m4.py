# Comic Book M4 (2026-12-23), partner of comic_mp5.py: same inks, dots and colours, "p0w" bursts.   usage: comic_m4.py <out.png> [mag|well|both]
import sys; sys.path.insert(0,'/home/claude/render')
from ideas import *
from comic_mp5 import clean,RED,YEL,PAP,INK
import os
FONT=os.environ.get('FONT') or '/home/claude/render/Bangers.ttf'   # Bangers (OFL), npm @fontsource/bangers
def burst(d,T,cy,cz,w,h,isl,rot=0,fs=.50,wide=1.35,xmid=None):
    """starburst + word centred at (cy,cz) metres on both sides of the given parts; rot in degrees, as seen from the right"""
    P=d['fP'];n=nn_(d);s=11000; W,H=int(w*s),int(h*s); out=np.zeros((len(P),4),np.float32); ink=tuple(int(v) for v in INK)+(255,)
    im=Image.new('RGBA',(W,H),(0,0,0,0)); c=ImageDraw.Draw(im)
    def star(k,col):
        N=15; c.polygon([(W/2+np.cos(np.pi*i/N)*W*k*((1+.10*np.sin(i*2.7)) if i%2==0 else .74),H/2+np.sin(np.pi*i/N)*H*k*((1+.10*np.sin(i*2.7)) if i%2==0 else .74)) for i in range(2*N)],fill=col)
    star(.45,ink); star(.415,(250,196,26,255)); star(.35,(250,240,214,255))
    fz=int(H*fs); f=ImageFont.truetype(FONT,fz); st=max(3,int(H*.026)); ws=[c.textlength(t,font=f)*wide+st*1.6 for t in T]; x=W/2-sum(ws)/2
    asc=(f.getbbox('W',anchor='ls')[1])/2
    for i,t in enumerate(T):
        o=int(fz*1.2); g=Image.new('RGBA',(2*o,2*o),(0,0,0,0)); q=ImageDraw.Draw(g); b=o-asc
        q.text((o+st,b+st),t,font=f,anchor='ms',fill=ink,stroke_width=st,stroke_fill=ink); q.text((o,b),t,font=f,anchor='ms',fill=(222,34,32,255),stroke_width=st,stroke_fill=ink)
        if t=='0' and os.environ.get('SLASH','0')=='1':                         # optional slashed zero (off: at this size it reads as a D)
            bb=f.getbbox('0',anchor='ms'); hh=(bb[3]-bb[1]); my=b+(bb[1]+bb[3])/2; k=hh*.27; q.line([(o-k*.62,my+k),(o+k*.62,my-k)],fill=(222,34,32,255),width=int(hh*.115))
        g=g.resize((int(2*o*wide),2*o),Image.BICUBIC).rotate([5,-4,-6][i%3],resample=Image.BICUBIC)
        L=Image.new('RGBA',(W,H),(0,0,0,0)); L.paste(g,(int(x+ws[i]/2-o*wide),int(H/2-o+[2,-3,2][i%3]*H/100))); im.alpha_composite(L); x+=ws[i]
    a=np.asarray(im.filter(ImageFilter.GaussianBlur(s*.00025)),np.float32); on=np.isin(d['fisl'],list(isl)); r=np.radians(rot)
    dy,dz=P[:,1]-cy,P[:,2]-cz; u=dy*np.cos(r)-dz*np.sin(r); v=-(dy*np.sin(r)+dz*np.cos(r))       # along / down the word
    A_,B_=on&(n[:,0]>.45),on&(n[:,0]<-.45)
    if xmid is not None: A_,B_=on&(P[:,0]>xmid)&(np.abs(n[:,2])<.72),on&(P[:,0]<=xmid)&(np.abs(n[:,2])<.72)     # include groove walls
    for m,sg in((A_,1),(B_,-1)):
        X=((sg*u+w/2)*s).astype(int); Y=((v+h/2)*s).astype(int); k=m&(X>=0)&(X<W)&(Y>=0)&(Y<H); out[k]=a[Y[k],X[k]]
    return out
def comic(d,where):
    P=d['fP'];n=nn_(d);an=np.abs(n);S=d['S'];isl=d['fisl']; I=lambda *k:np.isin(isl,k)
    red=M(d,'grip')|M(d,'mag')|M(d,'stock')|I(6,11,16,17,19,12,23); yel=I(1,18,3,21,7,15,25,20); red&=~I(22)
    col=np.where(red[:,None],RED,PAP); col[yel]=YEL
    am=an.argmax(1); ax=np.where((am==0)[:,None],P[:,[1,2]],np.where((am==1)[:,None],P[:,[0,2]],P[:,[1,0]])); p=.0066*S
    a,b=(ax[:,0]+ax[:,1])/p/1.414,(ax[:,0]-ax[:,1])/p/1.414; dd=np.hypot(a-np.round(a),b-np.round(b))*p
    zz=np.clip((P[:,2]+.14)/.17,0,1); shade=np.clip(.18+.70*(1-zz)-.32*n[:,2],0,1)
    rad=p*.5*np.clip(shade*1.15,0,.86); dot=(1-sstep(rad-.0004,rad+.0004,dd))*(rad>.0006)
    col=col*(1-dot[:,None])+col*np.array([.62,.5,.45])*dot[:,None]
    hi=n[:,2]>.55; col[hi]=np.minimum(col[hi]*1.12+10,250); B=np.zeros((len(P),4),np.float32)
    if where in('mag','both'): B+=burst(d,os.environ.get('WORD','P0W'),.0365,-.108,.086,.092,{4},rot=-13,fs=float(os.environ.get('FS','.325')),wide=float(os.environ.get('WIDE','1.0')))
    if where in('well','both'): B+=burst(d,os.environ.get('WORD','P0W'),.036,-.047,.076,.054,{2,5})
    al=B[:,3:]/255; col=col*(1-al)+B[:,:3]*al
    e=np.clip(blur(unflat(d,edges(d)),1.0*d['RS']).ravel()[d['idx']]*2.6,0,1); L=lines_(d,7); gr=1-sstep(.50,.70,L)
    dens=blur(unflat(d,gr),10*d['RS']).ravel()[d['idx']]; gr=clean(d,gr*(1-.8*sstep(.32,.55,dens)),60); e=clean(d,sstep(.35,.75,e),45); gr[al[:,0]>.5]=0; e[al[:,0]>.5]*=.0
    logo=I(2,5)&(an[:,0]>.8)&(P[:,1]>.008)&(P[:,1]<.066)&(P[:,2]<-.018)&(P[:,2]>-.066); gr[logo]=0; e[logo]=0      # factory markings on the magazine well
    under=sstep(.45,.7,-n[:,2]); hatch=sstep(.35,.45,np.abs(((P[:,1]+P[:,2])/(.0058*S))%1-.5)*2)
    ink=np.clip(np.maximum(np.maximum(e,gr),under*(.45+.55*hatch)),0,1)[:,None]; col=col*(1-ink)+INK*ink
    sm=d['fsmall']&~yel; col[sm]=black_metal(d,(24,22,26))[sm]; return grade(col,.88,.02)
if __name__=='__main__': d=prep('m4'); finish(d,comic(d,sys.argv[2] if len(sys.argv)>2 else 'mag'),keep_original=False).save(sys.argv[1])
