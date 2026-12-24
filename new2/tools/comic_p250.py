# Comic Book P250 (2026-12-23), partner of comic_mp5.py / comic_m4.py. The frame and grip share mirrored texels, so text only goes on the slide.
# usage: comic_p250.py <out.png>
import sys; sys.path.insert(0,'/home/claude/render')
import comic_m4 as C
from comic_m4 import *
def comic(d):
    P=d['fP'];n=nn_(d);an=np.abs(n);isl=d['fisl'];I=lambda *k:np.isin(isl,k); q=.60
    red=M(d,'poly')&~I(51,4); yel=I(11,51,4,47,49,58,64,30,27); sights=I(33,40,62,72,78,75,76)
    col=np.where(red[:,None],RED,PAP); col[yel]=YEL
    am=an.argmax(1); ax=np.where((am==0)[:,None],P[:,[1,2]],np.where((am==1)[:,None],P[:,[0,2]],P[:,[1,0]])); p=.0062*q
    a,b=(ax[:,0]+ax[:,1])/p/1.414,(ax[:,0]-ax[:,1])/p/1.414; dd=np.hypot(a-np.round(a),b-np.round(b))*p
    zz=d['fzn']; loc=np.where(M(d,'slide'),np.clip((P[:,2]-.108)/.026,0,1),zz); shade=np.clip(.16+.70*(1-loc)-.30*n[:,2],0,1)
    rad=p*.5*np.clip(shade*1.15,0,.86); dot=(1-sstep(rad-.0002,rad+.0002,dd))*(rad>.0004); col=col*(1-dot[:,None])+col*np.array([.62,.5,.45])*dot[:,None]
    hi=n[:,2]>.55; col[hi]=np.minimum(col[hi]*1.12+10,250)
    fr=I(1)&(P[:,0]>.0145)&(P[:,1]+(P[:,2]-.12)*.27>-.2725)&(P[:,1]+(P[:,2]-.12)*.27<-.2215)&(P[:,2]<.1300)&(an[:,2]<.75); col[fr]=PAP*.97      # no dots between the rear grooves
    B=burst(d,'BANG!',-.3545,.1205,.074,.0275,{1},fs=.52,wide=1.12,xmid=.0145); al=B[:,3:]/255; col=col*(1-al)+B[:,:3]*al; in_=al[:,0]>.5
    e=np.clip(blur(unflat(d,edges(d)),1.0).ravel()[d['idx']]*2.6,0,1); L=lines_(d,7); L3=lines_(d,4)
    g0=1-sstep(.52,.72,L); dens=blur(unflat(d,np.maximum(g0,sstep(.35,.75,e))),10).ravel()[d['idx']]; ser=I(1)&(P[:,1]>-.275)&(P[:,1]<-.215)&(P[:,2]<.1295)&(an[:,2]<.75); crowd=np.maximum(sstep(.22,.38,dens),ser)
    gr=g0*(1-crowd)+crowd*(1-sstep(.50,.62,L3))*M(d,'slide')                      # serrations: only the groove itself, as thin lines
    R_=ser&(P[:,0]>.0145); gr[R_]=0; k=((P[:,1]+(P[:,2]-.12)*.27)/.00385)%1; fld=(P[:,1]+(P[:,2]-.12)*.27>-.2705)&(P[:,1]+(P[:,2]-.12)*.27<-.2235); ln=1-sstep(.10,.24,np.abs(k-.5))
    gr=np.where(R_&fld,ln*sstep(.1295,.1285,P[:,2]) if 0 else ln,gr)
    gr=np.where(R_&fld,gr,clean(d,gr,50)); e=clean(d,sstep(.35,.75,e)*(1-crowd*M(d,'slide')),45)
    grip=I(2)&(P[:,2]<.088); gr[grip]=0                                           # no stipple noise on the grip
    gr[in_]=0; e[in_]=0
    under=sstep(.45,.7,-n[:,2]); hatch=sstep(.35,.45,np.abs(((P[:,1]+P[:,2])/(.0055*q))%1-.5)*2)
    sg=blur(unflat(d,gr),.8).ravel()[d['idx']]; gr=np.where(R_&fld,np.clip(sg*1.5-.2,0,1),gr)
    ink=np.clip(np.maximum(np.maximum(e,gr),under*(.45+.55*hatch)),0,1)[:,None]; col=col*(1-ink)+INK*ink
    sm=(d['fsmall']&~yel)|sights; col[sm]=black_metal(d,(24,22,26))[sm]; base67=I(67); col[base67]=black_metal(d,(24,22,26))[base67]
    # front sight post: off-white, with the stock texture's arrow kept, in black (the ADS aiming mark; user 2026-12-23)
    mk=I(55); k=8; A=Image.new('L',(60*k,90*k),0); c=ImageDraw.Draw(A); q_=lambda *p:[((x-255)*k,(y-550)*k) for x,y in p]
    c.polygon(q_((281,557.5),(297,583),(265,583)),fill=255); c.ellipse(q_((274.5,576),(287.5,590)),fill=0)
    A=np.asarray(A.resize((60,90),Image.LANCZOS),np.float32)/255; M_=np.zeros(d['L'].shape,np.float32); M_[550:640,255:315]=A; ar=M_.ravel()[d['idx']][:,None]
    col[mk]=(np.array([238,236,226.])*(1-ar)+INK*ar)[mk]
    return grade(col,.88,.02)
if __name__=='__main__': d=prep('p250'); finish(d,comic(d),keep_original=False).save(sys.argv[1])
