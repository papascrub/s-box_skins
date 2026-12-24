from fix import *
mm=1000; Xm,Ym,Zm=X*mm,Y*mm,Z*mm
RC=[2,5,10,13,32,52]; HG=[3,7,15,21,25,30]; ST=[6,11,16,17,19,23,27,34,58]
lum=lambda a:a.mean(-1)
def redf(y,z):
    f=np.sin(.084*y+1.8*np.sin(.16*z))+.58*np.cos(.27*z-.09*y); k=np.where(np.abs(np.cos(f*5))>.95,12,0); return np.stack([142+f*10+k,30+f*4+k,22+f*3+k*.6],-1)
def kitsune():
    a=np.asarray(Image.open('m4_kitsune.png').convert('RGB')).astype(float); o=a.copy(); R,G,B=a[...,0],a[...,1],a[...,2]
    # B: art stretched over faces that point up, down, forwards or backwards -> plain red lacquer
    flat=cov&np.isin(isl,RC+[19,27,58])&(nx<.42)&(G>.33*R)&(R>70); flat=nd.binary_closing(nd.binary_dilation(flat,iterations=3)&np.isin(isl,RC+[19,27,58])&(nx<.5),iterations=2)
    pat=redf(Ym,Xm*1.5+Zm*.3); sh=np.zeros((1024,1024)); redpx=np.isin(isl,RC+ST+HG)&(R>60)&(G<.33*R)
    # brightness of the neighbouring red on the same kind of face
    k=nd.gaussian_filter(np.where(redpx&(nx<.5),R/150,0),18); w=nd.gaussian_filter((redpx&(nx<.5)).astype(float),18); s=np.where(w>.02,k/np.maximum(w,1e-6),.75).clip(.55,1.05)
    o[flat]=(pat*s[...,None])[flat]
    # C: pale pink scratches (green ~ blue, unlike the cream)
    c=cov&np.isin(isl,HG+ST+RC)&(R>120)&(G>58)&((G-B)<.13*G)&(R>G*1.08); c=nd.binary_dilation(c,iterations=2)&np.isin(isl,HG+ST+RC)&((G-B)<.22*np.maximum(G,1))
    o[c]=redf(Ym,Zm)[c]*1.02
    # A: the forward assist in the same red lacquer, so that it no longer cuts a black bar through the mask
    m=nd.binary_dilation((isl==57)&cov,iterations=2)&((isl==57)|(isl==0)); L=lum(a); det=(L/np.maximum(nd.gaussian_filter(L,5),3)).clip(.75,1.35); o[m]=(redf(Ym,Zm)*(.62+.38*np.clip(nx,0,1))[...,None]*det[...,None])[m]
    print('flat',flat.sum(),'scratch',c.sum(),'assist',m.sum()); return o.clip(0,255)
def yellow():
    a=np.asarray(Image.open('m4_yellowjacket.png').convert('RGB')).astype(float); o=a.copy(); R,G,B=a[...,0],a[...,1],a[...,2]
    ink=np.array([24,23,26.]); L=lum(a)
    # white outlines: keep only where they border yellow paint
    P=np.isin(isl,HG)&cov; yy=P&(R>110)&(B<.32*R)&(G>.5*R); lab,n=nd.label(yy); sz=nd.sum(yy,lab,range(n+1)); yy&=(sz>160)[lab]; near=nd.distance_transform_edt(~yy)<=6.5
    frag=P&~near&~yy&(R>48)&(R>B*1.25); frag=nd.binary_dilation(frag,iterations=2)&P&~near; o[frag]=ink+ (L[frag]*0)[:,None]
    print('frag',frag.sum()); return o.clip(0,255)
FLIP=False
if __name__=='__main__':
    for n,f in(('kitsune',kitsune),('yellowjacket',yellow)):
        r=Image.fromarray(f().astype('uint8')); r.save(f'm4_{n}_v2.png')
        old=Image.open(f'm4_{n}.png').convert('RGB'); sh=Image.new('RGB',(1500,1105),(62,64,70))
        for c,t in enumerate((old,r)):
            yy=0
            for vw in('right','left'):
                im=U.shade_tex(U.uvbuf(O,vw,1500),t,bg=(62,64,70)).resize((750,272),Image.LANCZOS); sh.paste(im,(c*750,yy)); yy+=275
            im=U.shade_tex(U.uvbuf(O,'cam:1.0:0.3:0.9',1400),t,bg=(62,64,70)); im=im.resize((750,750*im.height//im.width),Image.LANCZOS); sh.paste(im,(c*750,yy))
        sh.save(f'cmp_{n}.png')
