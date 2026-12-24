import toolreg, uvrender as U, numpy as np; from PIL import Image
MOD={'hatchet':'v_axe','pickaxe':'v_pickaxe_mesh'}
def r(g,t,v,s,bg=(62,64,70),sun=True):
    a=np.asarray(U.shade_tex(U.uvbuf(f'/home/claude/model/{MOD[g]}.obj',v,s),t)).astype(float); m=(a==105).all(-1); a=a*([1.14,1.10,1.04] if sun else [1,1,1]); a[m]=bg; im=Image.fromarray(a.clip(0,255).astype('uint8')); ys,xs=np.where(~m); return im.crop((xs.min(),ys.min(),xs.max()+1,ys.max()+1))
