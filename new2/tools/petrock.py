# Pet Rock: a face drawn as the player sees it in the hand, projected onto the real first-person rock (vm_rock, end of deploy).
# usage: petrock.py <style> <out.png>
import sys; sys.path.insert(0,'/home/claude/vrf')
from fp import *; import cairocffi as C, cv2, os
X0,Y0,X1,Y1=310,185,630,415; K=8   # art box in 800x450 hand-view pixels (50 deg), K px each
AW,AH=(X1-X0)*K,(Y1-Y0)*K; TS=2048
def ctx():
    s=C.ImageSurface(C.FORMAT_ARGB32,AW,AH); c=C.Context(s); c.scale(K,K); c.translate(-X0,-Y0); c.set_line_cap(C.LINE_CAP_ROUND); c.set_line_join(C.LINE_JOIN_ROUND); return s,c
def arr(s): a=np.frombuffer(bytes(s.get_data()),np.uint8).reshape(AH,AW,4)[...,[2,1,0,3]].astype(np.float32); return a   # premultiplied rgb
def ell(c,x,y,rx,ry,rot=0): c.save(); c.translate(x,y); c.rotate(rot); c.scale(rx,ry); c.new_sub_path(); c.arc(0,0,1,0,2*np.pi); c.restore()
def rad(x,y,r0,r1,stops,fx=0,fy=0):
    g=C.RadialGradient(x+fx,y+fy,r0,x,y,r1)
    for p,col in stops: g.add_color_stop_rgba(p,*col)
    return g
INK=(0.09,0.075,0.07)
def googly(c,x,y,r,px,py,pr=0.52):
    c.set_source(rad(x,y,0,r,[(0,(1,1,1,1)),(.72,(.97,.97,.96,1)),(.93,(.80,.80,.80,1)),(1,(.60,.60,.61,1))],-r*.2,-r*.25)); ell(c,x,y,r,r); c.fill()
    c.set_source(rad(x+px*r,y+py*r,0,r*pr,[(0,(.12,.12,.13,1)),(.85,(.02,.02,.02,1)),(1,(.0,.0,.0,1))],-r*.1,-r*.1)); ell(c,x+px*r,y+py*r,r*pr,r*pr); c.fill()
    c.set_line_width(r*.055); c.set_source_rgba(.32,.32,.33,.9); ell(c,x,y,r*.97,r*.97); c.stroke()
    c.set_source_rgba(1,1,1,.92); ell(c,x-r*.36,y-r*.42,r*.24,r*.13,-.7); c.fill(); c.set_source_rgba(1,1,1,.45); ell(c,x+r*.45,y+r*.5,r*.14,r*.06,-.75); c.fill()
def line(c,w,pts,col=INK):   # bezier: start, then triples
    c.set_source_rgba(*col,1); c.set_line_width(w); c.move_to(*pts[0])
    for i in range(1,len(pts),3): c.curve_to(*pts[i],*pts[i+1],*pts[i+2])
    c.stroke()
def blush(c,x,y,r): c.set_source(rad(x,y,0,r,[(0,(.93,.36,.36,.75)),(.6,(.93,.36,.36,.5)),(1,(.93,.36,.36,0))])); ell(c,x,y,r,r*.72); c.fill()
def face(st):
    p,c=ctx(); g,e=ctx(); L=[]   # p: paint (stone shows through), g: glued on (own shadow)
    if st=='classic':
        L=[(456,262,26),(526,258,29)]; googly(e,456,262,26,.12,.18); googly(e,526,258,29,-.20,.10)
        line(c,5,[(442,318),(462,350),(528,352),(550,312)]); line(c,4.5,[(436,322),(439,317),(444,314),(449,315)]); line(c,4.5,[(543,309),(549,308),(554,310),(557,315)])
        blush(c,432,302,15); blush(c,564,298,15)
    if st=='grumpy':
        L=[(460,270,23),(528,268,23)]; googly(e,460,270,23,.22,.02,.5); googly(e,528,268,23,-.22,.02,.5)
        for q in ([(432,242),(446,243),(464,248),(480,262)],[(556,240),(542,241),(524,246),(509,260)]): line(e,9,q)
        line(c,5.5,[(464,342),(476,322),(518,320),(532,340)]); line(c,3.5,[(486,352),(493,349),(503,349),(510,352)])
    if st=='happy':
        for x in (456,530):
            c.set_source_rgba(*INK,1); ell(c,x,264,17,21); c.fill(); c.set_source_rgba(1,1,1,1); ell(c,x-5,256,6.5,7.5); c.fill(); ell(c,x+6,273,3,3.5); c.fill()
        c.new_path(); c.move_to(470,308); c.curve_to(480,313,508,313,518,307); c.curve_to(520,346,472,348,470,308); c.close_path(); c.set_source_rgba(.33,.07,.08,1); c.fill_preserve(); c.save(); c.clip(); c.set_source_rgba(.93,.42,.44,1); ell(c,496,340,17,13); c.fill(); c.restore()
        c.new_path(); c.move_to(470,308); c.curve_to(480,313,508,313,518,307); c.curve_to(520,346,472,348,470,308); c.close_path(); c.set_source_rgba(*INK,1); c.set_line_width(4); c.stroke(); blush(c,430,296,17); blush(c,560,292,17)
    if st=='scared':
        L=[(456,262,28),(528,260,31)]; googly(e,456,262,28,.0,.0,.24); googly(e,528,260,31,.0,.0,.22)
        line(c,5,[(428,232),(438,220),(450,217),(462,222)]); line(c,5,[(520,218),(534,212),(548,216),(558,228)])
        c.new_path(); c.move_to(462,322); c.curve_to(476,312,518,311,530,320); c.curve_to(536,334,532,346,526,350); c.curve_to(510,344,482,345,468,351); c.curve_to(460,346,457,334,462,322); c.close_path(); c.set_source_rgba(.95,.94,.90,1); c.fill_preserve(); c.set_source_rgba(*INK,1); c.set_line_width(4.2); c.stroke()
        c.set_line_width(2.6); c.move_to(460,333); c.curve_to(480,327,514,327,533,332); c.stroke()
        for x in (477,494,511): c.move_to(x,315); c.line_to(x+(x-495)*.03,346); c.stroke()
        for x,y,s in ((573,248,1),(424,252,.75)):
            e.new_path(); e.move_to(x,y-11*s); e.curve_to(x+3*s,y-3*s,x+7*s,y+1*s,x+7*s,y+5*s); e.curve_to(x+7*s,y+14*s,x-7*s,y+14*s,x-7*s,y+5*s); e.curve_to(x-7*s,y+1*s,x-3*s,y-3*s,x,y-11*s); e.set_source_rgba(.45,.76,.95,.95); e.fill(); e.set_source_rgba(1,1,1,.85); ell(e,x-2.5*s,y+5*s,1.6*s,3*s,.3); e.fill()
    return arr(p),arr(g)
def texmap(M):   # texel -> art position, only where the hand view sees the rock
    f='/tmp/texmap.npz'
    if os.path.exists(f): z=np.load(f); return z['x'],z['y'],z['w']
    n,P,uv,F,m=M; W,H=1600,900; cam=fpcam(800,450,50); sx,sy,dz=cam(P); c2=fpcam(W,H,50); ID,U,V,SH,TR=raster([M],W,H,c2)
    mx=np.zeros((TS,TS),np.float32); my=mx.copy(); w=mx.copy()
    for ti,t in enumerate(F):
        x=uv[t,0]*TS; y=uv[t,1]*TS; q=P[t]; nn=np.cross(q[1]-q[0],q[2]-q[0]); nn/=np.linalg.norm(nn)+1e-12; fc=-(nn@(q.mean(0)/np.linalg.norm(q.mean(0)))); 
        if (TR==ti).sum()<6: continue
        xa,xb=int(max(0,x.min()-2)),int(min(TS-1,x.max()+2)); ya,yb=int(max(0,y.min()-2)),int(min(TS-1,y.max()+2)); gx,gy=np.meshgrid(np.arange(xa,xb+1)+.5,np.arange(ya,yb+1)+.5)
        den=(y[1]-y[2])*(x[0]-x[2])+(x[2]-x[1])*(y[0]-y[2]); w0=((y[1]-y[2])*(gx-x[2])+(x[2]-x[1])*(gy-y[2]))/den; w1=((y[2]-y[0])*(gx-x[2])+(x[0]-x[2])*(gy-y[2]))/den; w2=1-w0-w1
        A=(w0>=-.02)&(w1>=-.02)&(w2>=-.02); p3=w0[...,None]*q[0]+w1[...,None]*q[1]+w2[...,None]*q[2]; a,b,_=cam(p3.reshape(-1,3)); a=a.reshape(gx.shape); b=b.reshape(gx.shape)
        for B,v in ((mx,(a-X0)*K),(my,(b-Y0)*K),(w,np.ones_like(a))): s=B[ya:yb+1,xa:xb+1]; s[A]=v[A]
    np.savez(f,x=mx,y=my,w=w); return mx,my,w
def make(st,M):
    base=cv2.resize(np.asarray(Image.open('/home/claude/kit/base/rock_first_person.png').convert('RGB')),(TS,TS),interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
    L=base.mean(2,keepdims=True); base=np.clip((base-128)*1.05+138,0,255)*np.array([1.03,1.0,.95],np.float32)
    mx,my,w=texmap(M); p,g=face(st)
    sm=lambda a:cv2.remap(cv2.GaussianBlur(a,(0,0),1.2),mx,my,cv2.INTER_LINEAR,borderValue=0)*(w[...,None] if a.ndim==3 else w)
    P=sm(p); G=sm(g); sh=np.roll(cv2.GaussianBlur(g[...,3],(0,0),14),(14,8),(0,1)); S=sm(sh)/255
    rel=np.clip(L/cv2.GaussianBlur(L[...,0],(0,0),20)[...,None],.75,1.25)
    a=P[...,3:]/255*.96; o=base*(1-a)+P[...,:3]*.96*rel**1.2
    o*=1-.62*S[...,None]; ga=G[...,3:]/255; o=o*(1-ga)+G[...,:3]; return Image.fromarray(o.clip(0,255).astype('uint8'))
def hand(tex,W=960,H=540,fov=50,an='deploy',t=None,cache={}):
    k=(W,H,fov,an,t)
    if k not in cache: cache[k]=raster(posed('/home/claude/vrf/gl/vm_rock.glb',an,t)[:2],W,H,fpcam(W,H,fov))
    yy=np.linspace(0,1,H)[:,None,None]; bg=np.where(yy<.5,np.array([142,170,196])+yy*70,np.array([104,112,78])-(yy-.5)*50)*np.ones((H,W,1)); return paint(cache[k],tex,W,H,Image.fromarray(bg.clip(0,255).astype('uint8')))
if __name__=='__main__':
    M=posed('/home/claude/vrf/gl/vm_rock.glb','deploy',None)[1]; make(sys.argv[1],M).save(sys.argv[2])
