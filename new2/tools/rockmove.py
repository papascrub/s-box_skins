# The user's rock skins (common/Rock-Skins) with their art on the side of the REAL rock model (vm_rock / held_rock) that faces the player.
# usage: rockmove.py <Rock-Concepts.png> <in dir> <out dir>
from petrock import *
import cv2, sys
S={'daruma':(0,(410,168),156,(496,302),92,0.0),'deep_time':(1,(396,514),142,(494,302),90,0.0),'jawbreaker':(2,(422,836),158,(496,303),92,0.0)}
def move(name,con,src):
    k,(cu,cv_),r,(vx,vy),vr,rot=S[name]; M=posed('/home/claude/vrf/gl/vm_rock.glb','deploy',None)[1]; mx,my,w=texmap(M)
    dx=(mx/K+X0)-vx; dy=(my/K+Y0)-vy; q=r/vr; u=(cu+dx*q).astype(np.float32); v=(cv_+dy*q).astype(np.float32); d=np.hypot(dx,dy)/vr
    art=cv2.remap(con,u,v,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).clip(0,255)*1.12
    a=np.clip((1.0-d)/.22,0,1); a=a*a*(3-2*a)*w
    base=cv2.resize(src,(TS,TS),interpolation=cv2.INTER_CUBIC); st=cv2.resize(np.asarray(Image.open('/home/claude/kit/base/rock_first_person.png').convert('L')).astype(np.float32),(TS,TS)); g=1+(st-128)*.004*.6
    o=base*(1-a[...,None])+art*g[...,None]*a[...,None]; return Image.fromarray(cv2.resize(o.clip(0,255),(1024,1024),interpolation=cv2.INTER_AREA).astype(np.uint8))
if __name__=='__main__':
    con=np.asarray(Image.open(sys.argv[1]).convert('RGB')).astype(np.float32)
    for n in S: move(n,con,np.asarray(Image.open(f'{sys.argv[2]}/rock_{n}.png').convert('RGB')).astype(np.float32)).save(f'{sys.argv[3]}/rock_{n}_v2.png')
