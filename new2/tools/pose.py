# poses vm_rock.glb at an animation time; returns meshes (verts in source units, uv, tris, material)
import json,struct,numpy as np
def load(p):
    d=open(p,'rb').read(); n=struct.unpack_from('<I',d,12)[0]; return json.loads(d[20:20+n]), d[20+n+8:]
CT={5120:'i1',5121:'u1',5122:'<i2',5123:'<u2',5125:'<u4',5126:'<f4'}; NC={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}
def acc(g,b,i):
    a=g['accessors'][i]; v=g['bufferViews'][a['bufferView']]; o=v.get('byteOffset',0)+a.get('byteOffset',0); t=np.dtype(CT[a['componentType']]); c=NC[a['type']]; st=v.get('byteStride') or t.itemsize*c
    r=np.stack([np.frombuffer(b,t,c,o+st*k) for k in range(a['count'])]).astype(float)
    if a.get('normalized'): r/=np.iinfo(t).max
    return r
def qm(q):
    x,y,z,w=q; return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def posed(path,anim=None,t=0.0):
    g,b=load(path); N=g['nodes']; tr=[dict(t=np.array(n.get('translation',[0,0,0]),float),r=np.array(n.get('rotation',[0,0,0,1]),float),s=np.array(n.get('scale',[1,1,1]),float),m=n.get('matrix')) for n in N]
    if anim:
        A=[a for a in g['animations'] if a['name']==anim][0]
        for c in A['channels']:
            s=A['samplers'][c['sampler']]; T=acc(g,b,s['input'])[:,0]; V=acc(g,b,s['output']); k=c['target']['path'][0]; tt=T[-1] if t is None else min(max(t,T[0]),T[-1]); j=min(np.searchsorted(T,tt,'right'),len(T)-1); i=max(j-1,0); f=0 if T[j]==T[i] else (tt-T[i])/(T[j]-T[i]); v0,v1=V[i],V[j]
            if k=='r' and v0@v1<0: v1=-v1
            v=v0*(1-f)+v1*f
            if k=='r': v/=np.linalg.norm(v)
            tr[c['target']['node']][k]=v
    W=[None]*len(N)
    def go(i,P):
        q=tr[i]; M=np.eye(4)
        if q['m'] is not None: M=np.array(q['m'],float).reshape(4,4).T
        else: M[:3,:3]=qm(q['r'])*q['s']; M[:3,3]=q['t']
        W[i]=P@M
        for c in N[i].get('children',[]): go(c,W[i])
    for r in g['scenes'][0]['nodes']: go(r,np.eye(4))
    out=[]
    for i,n in enumerate(N):
        if 'mesh' not in n: continue
        for p in g['meshes'][n['mesh']]['primitives']:
            a=p['attributes']; P=acc(g,b,a['POSITION']); P=np.c_[P,np.ones(len(P))]; uv=acc(g,b,a['TEXCOORD_0']); F=acc(g,b,p['indices']).astype(int).reshape(-1,3)
            if 'skin' in n:
                S=g['skins'][n['skin']]; IB=acc(g,b,S['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1); J=np.stack([W[j]@IB[k] for k,j in enumerate(S['joints'])]); w=acc(g,b,a['WEIGHTS_0']); w/=w.sum(1,keepdims=True); jj=acc(g,b,a['JOINTS_0']).astype(int); P=np.einsum('vk,vkab,vb->va',w,J[jj],P)
            else: P=P@W[i].T
            out.append((n.get('name'),P[:,:3],uv,F,p.get('material')))
    return out
