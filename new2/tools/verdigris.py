# Verdigris (handmade Revolver): the scrap revolver re-made in hand-hammered copper that has weathered outside:
# hammer-dimpled copper (3D Voronoi dimples, same size on every part), worn bright on the edges, teal-green verdigris
# crusted in the crevices and seams; the grip wrap becomes oxblood leather, the wooden parts dark oiled walnut.
# usage: python3 verdigris.py <out.png>
import sys
sys.path.insert(0, '/home/claude/render')
from ns import *
from gold import edges
from scipy.spatial import cKDTree

CLOTH = {1}
WOOD = {4, 18, 20, 23}

def verdigris(d, seed=9):
    P, N = d['fP'], d['fN']; n = len(P); S = d['S']
    rng = np.random.default_rng(seed)
    tex = d['tex'].reshape(-1, 3)[d['idx']].astype(np.float32); L = tex.mean(1)
    cloth = np.isin(d['fisl'], list(CLOTH)); wood = np.isin(d['fisl'], list(WOOD)); metal = ~cloth & ~wood
    Pn = P3(d, 0.05)
    # --- hammered dimples: distance to the nearest of many sites scattered over the gun's surface
    R = 0.0045*S/0.6
    sites = P[rng.choice(n, size=int(n*0.0006), replace=False)]
    dist, i = cKDTree(sites).query(P, k=2)
    r = np.clip(dist[:, 0]/(R*1.6), 0, 1)
    ridge = 1 - sstep(0.0, R*0.25, dist[:, 1] - dist[:, 0])                   # thin ridges between dimples
    dimple = 0.88 + 0.14*r**1.5 + 0.03*ridge
    # --- copper colour with warm/cool variation, bright worn edges
    e = edges(d)
    big = fbm3(Pn*1.3, 3, seed + 1)
    ox = sstep(0.45, 0.75, fbm3(Pn*3.0, 4, seed + 7))                          # brown oxidised areas
    nn = N/np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]
    env = np.interp(nn[:, 2], [-1, -0.4, -0.05, 0.15, 0.4, 0.75, 1], [0.25, 0.32, 0.48, 0.52, 0.30, 0.62, 0.75])   # baked reflection
    side = np.clip((np.abs(nn[:, 0]) - 0.35)/0.4, 0, 1)
    env += 0.12*side*np.sin(2*np.pi*(P[:, 1] + P[:, 2]*2.2)/(0.18*S) + 1.0)
    cu = ramp(np.clip(env + 0.18*(big - 0.5) + 0.40*e - 0.20*ox, 0, 1), [0, 0.30, 0.55, 0.80, 1.0],
              [[52, 26, 16], [104, 52, 30], [158, 84, 48], [206, 128, 82], [244, 184, 138]])
    cu = cu*dimple[:, None]*np.array([0.90, 0.84, 0.82], np.float32)   # deeper, redder copper
    # --- verdigris: in crevices (dark in the model's own shading), seams, and blooming patches
    crev = np.clip(1 - d['fdet'], 0, 1)
    bloom = fbm3(Pn*2.4, 4, seed + 2)
    drip = fbm3(np.stack([Pn[:, 0]*7, Pn[:, 1]*7, Pn[:, 2]*0.9], 1), 4, seed + 8)     # streaks running down
    pat = np.clip(crev*2.0 + sstep(0.56, 0.70, bloom)*0.7 + sstep(0.60, 0.72, drip)*0.6 - e*1.0, 0, 1)
    pat = sstep(0.30, 0.85, pat + 0.2*(fbm3(Pn*9, 3, seed + 3) - 0.5))
    vg = ramp(fbm3(Pn*5, 3, seed + 4), [0, 0.5, 1], [[40, 92, 76], [70, 132, 110], [128, 172, 150]])
    vg = vg*(0.75 + 0.35*fbm3(Pn*14, 2, seed + 5))[:, None]                    # crusty texture
    metal_col = cu*(1 - pat[:, None]) + vg*pat[:, None]
    metal_col = metal_col*(0.55 + 0.45*d['fdet'][:, None]) + gloss(d, 0.22)*np.array([1.0, 0.8, 0.65])
    # --- grip wrap: oxblood leather keeping the weave; wood: dark oiled walnut
    lw = (L/np.maximum(np.median(L[cloth]) if cloth.any() else 100, 1))[:, None]
    leather = np.array([86, 34, 26], np.float32)*lw*(0.9 + 0.2*fbm3(Pn*6, 3, seed + 6))[:, None]
    walnut = tex*np.array([0.78, 0.58, 0.44], np.float32)*(0.85 + 0.15*d['fdet'][:, None]) + gloss(d, 0.1)*0.5
    col = np.where(cloth[:, None], leather, np.where(wood[:, None], walnut, metal_col))
    return grade(col, 0.92, 0.0)

if __name__ == '__main__':
    d = prep('revolver')
    finish(d, verdigris(d), keep_original=False).save(sys.argv[1]); print(sys.argv[1])
