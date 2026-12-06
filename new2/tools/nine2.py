# Two more 9mm Pistol skins (layout as vector.py: u muzzle 0 .. back 1, slide side z 0.0208..0.0444 m)
#   royal:  polished chrome slide and frame (baked reflection), gold hammer / trigger guard / trigger / controls,
#           mother-of-pearl grips (layered flakes with a soft pink-green-blue sheen)
#   synth:  synthwave: black-violet gun, a retro sunset on the slide (pink -> orange -> yellow, cut by horizontal bars),
#           neon cyan pinstripes, magenta trigger guard, grips with a cyan perspective grid
# usage: python3 nine2.py <royal|synth> <out.png>
import sys
sys.path.insert(0, '/home/claude/render')
from ns import *
from gold import RAMP_X, RAMP_C, edges
from scipy.spatial import cKDTree

ZL, ZH = 0.0208, 0.0444

def common(d):
    P, N = d['fP'], d['fN']; n = len(P)
    nn = N/np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]
    muz = P[d['ft'] < 0.03, 1].mean(); back = P[d['ft'] > 0.97, 1].mean()
    u = (P[:, 1] - muz)/(back - muz)
    total = sum(r['area_cm2'] for r in d['inf'].values()); aa = np.sqrt(total/1e4/n)*1.2
    parts = dict(slide=M(d, 'slide'), grip=M(d, 'grip'), guard=M(d, 'guard'), ham=M(d, 'hammer'))
    return P, nn, u, aa, parts

def env_of(nn, P, S):
    env = np.interp(nn[:, 2], [-1, -0.4, -0.05, 0.15, 0.4, 0.75, 1], [0.30, 0.38, 0.62, 0.68, 0.30, 0.85, 1.0])
    side = np.clip((np.abs(nn[:, 0]) - 0.35)/0.4, 0, 1)
    return env + 0.14*side*np.sin(2*np.pi*(P[:, 1] + P[:, 2]*2.0)/(0.16*S) + 0.7)

def royal(d, seed=3):
    P, nn, u, aa, pt = common(d); n = len(P); S = d['S']
    Pn = P3(d, 0.05); e = edges(d)
    env = env_of(nn, P, S) + 0.25*e + 0.05*(fbm3(Pn*2, 3, seed) - 0.5)
    chrome = ramp(np.clip(env, 0, 1.1), [0, 0.3, 0.6, 0.85, 1.1], [[34, 36, 40], [92, 96, 104], [168, 172, 180], [222, 226, 232], [252, 252, 255]])
    g = ramp(np.clip(env*0.9 + 0.1, 0, 1.1), RAMP_X, RAMP_C)
    gold = pt['guard'] | pt['ham'] | (d['fsmall'] & ~pt['grip'])
    # mother of pearl: flakes (3D Voronoi) of slightly different brightness, each with its own tint, plus a sheen
    rng = np.random.default_rng(seed)
    gi = np.where(pt['grip'])[0]
    sites = P[gi][rng.choice(len(gi), size=max(200, len(gi)//250), replace=False)]
    dist, cid = cKDTree(sites).query(P[gi], k=2)
    tone = rng.uniform(0, 1, len(sites))[cid[:, 0]]
    hue = fbm3(Pn[gi]*3, 3, seed + 1)*2*np.pi + tone*1.5
    tint = np.stack([np.cos(hue), np.cos(hue - 2.1), np.cos(hue + 2.1)], 1)*7
    seam = 1 - sstep(0.0, 0.0006, dist[:, 1] - dist[:, 0])
    sheen = sstep(0.45, 0.8, fbm3(Pn[gi]*1.5, 2, seed + 2))
    pearl = np.array([230, 228, 222], np.float32)*(0.90 + 0.10*tone)[:, None] + tint + sheen[:, None]*np.array([10, -4, 14])
    pearl = pearl*(1 - 0.12*seam[:, None])
    col = chrome.copy()
    col[gold] = g[gold]
    col[gi] = pearl
    col = col*(0.62 + 0.38*d['fdet'][:, None]) + gloss(d, 0.2)
    return grade(col, 0.94, 0.0)

def synth(d, seed=5):
    P, nn, u, aa, pt = common(d); n = len(P)
    z = P[:, 2]; zr = (z - ZL)/(ZH - ZL)
    def band(x, a, b): return sstep(a - aa, a + aa, x)*(1 - sstep(b - aa, b + aa, x))
    BASE = np.array([24, 16, 34], np.float32)
    CYAN = np.array([40, 230, 240], np.float32); MAG = np.array([240, 40, 160], np.float32)
    col = np.tile(BASE, (n, 1))*(0.9 + 0.2*fbm3(P3(d, 0.05)*3, 2, seed))[:, None]
    side = np.abs(nn[:, 0]) > 0.5
    # sunset on the slide sides: a half sun rising from the slide's lower edge, cut by bars that thin toward the top
    cu, cz = 0.42, 0.0
    r = np.hypot((u - cu)*4.2, zr - cz)                          # slide is long: squash u so the sun is round
    sun = 1 - sstep(0.95 - 0.02, 0.95 + 0.02, r)
    grad = ramp(np.clip(zr/0.95, 0, 1), [0, 0.45, 1], [[255, 40, 140], [255, 110, 60], [255, 214, 70]])
    bars = np.ones(n)
    for k, (zc, w) in enumerate([(0.12, 0.07), (0.27, 0.055), (0.40, 0.042), (0.51, 0.03), (0.60, 0.02)]):
        bars *= 1 - band(zr, zc - w/2, zc + w/2)
    s_amt = sun*bars*side*pt['slide']
    col = col*(1 - s_amt[:, None]) + grad*s_amt[:, None]
    # neon pinstripes: cyan along the slide top edge and bottom edge, magenta on the frame line
    cy = (band(zr, 0.90, 0.95) + band(zr, 0.03, 0.07))*side*pt['slide']
    col = col*(1 - cy[:, None]) + CYAN*cy[:, None]
    frame = ~pt['slide'] & ~pt['grip'] & ~pt['guard'] & ~pt['ham']
    fl = band(z, ZL - 0.0035, ZL - 0.0024)*side*frame
    col = col*(1 - fl[:, None]) + MAG*fl[:, None]
    col[pt['guard'] | pt['ham']] = MAG
    # grips: perspective grid (horizontal lines bunch toward the top, verticals fan out)
    g = pt['grip']
    gz = (z - P[g, 2].min())/(P[g, 2].max() - P[g, 2].min())
    gu = (u - 0.65)/0.31
    hl = np.zeros(n)
    for k in range(9):                                           # horizontal lines bunch up toward the horizon (top)
        yk = 1 - 1.0/(1 + 0.45*k)
        hl = np.maximum(hl, band(gz, yk*0.92 - 0.006, yk*0.92 + 0.006))
    vl = band(np.abs(np.mod((gu - 0.5)/np.maximum(1 - gz*0.85, 0.15)*5, 1.0) - 0.5), 0.45, 0.5)
    grid = np.clip(hl + vl, 0, 1)*sstep(0.0, 0.25, 1 - gz)
    gc = np.array([40, 20, 60], np.float32)*(1 - grid[:, None]) + CYAN*grid[:, None]
    col[g] = gc[g]
    col[d['fsmall'] & ~pt['guard'] & ~pt['ham']] = BASE
    col = col*(0.6 + 0.4*d['fdet'][:, None]) + gloss(d, 0.1)
    return grade(col, 0.95, 0.0)

if __name__ == '__main__':
    kind, out = sys.argv[1], sys.argv[2]
    d = prep('9mm')
    finish(d, {'royal': royal, 'synth': synth}[kind](d), keep_original=False).save(out); print(out)
