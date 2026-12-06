# Carbon: glossy 2x2 twill carbon fibre over a clear coat.
#  - the weave is laid in 3D (triplanar: each face takes the two axes it lies along), tows 3 mm wide (~5 texels on the
#    M4) so it reads in game and doesn't alias;
#  - each tow is rounded (shaded across its width), has fine fibres along it, and the two directions catch the light
#    differently (warp bright, weft dark), which is what makes carbon read as carbon;
#  - a clear coat on top: a baked studio reflection from the surface normal, bright bevels, the model's own crevices.
# usage: python3 carbon.py <gun> <out.png> [tow_mm]
import sys
sys.path.insert(0, '/home/claude/render')
from ns import *
from gold import edges

def weave(u, v, w, aa):
    """2/2 twill. returns (over_is_u, across, along) per point: which tow is on top, position across it (0..1), along"""
    i = np.floor(u/w).astype(np.int64); j = np.floor(v/w).astype(np.int64)
    fu = u/w - i; fv = v/w - j
    over_u = np.mod(i - j, 4) < 2               # tow running along u is on top
    across = np.where(over_u, fv, fu)           # position across the visible tow
    along = np.where(over_u, u, v)
    i0 = i - np.mod(i - j, 4); j0 = j - np.mod(j - i - 1, 4)
    seg = np.where(over_u, (u/w - i0)/2, (v/w - j0)/2)   # 0..1 along the visible stretch (dives under at both ends)
    return over_u, across, along, seg

def carbon(d, tow_mm=3.0):
    P, N = d['fP'], d['fN']; n = len(P); S = d['S']
    nn = N/np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]
    total = sum(r['area_cm2'] for r in d['inf'].values()); texel = np.sqrt(total/1e4/n)
    w = tow_mm/1000*S
    ax = np.abs(nn).argmax(1)
    u = np.where(ax == 1, P[:, 0], P[:, 1])                 # along the gun where possible
    v = np.where(ax == 2, P[:, 0], P[:, 2])
    over_u, across, along, seg = weave(u, v, w, texel)
    prof = np.sin(np.pi*np.clip(across, 0, 1))**0.6         # rounded tow: bright crown, dark edges
    gap = sstep(0.0, 0.10, across)*sstep(1.0, 0.90, across)  # thin dark seam between tows
    rng = np.random.default_rng(3)
    fib = fbm3(np.stack([along/(w*6), across*3 + np.floor(np.where(over_u, v, u)/w)*7.3, np.zeros(n)], 1), 3, 91)
    # sheen: warp tows catch more light than weft; a slow large variation so the weave "shimmers" across panels
    Pn = P3(d, 0.05)
    big = fbm3(Pn*1.4, 3, 93)
    sheen = np.where(over_u, 0.85 + 0.30*(big - 0.5), 0.45 + 0.25*(0.5 - big))
    dive = np.sin(np.pi*np.clip(seg, 0, 1))**0.45       # darker where the tow dips under its neighbour
    gap = np.maximum(gap, 0.55)
    lum = sheen*(0.60 + 0.40*prof)*(0.55 + 0.45*dive)*gap*(0.85 + 0.30*(fib - 0.5))
    dark = np.array([10, 11, 12], np.float32); lite = np.array([66, 68, 72], np.float32)
    col = dark + (lite - dark)*np.clip(lum, 0, 1.2)[:, None]
    # clear coat: studio reflection by normal, bevel highlights, crevices
    nz = nn[:, 2]
    env = np.interp(nz, [-1, -0.3, 0.05, 0.3, 0.7, 1], [0.0, 0.01, 0.045, 0.01, 0.13, 0.20]).astype(np.float32)
    side = np.clip((np.abs(nn[:, 0]) - 0.35)/0.4, 0, 1)
    sweep = np.sin(2*np.pi*(P[:, 1]*1.0 + P[:, 2]*2.2)/(0.30*S) + 1.3)
    env += 0.07*side*np.clip(sweep, 0, 1)**2
    e = edges(d)
    col = col + np.array([200, 205, 215], np.float32)*(env + 0.16*e)[:, None]
    col = col*(0.45 + 0.55*d['fdet'][:, None]) + gloss(d, 0.12)
    small = d['fsmall']                                      # pins, controls, sights: satin black metal
    col[small] = black_metal(d)[small]
    return grade(col, 0.90, 0.0)

if __name__ == '__main__':
    gun, out = sys.argv[1], sys.argv[2]
    tow = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0
    d = prep(gun)
    finish(d, carbon(d, tow), keep_original=False).save(out); print(out)
