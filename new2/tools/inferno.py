# Inferno v2: a gun on fire. Charred black metal; flames rise from the bottom of the gun and lick up the sides in tongues
# (dark red edge -> red -> orange -> yellow-white core), embers glow in cracks on top, the barrel is heat-tinted.
# Flames are laid in 3D: a noise field stretched upward and domain-warped, cut by height, so tongues are continuous across
# parts and the same size everywhere.
# usage: python3 inferno.py <gun> <out.png> [seed]
import sys
sys.path.insert(0, '/home/claude/render')
from ns import *

FIRE_X = [0.00, 0.18, 0.40, 0.65, 0.85, 1.00]
FIRE_C = [[70, 6, 2], [150, 18, 4], [215, 52, 8], [246, 122, 18], [255, 196, 64], [255, 236, 160]]

def inferno(d, seed=5, line=0.70, phase=None, rise=0.9, cache=None):
    # cache: a dict shared by all frames of one animation (same gun and seed). What does not move is then worked out once.
    def once(name, make):
        if cache is None: return make()
        key = (name, seed)
        if key not in cache: cache[key] = make()
        return cache[key]
    P, N = d['fP'], d['fN']; n = len(P); S = d['S']
    nn = N/np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]
    lo, hi = np.array(d['lo']), np.array(d['hi'])
    h = (P[:, 2] - lo[2])/(hi[2] - lo[2])                       # 0 bottom .. 1 top of the gun
    # flame field: coordinates stretched upward (tall tongues), warped sideways
    Q = np.stack([P[:, 0], P[:, 1], P[:, 2]], 1)/(0.05*S)
    W = once('warp', lambda: np.stack([fbm3(Q*0.9, 3, seed + 1), fbm3(Q*0.9, 3, seed + 2), fbm3(Q*0.9, 3, seed + 3)], 1) - 0.5)
    Qs = Q + W*np.array([0.6, 1.6, 0.6])
    T = np.stack([Qs[:, 0]*1.2, Qs[:, 1]*2.2, Qs[:, 2]*0.45], 1)
    if phase is None:
        tongue = fbm3(T, 4, seed + 4)
    else:   # animated: two layers drifting down the noise (flames rise), cross-faded so the loop is seamless
        tongue = 0
        for k, off in enumerate((0.0, 0.5)):
            p = (phase + off) % 1.0
            wgt = 1 - abs(2*p - 1)
            Tk = T - np.array([0, 0, 1.0])*rise*(p - 0.5) + np.array([0, 0, 7.0])*k
            tongue = tongue + wgt*fbm3(Tk, 4, seed + 4)
        tongue = 0.5 + (tongue - 0.5)*1.25          # the blend is a little flatter than one layer
    fire = tongue + (line - h)*1.6                              # more fire low on the gun
    inner = tongue + (line - h)*0.55                            # heat follows the tongues, not just height
    heat = np.clip((inner - 0.30)/0.55, 0, 1)*sstep(0.50, 0.62, fire)
    heat = 0.78*heat**1.3                                       # mostly red/orange, yellow only in the cores
    edge = sstep(0.47, 0.53, fire)
    col_fire = ramp(heat, FIRE_X, FIRE_C)
    # charred metal: black with soot variation, a few glowing ember cracks
    Pn = P3(d, 0.05)
    base = once('soot', lambda: black_metal(d, (20, 18, 18))*(0.85 + 0.3*fbm3(Pn*3, 3, seed + 6))[:, None])
    crack = once('crack', lambda: (1 - sstep(0.008, 0.025, np.abs(fbm3(Pn*5, 4, seed + 7) - 0.5)))*sstep(0.45, 0.65, fbm3(Pn*1.5, 2, seed + 8)))
    if phase is not None:   # embers breathe, each patch in its own rhythm
        crack = crack*(0.70 + 0.30*np.sin(2*np.pi*(phase + once('breath', lambda: fbm3(Pn*0.8, 2, seed + 9))*2)))
    base = base*(1 - crack[:, None]) + np.array([230, 70, 10], np.float32)*crack[:, None]*0.85
    # scorched halo just outside the flames
    halo = sstep(0.38, 0.50, fire)*(1 - edge)
    base = base*(1 - 0.6*halo[:, None]) + np.array([110, 22, 4], np.float32)*0.6*halo[:, None]
    col = base*(1 - edge[:, None]) + col_fire*edge[:, None]
    # heat-tinted barrel (gold -> purple -> blue toward the muzzle)
    if d['gun'] == 'm4':
        bar = M(d, 'barrel')
        t = np.clip(1 - d['ft']/0.35, 0, 1)
        tint = ramp(t, [0, 0.35, 0.65, 1], [[30, 24, 20], [96, 64, 28], [70, 36, 84], [34, 52, 110]])
        col[bar] = (tint*(0.55 + 0.45*d['fdet'][:, None]) + gloss(d, 0.2))[bar]
    col = col*(0.62 + 0.38*d['fdet'][:, None])
    return col

if __name__ == '__main__':
    gun, out = sys.argv[1], sys.argv[2]
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    d = prep(gun)
    finish(d, inferno(d, seed), keep_original=False).save(out); print(out)
