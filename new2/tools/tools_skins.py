# Tool skins. Both tools have mirrored UVs (both sides of a head share texels), so patterns are symmetric, no text.
#   pickaxe magma:      black forged head split by glowing lava cracks, the two points white-hot -> orange -> red,
#                       charred handle with embers that fade toward the hand, black iron band
#   hatchet damascus:   Damascus head (folded-steel layers, mid grey with dark lines), polished bright bevel along the
#                       cutting edge, charred (burnt) wood handle with raised grain
# usage: python3 tools_skins.py <pickaxe|hatchet> <out.png>
import sys
sys.path.insert(0, '/home/claude/render')
from ns import *
from gold import edges

def cracks(Pn, scale, seed, width=0.012):
    c = np.abs(fbm3(Pn*scale, 4, seed) - 0.5)
    return 1 - sstep(width*0.6, width*1.8, c)

def pickaxe(d, seed=4):
    P = d['fP']; n = len(P); isl = d['fisl']
    tex = d['tex'].reshape(-1, 3)[d['idx']].astype(np.float32)
    head = np.isin(isl, [2, 3, 5]); handle = np.isin(isl, [1, 6]); band = isl == 4
    Pn = P3(d, 0.05)
    hx = np.abs(P[:, 0])                                           # distance along the pick from the handle
    tipheat = sstep(0.17, 0.31, hx)                                # the points glow
    # head: black forged iron with lava cracks, hotter toward the points
    iron = black_metal(d, (24, 22, 22))*(0.85 + 0.3*fbm3(Pn*4, 3, seed))[:, None]
    cr = np.clip(cracks(Pn, 2.2, seed + 1, 0.020) + 0.5*cracks(Pn, 4.5, seed + 2, 0.014), 0, 1)
    glowc = np.clip(cr*(0.55 + 0.45*tipheat) + tipheat**1.5*0.9, 0, 1)
    heat = ramp(np.clip(glowc*(0.6 + 0.4*tipheat) + 0.35*tipheat**2, 0, 1),
                [0, 0.25, 0.5, 0.75, 1], [[60, 8, 2], [170, 30, 4], [236, 92, 12], [255, 170, 50], [255, 230, 150]])
    hc = iron*(1 - glowc[:, None]) + heat*glowc[:, None]
    hc += np.array([150, 30, 4], np.float32)*(0.25*tipheat*(1 - glowc))[:, None]   # red heat bleeding into the iron
    # handle: charred wood keeping the grain, embers in cracks that fade toward the bottom
    zt = np.clip((P[:, 2] - 0.0)/0.36, 0, 1)                      # 0 lower handle .. 1 under the head
    char = tex*np.array([0.30, 0.25, 0.22], np.float32)
    grain_hi = np.clip(tex.mean(1) - np.median(tex[handle].mean(1)) if handle.any() else 0, 0, 60)[:, None]
    char = char + grain_hi*np.array([0.5, 0.35, 0.25])            # raised grain catches a little light
    ec = cracks(Pn, 3.0, seed + 3, 0.016)*sstep(0.35, 0.9, zt)
    wc = char*(1 - ec[:, None]) + np.array([235, 100, 18], np.float32)*ec[:, None]
    col = np.where(head[:, None], hc, np.where(handle[:, None], wc, black_metal(d, (30, 30, 32))))
    col = col*(0.6 + 0.4*d['fdet'][:, None])
    return col

def hatchet(d, seed=6):
    P = d['fP']; n = len(P); isl = d['fisl']
    tex = d['tex'].reshape(-1, 3)[d['idx']].astype(np.float32)
    head = isl == 2; handle = np.isin(isl, [1, 3, 4])
    Pn = P3(d, 0.05)
    # Damascus: layers along the blade, warped and twisted, read on the head's sides (y along, z up)
    w = fbm3(Pn*2.2, 3, seed) - 0.5
    lay = (P[:, 1]*1.0 + P[:, 2]*0.6)/0.0045 + w*9 + 3*np.sin(P[:, 2]/0.012 + w*4)
    lines = 1 - sstep(0.08, 0.22, np.abs(np.mod(lay, 1.0) - 0.5))
    steel = np.array([150, 152, 156], np.float32)*(0.88 + 0.16*fbm3(Pn*6, 2, seed + 1))[:, None]
    dam = steel*(1 - 0.55*lines[:, None])
    # polished bevel along the cutting edge (front of the head), with a crisp edge line
    ed = sstep(0.115, 0.140, P[:, 1])
    bevel = np.array([212, 214, 218], np.float32)*(0.9 + 0.1*fbm3(np.stack([Pn[:, 0], Pn[:, 1]*0.3, Pn[:, 2]*6], 1), 2, seed + 2))[:, None]
    hc = dam*(1 - ed[:, None]) + bevel*ed[:, None]
    hc = hc*(1 - 0.35*sstep(0.0, 0.03, -P[:, 1] + 0.0)[:, None])            # darker forged poll at the back
    hc = hc + edges(d)[:, None]*40
    # handle: charred wood, deep black-brown with the grain raised
    L = tex.mean(1); med = np.median(L[handle]) if handle.any() else 100
    char = tex*np.array([0.26, 0.21, 0.18], np.float32) + np.clip(L - med, 0, 70)[:, None]*np.array([0.55, 0.40, 0.28])
    col = np.where(head[:, None], hc, np.where(handle[:, None], char, black_metal(d, (30, 30, 32))))
    col = col*(0.6 + 0.4*d['fdet'][:, None]) + gloss(d, 0.15)*head[:, None]
    return grade(col, 0.94, 0.0)

def pickaxe_amethyst(d, seed=12):
    """head of purple crystal (3D Voronoi points, each lit by its angle around its centre), black ebony handle,
    silver band"""
    from scipy.spatial import cKDTree
    P, N = d['fP'], d['fN']; n = len(P); isl = d['fisl']
    tex = d['tex'].reshape(-1, 3)[d['idx']].astype(np.float32)
    head = np.isin(isl, [2, 3, 5]); handle = np.isin(isl, [1, 6]); band = isl == 4
    rng = np.random.default_rng(seed)
    hi = np.where(head)[0]
    sites = P[hi][rng.choice(len(hi), size=len(hi)//1500, replace=False)]
    dist, cid = cKDTree(sites).query(P[hi], k=2)
    c = sites[cid[:, 0]]; dv = P[hi] - c
    th = np.arctan2(dv[:, 2], dv[:, 0] + dv[:, 1])
    tone = rng.uniform(0, 1, len(sites))[cid[:, 0]]
    R = np.median(dist[:, 0])*2
    lum = 0.5 + 0.38*np.cos(th - 2.3) + 0.3*(tone - 0.5) + 0.25*np.clip(1 - dist[:, 0]/R, 0, 1)
    seam = 1 - sstep(0.0, R*0.12, dist[:, 1] - dist[:, 0])
    t = np.clip(lum, 0, 1.2)[:, None]
    deep = np.array([40, 10, 70]); mid = np.array([118, 46, 168]); hi_c = np.array([222, 180, 250])
    cry = np.where(t < 0.6, deep + (mid - deep)*(t/0.6), mid + (hi_c - mid)*np.clip((t - 0.6)/0.6, 0, 1))
    cry = cry*(1 - 0.55*seam[:, None])
    ax = np.abs(P[hi, 0]); tip = sstep(0.24, 0.31, ax)               # points: clear pale quartz tips
    cry = cry*(1 - tip[:, None]) + np.array([235, 225, 245])*tip[:, None]
    col = np.zeros((n, 3), np.float32)
    col[hi] = cry
    L = tex.mean(1); med = np.median(L[handle]) if handle.any() else 100
    ebony = tex*np.array([0.20, 0.17, 0.18], np.float32) + np.clip(L - med, 0, 70)[:, None]*np.array([0.35, 0.28, 0.32])
    col[handle] = ebony[handle]
    nn = N/np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]
    silver = ramp(np.clip(0.55 + 0.4*nn[:, 2] + 0.2*edges(d), 0, 1), [0, 0.5, 1], [[70, 72, 78], [170, 172, 180], [240, 240, 246]])
    col[band] = silver[band]
    col = col*(0.62 + 0.38*d['fdet'][:, None]) + gloss(d, 0.12)
    return grade(col, 0.95, 0.0)

def hatchet_glacier(d, seed=14):
    """an ice-forged head: deep blue at the poll fading to pale frosted ice at the edge, white fractures, frost on the
    edges; a pale frost-bitten handle"""
    P = d['fP']; n = len(P); isl = d['fisl']
    tex = d['tex'].reshape(-1, 3)[d['idx']].astype(np.float32)
    head = isl == 2; handle = np.isin(isl, [1, 3, 4])
    Pn = P3(d, 0.05)
    t = np.clip((P[:, 1] + 0.044)/0.196, 0, 1)                      # 0 poll .. 1 cutting edge
    depth = np.clip(t*0.9 + 0.35*(fbm3(Pn*2.5, 3, seed) - 0.5), 0, 1)
    ice = ramp(depth, [0, 0.4, 0.75, 1], [[22, 60, 120], [70, 140, 200], [160, 210, 236], [235, 246, 252]])
    fr = cracks(Pn, 2.6, seed + 1, 0.012)*sstep(0.35, 0.55, fbm3(Pn*1.2, 2, seed + 2))
    ice = ice*(1 - fr[:, None]) + np.array([245, 250, 255])*fr[:, None]
    e = edges(d)
    ice = ice + e[:, None]*np.array([70, 70, 60])                    # frosted edges
    sp = sstep(0.78, 0.9, fbm3(Pn*18, 2, seed + 3))                  # frost crystals
    ice = ice*(1 - 0.5*sp[:, None]) + 240*0.5*sp[:, None]
    L = tex.mean(1); med = np.median(L[handle]) if handle.any() else 100
    wood = np.clip((L - med)/60, -1, 1)
    pale = np.array([150, 160, 170], np.float32)*(1 + 0.35*wood)[:, None]
    frost = sstep(0.30, 0.36, P[:, 2]) * 0 + sstep(0.26, 0.34, P[:, 2])   # frost creeping down from the head
    frost = np.clip(frost + 0.4*sstep(0.6, 0.8, fbm3(Pn*4, 3, seed + 4))*sstep(0.15, 0.3, P[:, 2]), 0, 1)
    hcol = pale*(1 - 0.6*frost[:, None]) + np.array([232, 242, 250])*0.6*frost[:, None]
    col = np.where(head[:, None], ice, np.where(handle[:, None], hcol, black_metal(d, (30, 30, 32))))
    col = col*(0.62 + 0.38*d['fdet'][:, None]) + gloss(d, 0.18)*head[:, None]
    return grade(col, 0.94, 0.0)

def hatchet_magma(d, seed=4):
    """the Magma Pick Axe's style on the hatchet: black forged head with lava cracks, the cutting edge white-hot,
    charred handle with embers just under the head"""
    P = d['fP']; n = len(P); isl = d['fisl']
    tex = d['tex'].reshape(-1, 3)[d['idx']].astype(np.float32)
    head = isl == 2; handle = np.isin(isl, [1, 3, 4])
    Pn = P3(d, 0.05)
    edgeheat = sstep(0.09, 0.15, P[:, 1])                          # toward the cutting edge
    iron = black_metal(d, (24, 22, 22))*(0.85 + 0.3*fbm3(Pn*4, 3, seed))[:, None]
    cr = np.clip(cracks(Pn, 2.2, seed + 1, 0.020) + 0.5*cracks(Pn, 4.5, seed + 2, 0.014), 0, 1)
    glowc = np.clip(cr*(0.55 + 0.45*edgeheat) + edgeheat**1.5*0.9, 0, 1)
    heat = ramp(np.clip(glowc*(0.6 + 0.4*edgeheat) + 0.35*edgeheat**2, 0, 0.86),
                [0, 0.25, 0.5, 0.75, 1], [[60, 8, 2], [170, 30, 4], [236, 92, 12], [255, 170, 50], [255, 230, 150]])
    hc = iron*(1 - glowc[:, None]) + heat*glowc[:, None]
    hc += np.array([150, 30, 4], np.float32)*(0.25*edgeheat*(1 - glowc))[:, None]
    char = tex*np.array([0.30, 0.25, 0.22], np.float32)
    L = tex.mean(1); med = np.median(L[handle]) if handle.any() else 100
    char = char + np.clip(L - med, 0, 60)[:, None]*np.array([0.5, 0.35, 0.25])
    zt = np.clip((P[:, 2] - 0.05)/0.30, 0, 1)                      # 0 bottom of the handle .. 1 under the head
    ec = cracks(Pn, 3.0, seed + 3, 0.016)*sstep(0.72, 1.0, zt)
    wc = char*(1 - ec[:, None]) + np.array([235, 100, 18], np.float32)*ec[:, None]
    col = np.where(head[:, None], hc, np.where(handle[:, None], wc, black_metal(d, (30, 30, 32))))
    return col*(0.6 + 0.4*d['fdet'][:, None])

def pickaxe_damascus(d, seed=6):
    """the Damascus Hatchet's style on the pick axe: folded-steel head, polished bright points, charred handle,
    dark iron band"""
    P = d['fP']; n = len(P); isl = d['fisl']
    tex = d['tex'].reshape(-1, 3)[d['idx']].astype(np.float32)
    head = np.isin(isl, [2, 3, 5]); handle = np.isin(isl, [1, 6]); band = isl == 4
    Pn = P3(d, 0.05)
    w = fbm3(Pn*2.2, 3, seed) - 0.5
    ax = np.abs(P[:, 0])
    lay = (ax*1.0 + P[:, 2]*0.6)/0.008 + w*7 + 3*np.sin(P[:, 2]/0.012 + w*4)    # layers along each arm
    lines = 1 - sstep(0.08, 0.22, np.abs(np.mod(lay, 1.0) - 0.5))
    steel = np.array([150, 152, 156], np.float32)*(0.88 + 0.16*fbm3(Pn*6, 2, seed + 1))[:, None]
    dam = steel*(1 - 0.55*lines[:, None])
    tip = sstep(0.25, 0.30, ax)                                    # polished points
    bevel = np.array([212, 214, 218], np.float32)*(0.9 + 0.1*fbm3(Pn*3, 2, seed + 2))[:, None]
    hc = dam*(1 - tip[:, None]) + bevel*tip[:, None]
    hc = hc*(1 - 0.30*(isl == 3)[:, None])                          # the collar around the handle a little darker
    hc = hc + edges(d)[:, None]*40
    L = tex.mean(1); med = np.median(L[handle]) if handle.any() else 100
    char = tex*np.array([0.26, 0.21, 0.18], np.float32) + np.clip(L - med, 0, 70)[:, None]*np.array([0.55, 0.40, 0.28])
    col = np.where(head[:, None], hc, np.where(handle[:, None], char, black_metal(d, (34, 34, 36))))
    col = col*(0.6 + 0.4*d['fdet'][:, None]) + gloss(d, 0.15)*head[:, None]
    return grade(col, 0.94, 0.0)

if __name__ == '__main__':
    kind, out = sys.argv[1], sys.argv[2]
    fn = {'pickaxe': pickaxe, 'hatchet': hatchet, 'pickaxe_amethyst': pickaxe_amethyst, 'hatchet_glacier': hatchet_glacier,
          'hatchet_magma': hatchet_magma, 'pickaxe_damascus': pickaxe_damascus}[kind]
    d = prep(kind.split('_')[0])
    finish(d, fn(d), keep_original=False).save(out); print(out)
