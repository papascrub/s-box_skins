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

if __name__ == '__main__':
    kind, out = sys.argv[1], sys.argv[2]
    d = prep(kind)
    finish(d, {'pickaxe': pickaxe, 'hatchet': hatchet}[kind](d), keep_original=False).save(out); print(out)
