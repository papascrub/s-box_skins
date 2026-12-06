# Two more rock skins, painted in texture space like rock.py (Magma):
#   amethyst: a geode: rough grey crust in patches, the rest faceted purple crystal (Voronoi facets, each lit from its own
#             angle, bright lilac edges, sparkles)
#   glacier:  a rock of old blue ice: pale cyan-white surface with deep blue in the hollows, white frost fractures, trapped
#             air bubbles and a cold sheen
# usage: python3 rock2.py <amethyst|glacier> <out.png> [seed]
import sys
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
sys.path.insert(0, '/home/claude/render')
from rock import blur, sstep, vnoise

def poisson(rng, n, H, W, mind):
    pts = []
    tries = 0
    while len(pts) < n and tries < n*200:
        tries += 1
        p = rng.random(2)*[H, W]
        if all(np.hypot(*(p - q)) > mind for q in pts): pts.append(p)
    return np.array(pts)

def voronoi(H, W, pts, warp=0.0, seed=0):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    if warp:
        yy = yy + (vnoise(H, W, 4, seed + 1) - 0.5)*warp; xx = xx + (vnoise(H, W, 4, seed + 2) - 0.5)*warp
    d, i = cKDTree(pts).query(np.stack([yy.ravel(), xx.ravel()], 1), k=2)
    return (d[:, 1] - d[:, 0]).reshape(H, W), i[:, 0].reshape(H, W), yy, xx

def amethyst(tex, seed=11):
    H, W = tex.shape[:2]; L = tex.mean(2); rng = np.random.default_rng(seed)
    rel = (L - blur(L, 24))/40
    pts = poisson(rng, 420, H, W, 0.028*W)
    edge, cell, yy, xx = voronoi(H, W, pts, 10, seed)
    n = len(pts)
    tone = rng.uniform(0, 1, n)
    cy, cx = pts[cell, 0], pts[cell, 1]
    th = np.arctan2(yy - cy, xx - cx)                         # each cell is a crystal point: its sides face different ways
    r = np.hypot(yy - cy, xx - cx)/(0.028*W)
    lum = 0.50 + 0.38*np.cos(th - 2.3) + 0.30*(tone[cell] - 0.5) + 0.25*np.clip(1 - r*1.6, 0, 1)   # bright tip
    lum = np.clip(lum, 0, 1.25)
    deep = np.array([40, 10, 70]); mid = np.array([118, 46, 168]); hi = np.array([222, 180, 250])
    t = lum[..., None]
    cry = np.where(t < 0.6, deep + (mid - deep)*(t/0.6), mid + (hi - mid)*np.clip((t - 0.6)/0.6, 0, 1))
    cry = cry*(0.9 + 0.2*rel[..., None])
    ed = 1 - sstep(0.6, 1.8, edge)                             # thin dark seams between crystals
    cry = cry*(1 - 0.6*ed[..., None])
    sp = (vnoise(H, W, 160, seed + 3, 1) > 0.93)*sstep(0.6, 1.0, lum)   # sparkles on the lit facets
    cry = cry + np.array([255, 240, 255])*0.6*sp[..., None]
    # grey crust in patches (the outside of the geode), with a white quartz band where crust meets crystal
    m = vnoise(H, W, 3, seed + 4) + (vnoise(H, W, 16, seed + 5) - 0.5)*0.15
    crust = sstep(0.60, 0.62, m)
    band = sstep(0.585, 0.60, m)*(1 - crust)
    stone = np.stack([L*0.30 + 14, L*0.29 + 13, L*0.31 + 15], -1)*(1 + 0.8*rel[..., None])   # dark weathered crust
    col = cry*(1 - band[..., None]) + np.array([226, 222, 232])*(0.85 + 0.15*rel[..., None])*band[..., None]
    col = col*(1 - crust[..., None]) + stone*crust[..., None]
    return np.clip(col, 0, 255)

def glacier(tex, seed=21):
    H, W = tex.shape[:2]; L = tex.mean(2); rng = np.random.default_rng(seed)
    rel = (L - blur(L, 24))/40
    depth = np.clip(0.5 + 0.9*(blur(L, 10) - blur(L, 60))/40 + (vnoise(H, W, 4, seed + 1) - 0.5)*0.9, 0, 1)
    deep = np.array([26, 74, 132]); mid = np.array([110, 178, 218]); top = np.array([222, 240, 248])
    t = depth[..., None]
    col = np.where(t < 0.5, deep + (mid - deep)*(t/0.5), mid + (top - mid)*((t - 0.5)/0.5))
    col = col*(1 + 0.5*rel[..., None])
    # fractures: thin white planes, some with a blue shadow on one side
    pts = poisson(rng, 26, H, W, 0.12*W)
    edge, cell, yy, xx = voronoi(H, W, pts, 60, seed + 3)
    fr = (1 - sstep(0.6, 2.0, edge))*sstep(0.35, 0.5, vnoise(H, W, 3, seed + 4))
    sh = (1 - sstep(2.0, 9.0, edge))*sstep(0.35, 0.5, vnoise(H, W, 3, seed + 4))
    col = col*(1 - 0.25*sh[..., None]) + np.array([20, 60, 120])*0.25*sh[..., None]
    col = col*(1 - fr[..., None]) + np.array([246, 252, 255])*fr[..., None]
    # frost on the base's own crack lines
    hp = blur(L, 3) - L
    frost = sstep(8, 22, hp)*0.8
    col = col*(1 - frost[..., None]) + np.array([240, 248, 252])*frost[..., None]
    # trapped air bubbles: small rings in the deeper ice
    bub = np.zeros((H, W))
    for _ in range(120):
        y, x = rng.random(2)*[H, W]; r = rng.uniform(2, 7)
        y0, y1, x0, x1 = int(max(0, y - r - 3)), int(min(H, y + r + 4)), int(max(0, x - r - 3)), int(min(W, x + r + 4))
        yy2, xx2 = np.mgrid[y0:y1, x0:x1]; dd = np.hypot(yy2 - y, xx2 - x)
        bub[y0:y1, x0:x1] = np.maximum(bub[y0:y1, x0:x1], (1 - sstep(0.6, 1.4, np.abs(dd - r)))*(1 - depth[y0:y1, x0:x1])*1.2)
    col = col*(1 - 0.7*np.clip(bub, 0, 1)[..., None]) + np.array([232, 246, 255])*0.7*np.clip(bub, 0, 1)[..., None]
    # cold sheen: broad soft highlight bands
    sheen = sstep(0.55, 0.8, vnoise(H, W, 2, seed + 6))*0.18
    col = col + np.array([255, 255, 255])*sheen[..., None]
    return np.clip(col, 0, 255)

if __name__ == '__main__':
    kind, out = sys.argv[1], sys.argv[2]
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else None
    tex = np.asarray(Image.open('/home/claude/tex/rock.png').convert('RGB')).astype(np.float32)
    f = {'amethyst': amethyst, 'glacier': glacier}[kind]
    col = f(tex) if seed is None else f(tex, seed)
    Image.fromarray(col.astype(np.uint8)).save(out); print(out)
