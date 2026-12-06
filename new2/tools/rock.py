# Magma Rock: the stock rock turned to black volcanic basalt, split by glowing lava cracks.
# Painted in texture space (the rock's UVs are one projection, front and back share texels), on top of the base
# texture's own relief so the rock keeps its shape and grain. Cracks = a warped Voronoi crack network + the dark crack
# lines already in the base texture; each crack has a yellow-hot core, orange body and a red glow fading into the stone.
# usage: python3 rock.py <out.png> [seed]
import sys
import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage
from scipy.spatial import cKDTree

def blur(a, r): return ndimage.gaussian_filter(a, r)
def sstep(a, b, x): t = np.clip((x - a)/(b - a), 0, 1); return t*t*(3 - 2*t)

def vnoise(H, W, scale, seed, octaves=4):
    rng = np.random.default_rng(seed); out = np.zeros((H, W)); amp = 1; tot = 0
    for o in range(octaves):
        s = max(2, int(scale*2**o))
        g = rng.random((s + 1, s + 1))
        y = np.linspace(0, s, H, endpoint=False); x = np.linspace(0, s, W, endpoint=False)
        out += amp*ndimage.map_coordinates(g, np.meshgrid(y, x, indexing='ij'), order=3, mode='wrap'); tot += amp; amp *= 0.5
    return out/tot

def stretch_mask(H, W):
    """1 on faces with normal texel density, 0 where a face is squeezed into few texels (edge-on to the rock's UV
    projection): a crack there smears into a big yellow patch. Per texel the worst triangle covering it counts."""
    sys.path.insert(0, '/home/claude/render')
    from skinlib import load_obj
    from PIL import ImageDraw
    V, T, N, fv, ft, fn = load_obj('/home/claude/model/rock.obj')
    UV = np.stack([T[:, 0]*W, (1 - T[:, 1])*H], 1)
    a3 = 0.5*np.linalg.norm(np.cross(V[fv[:, 1]] - V[fv[:, 0]], V[fv[:, 2]] - V[fv[:, 0]]), axis=1)
    u = UV[ft]; a2 = 0.5*np.abs((u[:, 1, 0] - u[:, 0, 0])*(u[:, 2, 1] - u[:, 0, 1]) - (u[:, 2, 0] - u[:, 0, 0])*(u[:, 1, 1] - u[:, 0, 1]))
    st = np.sqrt(a3/np.maximum(a2, 1e-6)); st = st/np.median(st)
    m = Image.new('F', (W, H), 0.0); dr = ImageDraw.Draw(m)
    for k in np.argsort(st):                      # worst last, so it wins where faces overlap
        dr.polygon([tuple(p) for p in u[k]], fill=float(st[k]))
    sm = np.asarray(m)
    return blur(1 - sstep(1.6, 3.0, sm), 2)

def magma(tex, seed=3):
    H, W = tex.shape[:2]; L = tex.mean(2)
    flat = stretch_mask(H, W)
    rng = np.random.default_rng(seed)
    # --- crack network: distance to the 2nd-nearest minus nearest Voronoi site, on warped coordinates
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    wx = (vnoise(H, W, 4, seed + 1) - 0.5)*70; wy = (vnoise(H, W, 4, seed + 2) - 0.5)*70
    pts = []
    while len(pts) < 44:                                        # Poisson-disk sites: no tiny cells (they fill solid)
        p = rng.random(2)*[H, W]
        if all(np.hypot(*(p - q)) > 0.09*W for q in pts): pts.append(p)
    pts = np.array(pts)
    d, _ = cKDTree(pts).query(np.stack([(yy + wy).ravel(), (xx + wx).ravel()], 1), k=2)
    edge = (d[:, 1] - d[:, 0]).reshape(H, W)
    jag = (vnoise(H, W, 24, seed + 3) - 0.5)*5                 # rough crack edges
    width = 2.2 + 3.0*vnoise(H, W, 3, seed + 4)                  # cracks widen and narrow
    net = 1 - sstep(width*0.5, width*0.5 + 1.5, edge + jag)
    net *= sstep(0.25, 0.45, vnoise(H, W, 3, seed + 5))           # some cracks fade out (not a perfect web)
    # the base texture's own dark crack lines glow too
    hp = blur(L, 3) - L
    own = sstep(10, 24, hp)
    core = np.clip(np.maximum(net, own*0.9), 0, 1)
    glow = np.clip(blur(core, 6)*2.2 + blur(core, 18)*1.2, 0, 1)*flat
    core = core*flat
    # --- basalt: very dark, slightly warm, keeps the base relief
    rel = (L - blur(L, 24))/40                                   # local relief from the base texture
    basalt = np.stack([38, 34, 32], -1)*(1 + 1.6*rel[..., None])*(0.85 + 0.3*vnoise(H, W, 6, seed + 6)[..., None])
    speck = (vnoise(H, W, 90, seed + 7, 2) > 0.80)*0.35          # glassy specks
    basalt = basalt*(1 + speck[..., None])
    col = basalt
    col = col + np.array([150, 30, 4])*(glow*0.55)[..., None]                       # red heat in the stone
    hot = np.clip(core*1.1, 0, 1)
    lava = np.array([238, 92, 12])*(1 - sstep(0.6, 1.0, hot))[..., None] + np.array([255, 190, 60])*sstep(0.6, 1.0, hot)[..., None]
    col = col*(1 - hot[..., None]) + lava*hot[..., None]
    return np.clip(col, 0, 255)

if __name__ == '__main__':
    out = sys.argv[1]; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    tex = np.asarray(Image.open('/home/claude/tex/rock.png').convert('RGB')).astype(np.float32)
    Image.fromarray(magma(tex, seed).astype(np.uint8)).save(out); print(out)
