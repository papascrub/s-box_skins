# Solid Gold P250 (2026-12-23): gold.py's metal, tuned for the pistol:
#  - edge highlights are held back where edges are dense (slide serrations, grip stippling), so grooves stay dark lines
#  - stronger, sharper diagonal reflections on the flat slide / frame sides; grip smoother and a cleaner yellow gold
#  - dark sights (front marker white) and a deeper gold on the faces the player looks at when aiming
# usage: python3 gold_p250.py <out.png>
import sys; sys.path.insert(0, '/home/claude/render')
from ns import *
from gold import edges
from PIL import Image, ImageDraw
BLACK_SIGHTS = '--black-sights' in sys.argv
RX = [0.00, 0.28, 0.52, 0.74, 0.92, 1.12]
RC = [[38, 19, 2], [104, 58, 7], [184, 120, 20], [230, 166, 42], [250, 204, 88], [255, 238, 172]]
SIGHTS = {33, 40, 62, 72, 78, 75, 76}
def gold(d):
    P, N = d['fP'], d['fN']; S = d['S']; isl = d['fisl']
    nn = N/np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]; nz, nx, ny = nn[:, 2], nn[:, 0], nn[:, 1]
    env = np.interp(nz, [-1, -0.45, -0.1, 0.12, 0.32, 0.6, 1], [0.34, 0.44, 0.60, 0.64, 0.36, 0.84, 0.92]).astype(np.float32)
    env -= 0.03*nx
    Pn = P3(d, 0.05)
    env += 0.07*(fbm3(np.stack([Pn[:, 0]*8, Pn[:, 1]*0.6, Pn[:, 2]*8], 1), 3, 71) - 0.5)
    side = sstep(0.35, 0.75, np.abs(nx)); grip = M(d, 'poly') & (d['fzn'] < 0.70); gw = M(d, 'poly')*(1 - sstep(0.52, 0.70, d['fzn']))
    # reflections: two crisp diagonal light bands and a dark one, repeating along the gun
    ph = (P[:, 1] + P[:, 2]*0.55)/0.115; f = ph - np.floor(ph)
    band = sstep(0.10, 0.20, f)*(1 - sstep(0.34, 0.50, f)) + 0.6*sstep(0.56, 0.60, f)*(1 - sstep(0.64, 0.68, f))
    env += side*(0.30*band - 0.12)*(1 - 0.4*gw)
    e = edges(d); H, W = d['L'].shape
    dens = blur(unflat(d, e), 9*d['RS']).ravel()[d['idx']]                 # how crowded the edges are here
    lines = detail(d['L'], 6*d['RS'], 0.2, 1.8).ravel()[d['idx']]           # grooves (dark) and ridges (light)
    env += 0.26*e*(1 - sstep(0.08, 0.22, dens))
    det = d['fdet']*(1 - 0.55*gw) + 0.55*gw
    env = env*(0.42 + 0.58*np.clip(det, 0.5, 1.08))
    crowd = sstep(0.10, 0.28, dens)*(1 - gw)
    env *= 1 + crowd*np.clip(lines - 1, -0.55, 0.08)
    # grip: a round, polished handle -> bright and dark bands by the direction the surface faces
    ang = np.arctan2(np.abs(nx), ny)                                        # 0 = back of the grip, pi/2 = side, pi = front
    g_env = np.interp(ang, [0, .35, .62, .85, 1.15, 1.45, 1.75, 2.2, 2.7, 3.15], [.60, .50, .88, .62, .50, .66, .58, .84, .46, .56])
    g_env += 0.16*side*(band - 0.4)
    w = gw*(1 - sstep(0.6, 0.85, np.abs(nz))); env = env*(1 - w) + w*g_env*(0.55 + 0.45*np.clip(d['fdet'], 0.5, 1.4))
    env = env + 0.04*np.clip(d['fL']/255.0 - 0.45, 0, 0.5)*(1 - crowd)        # polished hot spots, still gold
    env = 0.60 + (env - 0.565)*1.42                                         # polished metal: deeper darks, brighter lights
    back = ny > 0.6                                                          # faces turned to the player
    env *= 1 - 0.20*back*(1 - gw)
    col = ramp(np.clip(env, 0.06, 1.12), RX, RC)
    col = grade(col, 0.86, 0.0)
    # v2 (user, 2026-12-23): sights gold like the rest, and the front post keeps the stock texture's arrow, in black
    if BLACK_SIGHTS: s = np.isin(isl, list(SIGHTS | {67})); col[s] = black_metal(d, (26, 24, 22))[s]
    else: s = np.isin(isl, [33]); col[s] *= 0.72                       # rear sight one shade deeper, so the notch reads against the slide
    mk = isl == 55; k = 8; A = Image.new('L', (60*k, 90*k), 0); c = ImageDraw.Draw(A); q = lambda *p: [((x-255)*k, (y-550)*k) for x, y in p]
    c.polygon(q((281, 557.5), (297, 583), (265, 583)), fill=255); c.ellipse(q((274.5, 576), (287.5, 590)), fill=0)
    A = np.asarray(A.resize((60, 90), Image.LANCZOS), np.float32)/255; m = np.zeros(d['L'].shape, np.float32); m[550:640, 255:315] = A
    ar = m.ravel()[d['idx']][:, None]; post = np.array([236, 182, 62.])      # plain bright gold behind the arrow
    col[mk] = (post*(1 - ar) + np.array([12, 10, 8.])*ar)[mk]
    return col
if __name__ == '__main__':
    d = prep('p250'); finish(d, gold(d), keep_original=False).save(sys.argv[1])
