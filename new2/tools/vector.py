# Vector (9mm Pistol): bold sci-fi panels in the spirit of the Asiimov: an off-white slide with a black rear block
# cut on a slant, a hazard-orange stripe along the slide and an orange trigger guard / hammer, black frame, grips with a
# white slash. Layout in side coordinates (u: muzzle 0 .. back 1, z in metres) so it is the same on both sides.
# usage: python3 vector.py <out.png>
import sys
sys.path.insert(0, '/home/claude/render')
from ns import *

WHITE = np.array([226, 224, 218], np.float32)
BLACK = np.array([30, 31, 33], np.float32)
ORANGE = np.array([232, 98, 20], np.float32)

def vector(d):
    P, N = d['fP'], d['fN']; n = len(P)
    nn = N/np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]
    muz = P[d['ft'] < 0.03, 1].mean(); back = P[d['ft'] > 0.97, 1].mean()
    u = (P[:, 1] - muz)/(back - muz); z = P[:, 2]
    total = sum(r['area_cm2'] for r in d['inf'].values()); aa = np.sqrt(total/1e4/n)*1.2
    def band(x, a, b): return sstep(a - aa, a + aa, x)*(1 - sstep(b - aa, b + aa, x))
    slide = M(d, 'slide'); grip = M(d, 'grip'); guard = M(d, 'guard'); ham = M(d, 'hammer')
    side = np.abs(nn[:, 0]) > 0.5; top = nn[:, 2] > 0.5
    zl, zh = 0.0208, 0.0444
    zr = (z - zl)/(zh - zl)                                     # 0 bottom .. 1 top of the slide side
    col = np.tile(BLACK, (n, 1))
    # --- slide: white front, black rear block on a slant, orange stripe low along it
    cut = u + (zr - 0.5)*0.10*(zh - zl)/0.02 - 0.70              # > 0: black block
    blk = sstep(-0.003, 0.003, cut)
    sc = np.tile(WHITE, (n, 1))
    stripe = band(z, zl + 0.0030, zl + 0.0062)*(1 - sstep(-0.05, -0.044, cut + 0.0*u))   # ends before the block
    tip = sstep(-0.012, -0.006, u - 0.0)                       # start a little behind the muzzle face
    stripe *= tip
    pin = band(z, zl + 0.0072, zl + 0.0080)*(1 - sstep(-0.08, -0.074, cut))            # thin black pinstripe above
    sc = sc*(1 - stripe[:, None]) + ORANGE*stripe[:, None]
    sc = sc*(1 - pin[:, None]) + BLACK*pin[:, None]
    # on the black block: two orange chevrons and a white edge line along the slant
    chev = 0
    for k, off in enumerate((0.07, 0.11)):
        cu = u - (0.70 + off*0.75) + np.abs(zr - 0.55)*0.05
        chev = np.maximum(chev, band(cu, 0.0, 0.010)*band(zr, 0.18, 0.92))
    edge = band(cut, 0.0, 0.006)
    bc = BLACK*(1 - chev[:, None]) + ORANGE*chev[:, None]
    bc = bc*(1 - edge[:, None]) + WHITE*edge[:, None]
    slide_col = sc*(1 - blk[:, None]) + bc*blk[:, None]
    # slide top: white with a black centre rib (front), black block continues
    xc = 0.0709; rib = band(np.abs(P[:, 0] - xc), -1, 0.0028)
    topc = WHITE*(1 - rib[:, None]) + BLACK*rib[:, None]
    topc = topc*(1 - blk[:, None]) + BLACK*blk[:, None]
    slide_col = np.where((top & ~side)[:, None], topc, slide_col)
    col[slide] = slide_col[slide]
    # --- frame: black with a thin orange line under the slide
    frame = ~slide & ~grip & ~guard & ~ham
    fl = band(z, zl - 0.0035, zl - 0.0022)*(u < 0.68)*side
    col[frame] = (BLACK*(1 - fl[:, None]) + ORANGE*fl[:, None])[frame]
    # --- trigger guard and hammer: orange
    col[guard | ham] = ORANGE
    # --- grips: black with a white slash and a small orange wedge
    gu = (u - 0.65)/0.31; gz = (z - P[grip, 2].min())/(P[grip, 2].max() - P[grip, 2].min())
    sl = band(gz + gu*0.9, 0.95, 1.15)
    wedge = band(gz + gu*0.9, 1.22, 1.30)
    gc = BLACK*(1 - sl[:, None]) + WHITE*sl[:, None]
    gc = gc*(1 - wedge[:, None]) + ORANGE*wedge[:, None]
    col[grip] = gc[grip]
    col[d['fsmall'] & ~guard & ~ham] = BLACK
    # --- finish: satin, keep the model's detail (grip checkering, screws), a little grime in crevices
    col = col*(0.55 + 0.45*d['fdet'][:, None]) + gloss(d, 0.10)
    return grade(col, 0.92, 0.0)

if __name__ == '__main__':
    d = prep('9mm')
    finish(d, vector(d), keep_original=False).save(sys.argv[1]); print(sys.argv[1])
