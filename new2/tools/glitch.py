# Glitch (animated): glossy black gun with neon magenta / cyan slanted panels that break up into pixel dither at their
# edges. Most frames are clean (only a faint rolling scanline); every loop a short burst hits: horizontal slices of the
# gun slip sideways, the colours split into offset R/G/B copies and blocky artifacts flash, then it snaps back.
# The low frame rate (12 frames, 10 fps) suits it: glitches are meant to jump.
# usage: python3 glitch.py <gun> <outdir> [frames] [size]   |   python3 glitch.py <gun> --static <out.png>
import sys, os
sys.path.insert(0, '/home/claude/render')
from ns import *

MAG = np.array([255, 36, 170], np.float32)
CYAN = np.array([30, 235, 250], np.float32)
WHITE = np.array([240, 244, 250], np.float32)
BURST = [0, 0, 0, 0.25, 0, 0, 0, 0.55, 1.0, 0.7, 0.15, 0]      # glitch strength per frame (12-frame loop)

def hash3(i, j, k, seed):
    h = (i*73856093) ^ (j*19349663) ^ (k*83492791) ^ (seed*2654435761)
    h = (h ^ (h >> 13)) * 1274126177
    return ((h ^ (h >> 16)) & 0xFFFF)/65535.0

class Glitch:
    def __init__(self, d, seed=7):
        self.d = d; self.seed = seed
        P, N = d['fP'], d['fN']; S = d['S']
        muz = P[d['ft'] < 0.03, 1].mean(); back = P[d['ft'] > 0.97, 1].mean()
        self.L = abs(back - muz); self.muz = muz; self.sgn = np.sign(back - muz)
        self.h = d['fzn']
        total = sum(r['area_cm2'] for r in d['inf'].values()); self.aa = np.sqrt(total/1e4/len(P))
        self.cell = 0.004*S                                     # pixel size of the dither / artifacts
        self.base = black_metal(d, (14, 14, 18))*(0.9 + 0.2*fbm3(P3(d, 0.05)*2, 2, seed))[:, None] + gloss(d, 0.22)
        self.det = 0.55 + 0.45*d['fdet']
    def pattern(self, P, du=0.0):
        """neon panel colour + coverage at points P (u shifted by du, in metres along the gun)"""
        u = ((P[:, 1] - self.muz)*self.sgn + du)/self.L; h = self.h
        s = u + 0.55*h                                          # slanted coordinate
        cov = np.zeros(len(P)); col = np.zeros((len(P), 3), np.float32)
        def bar(c, w, colr, amt=1.0):
            nonlocal cov, col
            core = sstep(c - 0.002, c + 0.002, s)*(1 - sstep(c + w - 0.002, c + w + 0.002, s))
            # pixel dither along the trailing edge: squares that thin out with distance
            ci = np.floor(P/self.cell).astype(np.int64)
            r = hash3(ci[:, 0], ci[:, 1], ci[:, 2], self.seed + int(c*100))
            dist = (s - (c + w))/0.06
            dith = ((r > dist) & (dist > 0) & (dist < 1)).astype(np.float32)
            m = np.clip(core + dith, 0, 1)*amt
            col = col*(1 - m[:, None]) + colr*m[:, None]; cov = np.maximum(cov, m)
        def line(c, w, colr):
            nonlocal cov, col
            m = sstep(c - 0.0015, c, s)*(1 - sstep(c + w, c + w + 0.0015, s))
            col = col*(1 - m[:, None]) + colr*m[:, None]; cov = np.maximum(cov, m)
        bar(0.30, 0.10, MAG); line(0.425, 0.010, CYAN); line(0.445, 0.004, CYAN)
        bar(0.78, 0.07, CYAN); line(0.875, 0.008, MAG)
        bar(1.18, 0.12, MAG); line(1.32, 0.010, CYAN)
        return col, cov
    def frame(self, k=0.0, f=0):
        d = self.d; P = d['fP']; n = len(P); S = d['S']
        rng = np.random.default_rng(self.seed*100 + f)
        du = np.zeros(n)
        split = 0.0
        if k > 0:
            z = P[:, 2]; zlo, zhi = d['lo'][2], d['hi'][2]
            for _ in range(int(3 + 6*k)):                        # slices of the gun slip sideways
                zc = rng.uniform(zlo, zhi); w = rng.uniform(0.004, 0.02)*S*(0.5 + k)
                m = np.abs(z - zc) < w/2
                du[m] += rng.choice([-1, 1])*rng.uniform(0.01, 0.06)*S*k
            split = 0.006*S*k
        cr, cvr = self.pattern(P, du + split)
        cg, cvg = self.pattern(P, du)
        cb, cvb = self.pattern(P, du - split)
        neon = np.stack([cr[:, 0], cg[:, 1], cb[:, 2]], 1)
        cov = np.stack([cvr, cvg, cvb], 1)
        col = self.base*(1 - cov) + neon*cov
        if k > 0:                                                # blocky artifacts
            big = self.cell*3
            ci = np.floor((P + rng.uniform(0, big, 3))/big).astype(np.int64)
            r = hash3(ci[:, 0], ci[:, 1], ci[:, 2], self.seed + 1000 + f)
            pick = hash3(ci[:, 0], ci[:, 1], ci[:, 2], self.seed + 2000 + f)
            hit = r < 0.07*k
            blk = np.where((pick < 0.4)[:, None], MAG, np.where((pick < 0.8)[:, None], CYAN, WHITE))
            inv = (r < 0.03*k) & (pick > 0.9)
            col = np.where(hit[:, None], blk, col)
            col = np.where(inv[:, None], 255 - col, col)
        # faint rolling scanlines (every frame), a little stronger during the burst
        sc = 0.5 + 0.5*np.sin(2*np.pi*(P[:, 2]/(0.0035*S)) - 2*np.pi*f/len(BURST)*3)
        col = col*(1 - (0.04 + 0.10*k)*sc[:, None])
        return np.clip(col*self.det[:, None], 0, 255)

if __name__ == '__main__':
    gun = sys.argv[1]
    d = prep(gun); g = Glitch(d)
    if sys.argv[2] == '--static':
        finish(d, g.frame(0, 0), keep_original=False).save(sys.argv[3]); print(sys.argv[3])
    else:
        out = sys.argv[2]; NF = int(sys.argv[3]) if len(sys.argv) > 3 else 12; SZ = int(sys.argv[4]) if len(sys.argv) > 4 else 576
        os.makedirs(out, exist_ok=True)
        for f in range(NF):
            k = BURST[f % len(BURST)]
            finish(d, g.frame(k, f), keep_original=False, size=(SZ, SZ)).save(f'{out}/glitch_{f+1:02d}.png'); print(f, k, flush=True)
