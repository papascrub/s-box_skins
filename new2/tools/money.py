# Hundred: a P250 wrapped in an engraved hundred-dollar-style banknote (inspired by CS:GO's P250 Franklin, own design:
# a fictional "Republic of Rust" note). The note is laid out as a 2D sheet and projected onto each side of the gun so the
# text reads correctly on both sides; the grip gets the green back-of-note lathe work, the top of the slide a printed band.
# usage: python3 money.py <out.png> [note_preview.png]
import sys
sys.path.insert(0, '/home/claude/render')
from ns import *
from PIL import ImageDraw, ImageFont, ImageFilter

TG = '/usr/share/texmf/fonts/opentype/public/tex-gyre/'
F_SERIF = TG + 'texgyretermes-bold.otf'
F_SCRIPT = TG + 'texgyrechorus-mediumitalic.otf'
F_SANS = '/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf'
PAPER = (204, 216, 174)
INK = (22, 54, 34)          # engraving green-black
INK2 = (70, 104, 76)        # lighter green
SEAL = (52, 108, 72)
NW, NH = 4000, 900
SS = 2                      # supersampling for the line work

def font(f, s): return ImageFont.truetype(f, s)

def guilloche(w, h, k1=9, k2=31, amp=0.16, lines=46, col=INK2, width=2, bg=None, phase=0.0):
    """a band of interleaved sine 'lathe' lines (the rope pattern on bank notes)"""
    im = Image.new('RGBA', (w*SS, h*SS), bg or (0, 0, 0, 0)); dr = ImageDraw.Draw(im)
    xs = np.linspace(0, w*SS, w*SS//3)
    for i in range(lines):
        ph = phase + i*2*np.pi/lines
        y = h*SS*(0.5 + amp*np.sin(xs/(w*SS)*2*np.pi*k1 + ph) + amp*np.sin(xs/(w*SS)*2*np.pi*k2 - ph*1.7)*0.9)
        dr.line(list(zip(xs, y)), fill=col, width=width)
    return im.resize((w, h), Image.LANCZOS)

def rosette(r, petals=12, lines=40, col=INK2, width=2, inner=0.35):
    """circular lathe rosette (spirograph rings)"""
    D = 2*r*SS; im = Image.new('RGBA', (D, D), (0, 0, 0, 0)); dr = ImageDraw.Draw(im)
    t = np.linspace(0, 2*np.pi, 1400)
    for i in range(lines):
        ph = i*2*np.pi/lines
        rr = r*SS*(inner + (1 - inner)*(0.5 + 0.5*np.sin(petals*t + ph)*np.cos(3*t - ph)))
        dr.line(list(zip(D/2 + rr*np.cos(t), D/2 + rr*np.sin(t))), fill=col, width=width)
    return im.resize((2*r, 2*r), Image.LANCZOS)

def portrait(w, h, seed=3):
    """an engraved bust in an oval (a generic 18th-century statesman: bald crown, long hair, cravat, dark coat)"""
    W, H = w*SS, h*SS
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); x = xx/W; y = yy/H
    def ell(cx, cy, rx, ry): return ((x - cx)/rx)**2 + ((y - cy)/ry)**2
    ax = np.abs(x - 0.5)
    eh = np.minimum(ell(0.50, 0.35, 0.165, 0.175), ell(0.50, 0.44, 0.150, 0.135))
    head = eh < 1
    hair = ((ell(0.355, 0.47, 0.105, 0.165) < 1) | (ell(0.645, 0.47, 0.105, 0.165) < 1)) & ~head & (y > 0.31)
    coat = (y > 0.62 + 0.5*ax**2) & (ax < 0.5)
    cravat = (ell(0.50, 0.625, 0.075, 0.045) < 1) | ((ell(0.50, 0.73, 0.065, 0.11) < 1) & (y > 0.64))
    neck = (y > 0.50) & (y < 0.64) & (ax < 0.09) & ~head
    lapel = coat & (np.abs(ax - (0.075 + (y - 0.62)*0.55)) < 0.012)
    vign = np.clip(ell(0.5, 0.5, 0.5, 0.5), 0, 1)
    dark = 0.30 + 0.45*vign**2                                  # engraved background, darker toward the oval rim
    r2 = np.clip(eh, 0, 1)
    nx, ny = (x - 0.5)/0.165, (y - 0.38)/0.18; nz = np.sqrt(np.clip(1 - np.clip(nx*nx + ny*ny, 0, 1), 0, 1))
    lam = np.clip(-0.55*nx - 0.35*ny + 0.76*nz, 0, 1)
    face = 0.62 - 0.52*lam
    dark = np.where(neck, 0.55 + 0.2*np.clip((x - 0.48)/0.1, 0, 1), dark)
    dark = np.where(hair, 0.28 + 0.32*np.clip((ax - 0.14)/0.12, 0, 1) + 0.15*(x > 0.5), dark)
    dark = np.where(coat, 0.82 - 0.22*np.clip((0.42 - x)/0.3, 0, 1), dark)
    dark = np.where(lapel, 0.15, dark)
    dark = np.where(cravat, 0.06 + 0.16*np.clip((x - 0.5)/0.07, 0, 1), dark)
    dark = np.where(head, face, dark)
    def blob(cx, cy, rx, ry, v): return v*np.clip(1 - ell(cx, cy, rx, ry), 0, 1)**0.5
    feat = np.zeros_like(x)
    for cx in (0.445, 0.555):
        feat = np.maximum(feat, blob(cx, 0.355, 0.026, 0.011, 0.95))         # eyes
        feat = np.maximum(feat, blob(cx, 0.335, 0.034, 0.010, 0.55))         # upper lids
        feat = np.maximum(feat, blob(cx, 0.312, 0.040, 0.008, 0.60))         # brows
    feat = np.maximum(feat, blob(0.522, 0.42, 0.016, 0.050, 0.55))           # nose side shadow
    feat = np.maximum(feat, blob(0.505, 0.455, 0.022, 0.010, 0.70))          # nostrils
    feat = np.maximum(feat, blob(0.50, 0.497, 0.040, 0.008, 0.80))           # mouth
    feat = np.maximum(feat, blob(0.50, 0.545, 0.060, 0.012, 0.45))           # chin crease
    feat = np.maximum(feat, blob(0.61, 0.45, 0.030, 0.080, 0.45))            # cheek shadow
    dark = np.where(head, np.maximum(dark, feat), dark)
    dark = np.clip(dark, 0, 1)
    rr = np.sqrt(ell(0.50, 0.38, 0.150, 0.180))
    ph = np.where(head, rr*H*0.18/5.5 + 0.25*np.sin(y*25),
         np.where(hair, x*W/6.0 + 5*np.sin(y*55 + x*8),
         np.where(coat, (x*W*0.6 + y*H*0.8)/6.5,
         np.where(cravat, y*H/6.0 + 2*np.sin(x*60), y*H/6.5))))
    tri = np.abs(np.mod(ph, 1.0) - 0.5)*2
    ink = np.clip((dark - tri)*5 + 0.5, 0, 1)
    tri2 = np.abs(np.mod((x*W*0.6 - y*H*0.8)/6.5, 1.0) - 0.5)*2
    ink = np.maximum(ink, np.clip((dark - 0.60 - tri2*0.5)*5, 0, 1))
    edge = np.zeros_like(x)                                      # outline: head, coat, cravat
    for m in (head, coat & ~cravat, hair, cravat):
        mm = m.astype(np.float32); e = np.abs(np.gradient(mm, axis=0)) + np.abs(np.gradient(mm, axis=1))
        edge = np.maximum(edge, np.clip(e*2, 0, 1))
    edge = np.asarray(Image.fromarray((edge*255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3))).astype(np.float32)/255
    ink = np.maximum(ink, edge*0.8)
    ink *= ell(0.5, 0.5, 0.5, 0.5) < 1
    a = Image.fromarray((ink*255).astype(np.uint8)).resize((w, h), Image.LANCZOS)
    im = Image.new('RGBA', (w, h), INK + (0,)); im.putalpha(a)
    return im

def paste(base, im, cx, cy): base.alpha_composite(im, (int(cx - im.width/2), int(cy - im.height/2)))

def text(dr, xy, s, f, fill=INK, anchor='mm'): dr.text(xy, s, font=f, fill=fill, anchor=anchor)

def note():
    """the face of the note, laid out for the side of the slide (long strip: 0.2 m x 0.045 m)"""
    rng = np.random.default_rng(5)
    im = Image.new('RGBA', (NW, NH), PAPER + (255,))
    for k, (yc, amp, a) in enumerate([(0.25, 0.10, 70), (0.5, 0.18, 55), (0.78, 0.10, 70)]):   # faint lathe bands
        g = guilloche(NW, int(NH*0.5), 14 + 6*k, 41 + 9*k, 0.35, 40, (120, 156, 118, a), 2, phase=k)
        im.alpha_composite(g, (0, int(NH*(yc - 0.25))))
    dr = ImageDraw.Draw(im)
    for _ in range(700):                                         # paper fibres
        x, y = rng.uniform(0, NW), rng.uniform(0, NH); a = rng.uniform(0, np.pi); l = rng.uniform(6, 14)
        c = (170, 60, 60, 100) if rng.random() < 0.5 else (60, 80, 170, 100)
        dr.line([(x, y), (x + l*np.cos(a), y + l*np.sin(a))], fill=c, width=1)
    b = 40                                                       # border rope + rules
    im.alpha_composite(guilloche(NW, b, 90, 240, 0.3, 14, INK2 + (255,), 2), (0, 0))
    im.alpha_composite(guilloche(NW, b, 90, 240, 0.3, 14, INK2 + (255,), 2), (0, NH - b))
    for x0 in (0, NW - b):
        im.alpha_composite(guilloche(NH, b, 20, 52, 0.3, 14, INK2 + (255,), 2).rotate(90, expand=True), (x0, 0))
    dr = ImageDraw.Draw(im)
    dr.rectangle([b + 5, b + 5, NW - b - 6, NH - b - 6], outline=INK, width=5)
    dr.rectangle([b + 15, b + 15, NW - b - 16, NH - b - 16], outline=INK2, width=2)
    # rows below SPLIT sit on mirrored UVs (both sides of the gun share them): ornament only there, made symmetric
    SPLIT = 525
    for x0 in (b + 15, NW - b - 15 - 560):                    # end panels: dark green boxes with big 100s
        dr.rectangle([x0, b + 15, x0 + 560, NH - b - 16], fill=INK + (255,))
        paste(im, rosette(220, 12, 30, (96, 136, 100, 255), 2, 0.5), x0 + 280, 290)
        paste(im, rosette(150, 10, 24, (80, 120, 86, 255), 2, 0.5), x0 + 280, 700)
        dr = ImageDraw.Draw(im)
        text(dr, (x0 + 280, 300), '100', font(F_SERIF, 250), fill=PAPER, anchor='mm')
    pcx, pcy, pw, ph = NW//2, NH//2, 560, 700                  # portrait in the middle
    paste(im, rosette(420, 18, 40, INK2 + (230,), 2, 0.78), pcx, pcy)
    dr = ImageDraw.Draw(im)
    dr.ellipse([pcx - pw/2 - 26, pcy - ph/2 - 26, pcx + pw/2 + 26, pcy + ph/2 + 26], fill=PAPER + (255,), outline=INK, width=10)
    dr.ellipse([pcx - pw/2 - 10, pcy - ph/2 - 10, pcx + pw/2 + 10, pcy + ph/2 + 10], outline=INK2, width=3)
    paste(im, portrait(pw, ph), pcx, pcy)
    dr = ImageDraw.Draw(im)
    L0, L1 = b + 15 + 560, pcx - pw/2 - 60                    # front half (upper): title, serial, signature
    cx = (L0 + L1)/2
    text(dr, (cx, 140), 'THE REPUBLIC OF RUST', font(F_SERIF, 84))
    text(dr, (cx, 225), 'SCRAP RESERVE NOTE', font(F_SERIF, 54), fill=INK2)
    text(dr, (cx, 320), 'RL 01945623 A', font(F_SANS, 64), fill=SEAL)
    text(dr, (cx, 425), 'R. Legacy', font(F_SCRIPT, 92), fill=INK)
    R0, R1 = pcx + pw/2 + 60, NW - b - 15 - 560                # back half (upper): denomination, motto, serial
    cx2 = (R0 + R1)/2
    text(dr, (cx2, 150), 'ONE HUNDRED', font(F_SERIF, 128))
    text(dr, (cx2, 250), 'DOLLARS', font(F_SERIF, 84), fill=INK2)
    text(dr, (cx2, 335), 'IN SCRAP WE TRUST', font(F_SERIF, 54), fill=INK)
    text(dr, (cx2, 430), 'RL 01945623 A', font(F_SANS, 64), fill=SEAL)
    # lower band (front half drawn, then mirrored): a lathe rope, the seal and a rosette
    dr.line([(L0 + 20, SPLIT + 25), (L1, SPLIT + 25)], fill=INK2, width=3)
    im.alpha_composite(guilloche(int(L1 - L0 - 40), 90, 30, 80, 0.3, 16, INK2 + (220,), 2), (int(L0 + 20), SPLIT + 150))
    sx, sy = L0 + 260, SPLIT + 190
    paste(im, rosette(140, 24, 30, SEAL + (255,), 2, 0.8), sx, sy)
    dr = ImageDraw.Draw(im)
    dr.ellipse([sx - 84, sy - 84, sx + 84, sy + 84], fill=PAPER + (255,), outline=SEAL, width=7)
    star = [(sx + (60 if k % 2 == 0 else 25)*np.cos(np.pi/2 + k*np.pi/5), sy - (60 if k % 2 == 0 else 25)*np.sin(np.pi/2 + k*np.pi/5)) for k in range(10)]
    dr.polygon(star, fill=SEAL)
    paste(im, rosette(110, 14, 26, INK2 + (230,), 2, 0.4), L1 - 220, SPLIT + 190)
    arr = np.asarray(im).copy()
    arr[SPLIT:, NW//2:] = arr[SPLIT:, :NW - NW//2][:, ::-1]
    im = Image.fromarray(arr)
    return np.asarray(im.convert('RGB')).astype(np.float32)

def frame_pattern(w=4000, h=700):
    """the frame below the slide: lower border of the note, lathe bands and rosettes, no text (mirrored UVs there)"""
    im = Image.new('RGBA', (w, h), PAPER + (255,))
    for k, yc in enumerate((180, 380, 580)):
        im.alpha_composite(guilloche(w, 160, 40 + 10*k, 110 + 20*k, 0.30, 26, (96, 136, 100, 200), 2, phase=k), (0, yc - 80))
    im.alpha_composite(guilloche(w, 60, 120, 320, 0.3, 14, INK2 + (255,), 2), (0, 0))
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 64, w, 76], fill=INK)
    for x in range(350, w, 800):
        paste(im, rosette(170, 12, 28, INK2 + (230,), 2, 0.45), x, 380)
    return np.asarray(im.convert('RGB')).astype(np.float32)

def back_pattern(w=2048, h=2048):
    """back of the note for the grip: deep green field of lathe rosettes (no numerals: the grip UVs are mirrored)"""
    im = Image.new('RGBA', (w, h), (44, 82, 54, 255))
    for k, yc in enumerate(range(0, h, 128)):
        im.alpha_composite(guilloche(w, 128, 16, 44, 0.32, 10, (74, 116, 80, 255), 2, phase=k*0.7), (0, yc))
    for j, y in enumerate(range(128, h + 128, 256)):
        for x in range(0, w + 256, 256):
            paste(im, rosette(118, 10, 22, (150, 184, 140, 255), 2, 0.35), x + (j % 2)*128, y)
    return np.asarray(im.convert('RGB')).astype(np.float32)

def top_band(w=4096, h=512):
    """printed band for the top of the slide: border ropes, serial and 'ONE HUNDRED'"""
    im = Image.new('RGBA', (w, h), PAPER + (255,))
    im.alpha_composite(guilloche(w, h, 30, 90, 0.42, 50, (150, 176, 146, 140), 2))
    im.alpha_composite(guilloche(w, 70, 120, 330, 0.3, 12, INK2 + (255,), 2), (0, 0))
    im.alpha_composite(guilloche(w, 70, 120, 330, 0.3, 12, INK2 + (255,), 2), (0, h - 70))
    dr = ImageDraw.Draw(im)
    text(dr, (w*0.30, h/2), 'ONE HUNDRED', font(F_SERIF, 150))
    text(dr, (w*0.72, h/2), 'RL 01945623 A', font(F_SANS, 120), fill=SEAL)
    return np.asarray(im.convert('RGB')).astype(np.float32)

def sample(img, u, v):
    H, W = img.shape[:2]
    u = np.clip(u, 0, W - 1.001); v = np.clip(v, 0, H - 1.001)
    x0 = np.floor(u).astype(int); y0 = np.floor(v).astype(int); fx = (u - x0)[:, None]; fy = (v - y0)[:, None]
    return (img[y0, x0]*(1 - fx)*(1 - fy) + img[y0, x0 + 1]*fx*(1 - fy) + img[y0 + 1, x0]*(1 - fx)*fy + img[y0 + 1, x0 + 1]*fx*fy)

def prefilter(img, span_m, texel_m):
    """shrink a sheet that spans span_m metres (its width) to ~2.5 samples per texel, so fine engraving doesn't alias"""
    w = int(min(img.shape[1], span_m/texel_m*2.5)); h = int(img.shape[0]*w/img.shape[1])
    if w >= img.shape[1]: return img, 1.0
    small = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).resize((w, h), Image.LANCZOS)
    return np.asarray(small).astype(np.float32), w/img.shape[1]

def money(d):
    P, N = d['fP'], d['fN']; n = len(P)
    total = sum(r['area_cm2'] for r in d['inf'].values()); texel = np.sqrt(total/1e4/n)
    nn = N/np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]
    lo, hi = np.array(d['lo']), np.array(d['hi'])
    muz_y = P[d['ft'] < 0.05, 1].mean(); back_y = P[d['ft'] > 0.95, 1].mean()
    t = np.clip((P[:, 1] - muz_y)/(back_y - muz_y), 0, 1)     # 0 at the muzzle .. 1 at the back
    side = np.abs(nn[:, 0]) > 0.45
    right = nn[:, 0] > 0
    tr = np.where(right, t, 1 - t)                             # seen from either side the text reads left to right
    L = abs(back_y - muz_y)
    NOTE, kn = prefilter(note(), L, texel); FRAME, kf = prefilter(frame_pattern(), L, texel)
    BACK, kb = prefilter(back_pattern(), 0.09, texel); TOP, kt = prefilter(top_band(), L, texel)
    sz0, sz1 = 0.0915, hi[2] + 0.001                            # slide = everything above the frame line
    slide = (P[:, 2] >= sz0) & ~(M(d, 'poly') & (P[:, 2] < sz0 + 0.004))
    col = sample(NOTE, tr*(NOTE.shape[1] - 1), (sz1 - P[:, 2])/(sz1 - sz0)*(NOTE.shape[0] - 1))
    # slide top / front / back: the printed band
    tb = sample(TOP, t*(TOP.shape[1] - 1), (P[:, 0] - lo[0])/(hi[0] - lo[0])*(TOP.shape[0] - 1))
    col = np.where((slide & ~side)[:, None], tb, col)
    # frame (polymer above the grip): lower border of the note, no text
    fz0 = 0.060
    fr = sample(FRAME, tr*(FRAME.shape[1] - 1), np.clip((sz0 - P[:, 2])/(sz0 - fz0), 0, 1)*(FRAME.shape[0] - 1))
    frame = ~slide & (P[:, 2] >= fz0)
    col = np.where(frame[:, None], fr, col)
    # grip: back-of-note green lathe work
    bs = BACK.shape[1]/0.09
    bk = sample(BACK, np.mod(np.where(right, P[:, 1] - lo[1], hi[1] - P[:, 1])*bs, BACK.shape[1] - 1), np.mod((sz1 - P[:, 2])*bs, BACK.shape[0] - 1))
    col = np.where((~slide & (P[:, 2] < fz0))[:, None], bk, col)
    # paper feel: a few soft folds across the gun and a little handling grime
    Pn = P3(d, 0.05)
    fold = np.zeros(n, np.float32)
    for a, off in [(0.35, 0.36), (-0.25, 0.70), (1.25, 0.52)]:
        dd = (np.cos(a)*t + np.sin(a)*(P[:, 2] - lo[2])/(hi[2] - lo[2])) - off
        fold += 0.09*np.exp(-(dd/0.006)**2)*np.sign(dd + 1e-9)
    col *= (1 + fold)[:, None]
    col *= (0.92 + 0.08*fbm3(Pn*1.5, 3, 41))[:, None]
    col = grade(col*0.93, 0.86, 0.0)*(0.55 + 0.45*d['fdet'][:, None]) + gloss(d, 0.08)
    small = d['fsmall']                                        # sights, levers, trigger, mag base: black steel
    col[small] = black_metal(d)[small]
    return col

if __name__ == '__main__':
    out = sys.argv[1]
    if len(sys.argv) > 2:
        Image.fromarray(np.clip(note(), 0, 255).astype(np.uint8)).save(sys.argv[2]); print(sys.argv[2])
    d = prep('p250')
    finish(d, money(d)).save(out); print(out)
