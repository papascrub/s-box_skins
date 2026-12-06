# Encore (P250): an original virtual-idol / concert look in teal, hot pink and black (inspired by the colours of
# virtual-singer fan art, no character, names or logos). Teal slide with a black top band and a music staff whose notes
# flow along the slide, equaliser bars on the frame, black grips with teal stripes, hot-pink trigger and controls.
# Uses money.py's projection: slide sides get a 2D sheet (text/notes flipped per side); rows below SPLIT sit on
# mirrored UVs, so that band is kept symmetric; frame and grip have no direction-dependent marks.
# usage: python3 encore.py <out.png> [sheet_preview.png]
import sys
sys.path.insert(0, '/home/claude/render')
from ns import *
from PIL import ImageDraw, ImageFont
from money import sample, prefilter, paste

NW, NH, SPLIT = 4000, 900, 525
TEAL = (57, 197, 187); TEAL_D = (22, 120, 116); TEAL_L = (140, 232, 224)
PINK = (236, 40, 132); BLACK = (24, 24, 28); WHITE = (240, 246, 246)
FN = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
FB = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'

def grad(w, h, top, bot):
    t = np.linspace(0, 1, h)[:, None, None]
    a = np.array(top, float)*(1 - t) + np.array(bot, float)*t
    return Image.fromarray(np.repeat(a, w, 1).astype(np.uint8)).convert('RGBA')

def slide_sheet():
    im = grad(NW, NH, TEAL_L, TEAL_D)
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, NW, 110], fill=BLACK + (255,))                    # black top band
    dr.rectangle([0, 110, NW, 128], fill=PINK + (255,))                   # hot-pink pinstripe under it
    # a soft gloss streak
    gl = Image.new('L', (NW, NH), 0); gd = ImageDraw.Draw(gl)
    gd.polygon([(0, 200), (NW, 170), (NW, 230), (0, 270)], fill=70)
    im = Image.composite(Image.new('RGBA', (NW, NH), WHITE + (255,)), im, gl.filter(ImageFilter.GaussianBlur(25)))
    dr = ImageDraw.Draw(im)
    # music staff: five lines that wave gently along the slide
    xs = np.linspace(0, NW, 400)
    base = 340 + 30*np.sin(xs/NW*2*np.pi*1.5)
    for k in range(5):
        y = base + (k - 2)*36
        dr.line(list(zip(xs, y)), fill=BLACK + (220,), width=8)
    # notes riding the staff (white with a pink shadow), a treble clef at the muzzle end
    rng = np.random.default_rng(7)
    glyphs = ['♪', '♫', '♬', '♩']
    fclef = ImageFont.truetype(FN, 260)
    for x in np.arange(420, NW - 250, 420):
        i = int(x/NW*399); y = base[i] + rng.choice([-1, 0, 1])*36 - 70
        g = glyphs[rng.integers(len(glyphs))]; f = ImageFont.truetype(FB, int(rng.uniform(260, 320)))
        dr.text((x + 12, y + 12), g, font=f, fill=PINK + (255,), anchor='mm')
        dr.text((x, y), g, font=f, fill=WHITE + (255,), anchor='mm')
    # lower band (mirrored UVs): equaliser bars, built on the left half and mirrored so it is symmetric
    band = Image.new('RGBA', (NW//2, NH - SPLIT), (0, 0, 0, 0)); bd = ImageDraw.Draw(band)
    for j, x in enumerate(range(40, NW//2, 70)):
        h = int((NH - SPLIT - 60)*(0.25 + 0.75*abs(np.sin(j*0.55)*np.cos(j*0.21))))
        top = NH - SPLIT - 30 - h
        bd.rectangle([x, top, x + 44, NH - SPLIT - 30], fill=TEAL_D + (255,))
        bd.rectangle([x, top, x + 44, top + 14], fill=PINK + (255,))      # pink peak caps
    full = Image.new('RGBA', (NW, NH - SPLIT), (0, 0, 0, 0))
    full.alpha_composite(band, (0, 0)); full.alpha_composite(band.transpose(Image.FLIP_LEFT_RIGHT), (NW//2, 0))
    im.alpha_composite(full, (0, SPLIT))
    arr = np.asarray(im.convert('RGB')).astype(np.float32)
    arr[SPLIT:, NW//2:] = arr[SPLIT:, :NW - NW//2][:, ::-1]
    return arr

def encore(d):
    P, N = d['fP'], d['fN']; n = len(P)
    nn = N/np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]
    lo, hi = np.array(d['lo']), np.array(d['hi'])
    total = sum(r['area_cm2'] for r in d['inf'].values()); texel = np.sqrt(total/1e4/n)
    muz_y = P[d['ft'] < 0.05, 1].mean(); back_y = P[d['ft'] > 0.95, 1].mean()
    t = np.clip((P[:, 1] - muz_y)/(back_y - muz_y), 0, 1)
    side = np.abs(nn[:, 0]) > 0.45; right = nn[:, 0] > 0
    tr = np.where(right, t, 1 - t)
    sz0, sz1 = 0.0915, hi[2] + 0.001
    slide = (P[:, 2] >= sz0) & ~(M(d, 'poly') & (P[:, 2] < sz0 + 0.004))
    SH, _ = prefilter(slide_sheet(), abs(back_y - muz_y), texel)
    col = sample(SH, tr*(SH.shape[1] - 1), (sz1 - P[:, 2])/(sz1 - sz0)*(SH.shape[0] - 1))
    # slide top: black with a teal centre stripe and pink edges
    xc = (lo[0] + hi[0])/2; ax = np.abs(P[:, 0] - xc)
    topc = np.where((ax < 0.004)[:, None], np.array(TEAL, np.float32), np.array(BLACK, np.float32))
    topc = np.where(((ax > 0.0095) & (ax < 0.0115))[:, None], np.array(PINK, np.float32), topc)
    col = np.where((slide & ~side)[:, None], topc, col)
    # frame (polymer above the grip): black, teal lower edge glow, pink line under the slide
    z = P[:, 2]; fz0 = 0.060
    frame = ~slide & (z >= fz0)
    fr = np.tile(np.array(BLACK, np.float32), (n, 1))
    fr = fr + np.array([30, 140, 132], np.float32)*sstep(0.066, 0.060, z)[:, None]*0.7
    fr = np.where(((z > sz0 - 0.0035) & (z < sz0 - 0.0018))[:, None], np.array(PINK, np.float32), fr)
    col = np.where(frame[:, None], fr, col)
    # grip: black with diagonal teal stripes (mirrored UVs: stripes are symmetric anyway), pink base
    grip = ~slide & (z < fz0)
    st = np.abs(np.mod((P[:, 1] + z*0.8)/0.012, 1.0) - 0.5)
    gc = np.where((st < 0.10)[:, None], np.array(TEAL_D, np.float32), np.array([30, 30, 36], np.float32))
    gc = np.where((z < 0.012)[:, None], np.array(PINK, np.float32), gc)
    col = np.where(grip[:, None], gc, col)
    col[d['fsmall']] = np.array(PINK, np.float32)                     # trigger, levers, sights: hot pink
    col = col*(0.62 + 0.38*d['fdet'][:, None]) + gloss(d, 0.12)
    return grade(col, 0.95, 0.0)

if __name__ == '__main__':
    if len(sys.argv) > 2:
        Image.fromarray(slide_sheet().astype(np.uint8)).resize((2000, 450)).save(sys.argv[2])
    d = prep('p250')
    finish(d, encore(d), keep_original=False).save(sys.argv[1]); print(sys.argv[1])
