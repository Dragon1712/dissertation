from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

OUT = Path(r"D:\Coding\大论文\选题背景_天气航线示意图.png")
W, H = 1600, 980
NAVY = (6, 61, 96, 255)
TEAL = (2, 91, 115, 255)
MUTED = (77, 108, 122, 255)
WHITE = (255, 255, 255, 255)

font_paths = [
    Path(r"C:\Windows\Fonts\msyh.ttc"),
    Path(r"C:\Windows\Fonts\msyh.ttf"),
    Path(r"C:\Windows\Fonts\simhei.ttf"),
    Path(r"C:\Windows\Fonts\simsun.ttc"),
]
font_path = next((p for p in font_paths if p.exists()), None)
def font(size, bold=False):
    candidates = []
    if bold:
        candidates += [Path(r"C:\Windows\Fonts\msyhbd.ttc"), Path(r"C:\Windows\Fonts\simhei.ttf")]
    candidates += [font_path] if font_path else []
    for p in candidates:
        if p and p.exists():
            try:
                return ImageFont.truetype(str(p), size=size)
            except Exception:
                pass
    return ImageFont.load_default()

# Main canvas
img = Image.new("RGBA", (W, H), WHITE)
draw = ImageDraw.Draw(img)
# Main plotting frame
x0, y0, x1, y1 = 90, 84, 1515, 810
pw, ph = x1-x0, y1-y0
# Ocean background
base = Image.new("RGBA", (pw, ph), (224, 242, 247, 255))
base_px = np.array(base).astype(np.float32)
# soft blue gradient
for yy in range(ph):
    shade = yy/ph
    base_px[yy,:,0] = 229 - 12*shade
    base_px[yy,:,1] = 245 - 22*shade
    base_px[yy,:,2] = 250 - 12*shade
base = Image.fromarray(np.uint8(np.clip(base_px, 0, 255)), "RGBA")
img.alpha_composite(base, (x0, y0))

# Generate soft risk field
ny, nx = 360, 600
xx = np.linspace(0, 100, nx)
yy = np.linspace(0, 60, ny)
X, Y = np.meshgrid(xx, yy)
def blob(cx, cy, sx, sy, amp):
    return amp * np.exp(-(((X-cx)/sx)**2 + ((Y-cy)/sy)**2)/2)
risk = 0.12 + blob(38, 40, 13, 10, 0.72) + blob(58, 21, 12, 8, 0.70) + blob(77, 43, 15, 10, 0.38) + 0.03*np.sin(X/7)*np.cos(Y/6)
risk = np.clip(risk, 0, 1)
# Colormap from pale blue to warm red
stops = np.array([
    [222,245,250], [127,201,219], [244,202,107], [225,124,90], [176,59,75]
], dtype=np.float32)
pos = risk * (len(stops)-1)
lo = np.floor(pos).astype(int)
hi = np.clip(lo+1, 0, len(stops)-1)
t = (pos-lo)[...,None]
field = stops[lo]*(1-t) + stops[hi]*t
field = np.uint8(np.clip(field,0,255))
field = np.dstack([field, np.full((ny,nx), 170, dtype=np.uint8)])
field_img = Image.fromarray(field, "RGBA").resize((pw,ph), Image.Resampling.BILINEAR)
# soften edges
img.alpha_composite(field_img, (x0, y0))
draw = ImageDraw.Draw(img)

# grid
for gx in range(0, 101, 10):
    px = x0 + int(pw*gx/100)
    draw.line((px,y0,px,y1), fill=(255,255,255,120), width=1)
for gy in range(0, 61, 10):
    py = y1 - int(ph*gy/60)
    draw.line((x0,py,x1,py), fill=(255,255,255,120), width=1)
# border
draw.rounded_rectangle((x0,y0,x1,y1), radius=18, outline=(147,182,194,255), width=3)

# Map transform
def P(pt):
    xx0, yy0 = pt
    return (x0 + int(pw*xx0/100), y1 - int(ph*yy0/60))
# Routes
route_global = [(10,10),(28,19),(45,33),(62,39),(82,49),(94,52)]
route_dec = [(10,10),(25,12),(39,16),(53,14),(67,24),(81,38),(94,52)]
# draw dashed global route
for a,b in zip(route_global[:-1], route_global[1:]):
    p1,p2=P(a),P(b)
    # dash along straight segment
    dx,dy=p2[0]-p1[0],p2[1]-p1[1]
    dist=max(1,(dx*dx+dy*dy)**0.5)
    steps=max(1,int(dist/15))
    for i in range(0,steps,2):
        t1=i/steps; t2=min(1,(i+1)/steps)
        draw.line((p1[0]+dx*t1,p1[1]+dy*t1,p1[0]+dx*t2,p1[1]+dy*t2), fill=(98,112,124,230), width=7)
# selected route with subtle underlay
pts=[P(p) for p in route_dec]
draw.line(pts, fill=(255,255,255,220), width=18, joint="curve")
draw.line(pts, fill=(3,58,112,255), width=10, joint="curve")
# route vertices
for px,py in pts[1:-1]:
    draw.ellipse((px-7,py-7,px+7,py+7), fill=(3,58,112,255), outline=WHITE, width=2)

# Start and target markers
def marker(pt, fill, label, dy):
    px,py=P(pt)
    draw.ellipse((px-20,py-20,px+20,py+20), fill=fill, outline=WHITE, width=4)
    draw.text((px,py+dy), label, font=font(27, True), fill=NAVY, anchor="mm")
marker((10,10),(11,129,114,255),"起点",58)
marker((94,52),(169,49,63,255),"目标",-60)

# arrows and speed labels along selected route
speed_segments=[(25,12,39,16,"航速↑"),(39,16,53,14,"航速≈"),(53,14,67,24,"航速↓"),(67,24,81,38,"航速↓"),(81,38,94,52,"航速↑")]
for a,b,c,d,label in speed_segments:
    p1,p2=P((a,b)),P((c,d))
    vx,vy=p2[0]-p1[0],p2[1]-p1[1]
    norm=max(1,(vx*vx+vy*vy)**0.5)
    ux,uy=vx/norm,vy/norm
    mx,my=(p1[0]+p2[0])/2,(p1[1]+p2[1])/2
    start=(mx-ux*22,my-uy*22); end=(mx+ux*22,my+uy*22)
    draw.line((*start,*end), fill=(3,58,112,255), width=4)
    # arrow head
    left=(end[0]-ux*12-uy*7,end[1]-uy*12+ux*7)
    right=(end[0]-ux*12+uy*7,end[1]-uy*12-ux*7)
    draw.polygon([end,left,right], fill=(3,58,112,255))
    tag=(int(mx), int(my-38))
    bbox=draw.textbbox((0,0),label,font=font(22,True))
    tw,th=bbox[2]-bbox[0],bbox[3]-bbox[1]
    draw.rounded_rectangle((tag[0]-tw//2-9,tag[1]-th//2-6,tag[0]+tw//2+9,tag[1]+th//2+6), radius=9, fill=(255,255,255,220), outline=(63,110,145,220), width=2)
    draw.text(tag,label,font=font(22,True),fill=(3,58,112,255),anchor="mm")

# High-risk and decision corridor annotations
hr = P((38,40))
draw.rounded_rectangle((hr[0]-112, hr[1]-45, hr[0]+112, hr[1]-6), radius=10, fill=(255,255,255,225), outline=(169,49,63,220), width=2)
draw.text((hr[0],hr[1]-26),"高风险天气区",font=font(24,True),fill=(140,45,55,255),anchor="mm")
cr = P((58,21))
draw.rounded_rectangle((cr[0]-125,cr[1]+48,cr[0]+125,cr[1]+88), radius=10, fill=(255,249,225,230), outline=(184,135,45,230), width=2)
draw.text((cr[0],cr[1]+68),"关键决策航段",font=font(24,True),fill=(112,76,15,255),anchor="mm")
# Highlight decision area ellipse
draw.ellipse((cr[0]-170,cr[1]-100,cr[0]+170,cr[1]+100), outline=(255,248,223,240), width=4)

# Legend panel
lx, ly = 103, 845
legend_w, legend_h = 1390, 90
draw.rounded_rectangle((lx,ly,lx+legend_w,ly+legend_h), radius=14, fill=(255,255,255,235), outline=(189,205,213,255), width=2)
# global route
draw.line((lx+28,ly+28,lx+95,ly+28), fill=(98,112,124,230), width=5)
for xx in range(lx+28,lx+95,18): draw.line((xx,ly+28, min(xx+9,lx+95),ly+28), fill=(255,255,255,255), width=3)
draw.text((lx+115,ly+28),"全局距离参考航线",font=font(23),fill=(42,62,72,255),anchor="lm")
# decision route
draw.line((lx+385,ly+28,lx+455,ly+28), fill=(3,58,112,255), width=9)
draw.text((lx+475,ly+28),"决策距离引导航线",font=font(23),fill=(42,62,72,255),anchor="lm")
# risk ramp
ramp_x=lX=lx+770; ramp_y=ly+17; ramp_w=210; ramp_h=20
for i in range(ramp_w):
    t=i/(ramp_w-1); idx=t*(len(stops)-1); lo2=int(idx); hi2=min(lo2+1,len(stops)-1); tt=idx-lo2; col=stops[lo2]*(1-tt)+stops[hi2]*tt
    draw.line((ramp_x+i,ramp_y,ramp_x+i,ramp_y+ramp_h),fill=tuple(map(int,col))+ (255,),width=1)
draw.text((ramp_x,ly+61),"低",font=font(20),fill=MUTED,anchor="lm")
draw.text((ramp_x+ramp_w//2,ly+61),"中",font=font(20),fill=MUTED,anchor="mm")
draw.text((ramp_x+ramp_w,ly+61),"高",font=font(20),fill=MUTED,anchor="rm")
draw.text((ramp_x-15,ly+28),"天气风险",font=font(23),fill=(42,62,72,255),anchor="rm")

# caption integrated at the very bottom
caption="概念示意：天气场变化会改变关键航段的可行性与航速决策，历史解迁移需要关注决策相关差异"
draw.text((W//2, H-22), caption, font=font(21), fill=(94,116,125,255), anchor="ms")

img.convert("RGB").save(OUT, quality=95)
print(OUT)
