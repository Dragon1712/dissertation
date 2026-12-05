from PIL import Image, ImageOps, ImageDraw
from pathlib import Path
root=Path(r"D:\Coding\大论文\.codex_build\source_media2\ppt\media")
files=sorted(root.glob("*"))
thumbs=[]
for f in files:
 try:
  im=Image.open(f).convert("RGB")
  im.thumbnail((220,150))
  canvas=Image.new("RGB",(240,190),"white")
  x=(240-im.width)//2; y=8+(150-im.height)//2
  canvas.paste(im,(x,y)); d=ImageDraw.Draw(canvas); d.text((8,165),f.name,fill="black")
  thumbs.append(canvas)
 except Exception as e: pass
cols=4; rows=(len(thumbs)+cols-1)//cols
out=Image.new("RGB",(cols*240,rows*190),(230,230,230))
for i,im in enumerate(thumbs): out.paste(im,((i%cols)*240,(i//cols)*190))
out.save(root.parent.parent.parent/'media_montage.png')
