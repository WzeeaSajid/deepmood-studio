from PIL import Image, ImageDraw, ImageOps


def comparison(content: Image.Image, ref: Image.Image, output: Image.Image) -> Image.Image:
    items = [("CONTENT",content),("REFERENCE MOOD",ref),("LEARNED OUTPUT",output)]
    tile=320
    panel = Image.new("RGB",(tile*3, tile+42),(238,240,245))
    d=ImageDraw.Draw(panel)
    for i,(label,img) in enumerate(items):
        thumb=ImageOps.contain(img.convert('RGB'),(tile-16,tile-16))
        x=i*tile+(tile-thumb.width)//2
        y=35+(tile-thumb.height)//2
        panel.paste(thumb,(x,y))
        d.text((i*tile+9,10),label,fill=(28,36,54))
    return panel
