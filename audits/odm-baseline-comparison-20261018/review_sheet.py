from measure import OUT,patch
from PIL import Image,ImageDraw

names=['fast-weak-2','fast-weak-4','fast-grid-2-3','dense-weak-2','dense-weak-4','dense-grid-1-4']
sheet=Image.new('RGB',(800,675),(25,25,25))
for i,name in enumerate(names):sheet.paste(Image.open(OUT/(name+'.jpg')),((i%2)*400,(i//2)*225))
sheet.save(OUT/'worst-and-weak-comparisons.png')
canvas=Image.new('RGB',(800,450),(25,25,25));draw=ImageDraw.Draw(canvas)
for row,(label,x,y) in enumerate([('Lost fast area',664508.,3492283.),('Lost dense fringe',664732.,3492091.)]):
    for col,key in enumerate(['old_fast','new_fast','old_dense','new_dense']):
        rgba=patch(key,x,y);rgb=rgba[:,:,:3].copy();rgb[rgba[:,:,3]<128]=[45,45,45]
        canvas.paste(Image.fromarray(rgb).resize((200,200)),(col*200,row*225+25));draw.text((col*200+3,row*225+4),f'{label}: {key}',fill='white')
canvas.save(OUT/'coverage-loss-comparisons.png')
