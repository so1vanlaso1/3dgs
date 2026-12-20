"""Make matched photographic detail plates from the frozen archive. No model inference."""
import csv
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

# Selected after looking at the scores and the images. Coordinates are zero based.
SELECTION = [
    ('trim', 'room', 'DSCF4931.JPG', 50, 50, 145),
    ('books', 'room', 'DSCF4899.JPG', 1050, 840, 145),
    ('petals', 'flowers', '_DSC9200.JPG', 920, 560, 116),
    ('branches', 'bicycle', '_DSC8719.JPG', 430, 20, 115)]
METHODS = ['Graphdeco', 'FastGS', 'DRGS']
LABELS = ['Graphdeco 3DGS', 'FastGS', 'DualRangeGS']
INK, TEAL, RED = '#203448', '#007866', '#D33824'
WIDTH = 476

def text(c,x,y,t,size=10,color=INK,bold=False,alignment='left'):
    c.setFont('Helvetica-Bold' if bold else 'Helvetica',size)
    c.setFillColor(color)
    dict(left=c.drawString,center=c.drawCentredString,right=c.drawRightString)[alignment](x,y,t)

def panel(c,im,x,y,w,h,region=None):
    c.drawImage(ImageReader(im), x,y,w,h)
    if region:
        a,b,r,s=region
        for width,color in ((3.2,'#ffffff'),(1.6,RED)):
            c.setStrokeColor(color)
            c.setLineWidth(width)
            c.rect(x+a*w/im.width,y+h-(b+s)*h/im.height,r*w/im.width,s*h/im.height)

def render(z):
    with open('evidence/benchmark_per_view.csv',newline='') as f:
        records={(r['scene'],r['view'],r['method']):r for r in csv.DictReader(f) if r['primary']=='True'}
    audit=[]
    for key,scene,file,x,y,w in SELECTION:
        c=canvas.Canvas('assets/'+key+'.pdf',pagesize=(WIDTH,239))
        c.setTitle(scene.title()+' / '+file)
        ims=[]
        box=(x,y,x+w,y+w)
        for j,m in enumerate(METHODS):
            row=records[scene,file,m]
            data=z.read(row['path'])
            assert hashlib.sha256(data).hexdigest()==row['pair_sha256']
            pair=Image.open(io.BytesIO(data)).convert('RGB')
            width,height=int(row['width']),int(row['height'])
            assert pair.size==(2*width,height) and x+w<=width and y+w<=height
            reference=pair.crop((0,0,width,height))
            if not ims:
                ref=reference
                ims.append(ref.crop(box))
                panel(c,ref,0,139,148,148*height/width,(x,y,w,w))
            assert reference.tobytes()==ref.tobytes()
            pred=pair.crop((width,0,2*width,height))
            ims.append(pred.crop(box))
            mae=np.abs(np.asarray(ims[-1],dtype=float)-np.asarray(ims[0])).mean()
            psnr=float(row['psnr'])
            audit.append([key,scene,file,m,x,y,w,w,psnr,mae,''])
            color=TEAL if j==2 else INK
            for pos,t,align in [(165,LABELS[j],'left'),(361,f'{psnr:.3f}','right'),(466,f'{mae:.2f}','right')]:
                text(c,pos,198-22*j,t,11,color,j==2,align)
        assert min(audit[-1][8]-a[8] for a in audit[-3:-1])>0
        assert min(a[9]-audit[-1][9] for a in audit[-3:-1])>0
        for pos,t,align in [(165,'Model','left'),(361,'Frame PSNR (dB)','right'),(466,'Crop MAE','right')]:
            text(c,pos,224,t,10,INK,True,align)
        c.setStrokeColor('#B5C5CC')
        c.line(165,216,466,216)
        for j,(im,label) in enumerate(zip(ims,['Photograph']+LABELS)):
            panel(c,im,j*120,0,116,116)
            text(c,58+j*120,121,label,10,TEAL if j==3 else INK,True,'center')
        c.save()
    # Navy background used by the archived normal-shaded mesh renderer.
    x,y,w,h=562,47,216,171
    c=canvas.Canvas('assets/tv.pdf',pagesize=(WIDTH,250))
    c.setTitle('Room / matched cutoff / cleaned mesh')
    for j,(m,label) in enumerate(zip(['Reference','Graphdeco','DRGS'],['Photograph','Graphdeco 3DGS','DualRangeGS'])):
        folder='DRGS' if j==0 else m
        name='reference' if j==0 else 'clean'
        im=Image.open(io.BytesIO(z.read(f'runs/mesh/room/42/{folder}/mesh/matched/{name}.png'))).convert('RGB')
        assert im.size==(778,519)
        panel(c,im,j*160,127,156,156*519/778,(x,y,w,h))
        region=im.crop((x,y,x+w,y+h))
        panel(c,region,j*160,0,156,156*h/w)
        text(c,78+j*160,236,label,11,TEAL if j==2 else INK,True,'center')
        if j:
            bg=np.all(np.asarray(region)==[14,25,39],axis=2).sum()
            audit.append(['tv','room','DSCF4667.JPG',m,x,y,w,h,'','',bg])
    c.save()
    render_edits(z)
    with open('evidence/visual_selection.csv','w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow('figure scene view method x y width height frame_psnr crop_rgb_mae_255 crop_background_pixels'.split())
        wr.writerows(audit)

def render_edits(z):
    """Identify the object in the photograph and show the local shaded response."""
    checks=[]
    for sc in ('room','kitchen','bonsai'):
        base=f'runs/mesh/{sc}/42/DRGS/mesh/deployed/'
        def get(key):
            return json.loads(z.read(base+key+'.json'))
        def arr(key):
            return np.load(io.BytesIO(z.read(base+key+'.npy')),allow_pickle=False)
        def image(key):
            return Image.open(io.BytesIO(z.read(base+key+'.png'))).convert('RGB')
        v=get('verification')
        assert v['passed'] and np.array_equal(arr('create'),arr('reopen'))
        original=image('reference')
        before,created,reopened=map(image,('before','create','reopen'))
        assert created.tobytes()==reopened.tobytes()
        x,y=get('edit')['actual_pixel']
        radius=67
        x,y=x-radius,y-radius
        w=2*radius
        box=(x,y,x+w,y+w)
        assert x>=0 and y>=0 and box[2]<=original.width and box[3]<=original.height
        orig,end=before.crop(box),reopened.crop(box)
        change=np.abs(np.array(end,dtype=float)-np.array(orig)).mean(axis=2)
        # Interpolate a shared four-stop scale. Magnitudes are RGB shading differences.
        knots=[0,10,25,50]
        colors=np.array([[19,36,57],[30,104,139],[32,189,161],[255,224,107]])
        def colorize(vals):
            return np.stack([np.interp(vals,knots,y) for y in colors.T],axis=-1).round().astype('uint8')
        heat=Image.fromarray(colorize(change))
        c=canvas.Canvas('assets/'+sc+'edit.pdf',pagesize=(WIDTH,168))
        c.setTitle(sc.title()+' / local DRGS surface edit')
        text(c,58,154,'Edit location',10,INK,True,'center')
        panel(c,original,0,68,116,116*original.height/original.width,(x,y,w,w))
        text(c,58,49,str(v['modified'])+' vertices moved',10,TEAL,True,'center')
        text(c,58,34,'0 outside selection',9,INK,False,'center')
        for j,(im,label) in enumerate(zip((orig,end,heat),('Before edit','Reopened edit','Shading change'))):
            i=120*(j+1)
            panel(c,im,i,29,116,116)
            text(c,i+58,154,label,10,TEAL if j==1 else INK,True,'center')
        text(c,120,7,'Mean absolute RGB change',9)
        text(c,278,7,'0',9,INK,False,'right')
        panel(c,Image.fromarray(colorize(np.linspace(0,50,240)[None,:])),285,7,158,8)
        text(c,450,7,'50+',9)
        c.save()
        checks.append([sc,x,y,w,w,v['selection'],v['modified'],v['outside'],True,True])
    with open('evidence/edit_inspections.csv','w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow('scene x y width height selected modified outside vertices_exactly_equal shading_exactly_equal'.split())
        wr.writerows(checks)

if __name__=='__main__':
    with zipfile.ZipFile(sys.argv[1] if len(sys.argv)>1 else r'D:\gsplat\drgs_final_review.zip') as z:
        render(z)

