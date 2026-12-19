"""Run from this directory to verify DRGS evidence and typeset the numeric exhibits."""
import csv, hashlib
from pathlib import Path
from statistics import mean
from PIL import Image
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
mpl.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'pdf.fonttype':42,'text.color':'#183349'})
def read(name):
    with open('data/'+name+'.csv',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def numbers(rows,k):
    return [float(r[k]) for r in rows]
def avg(rows,k):
    return mean(numbers(rows,k))
def save(name):
    plt.savefig('figures/'+name+'.pdf',bbox_inches='tight',pad_inches=.08)
    plt.close()
def write(name,rows):
    Path('data/'+name+'.tex').write_text('\n'.join(' & '.join(row)+r'\\' for row in rows),encoding='utf8')
def vals(row,keys):
    return [format(float(row[k]),fmt) for k,fmt in keys]
c=read('c3_pairs')
d=[r for r in c if r['seed']=='42']
o=read('official_scenes')
v=read('official_pairs')
p=[r for r in read('paired_views') if r['arm']=='C3_dual_rms']
assert len(c)==15 and len(d)==len(o)==9 and len(v)==246 and len(p)==345
for scene in o:
    views=[r for r in v if r['scene']==scene['scene']]
    assert len(views)==int(scene['views'])
    for k in ['png_psnr','png_ssim','png_lpips_vgg']:
        assert abs(avg(views,k)-float(scene[k]))<1e-6
assert [(r['scene'],r['seed']) for r in c if r['quality_pass']!='True']==[('bicycle','44')]
assert round(100*(1-avg(d,'seconds')/avg(d,'a0_seconds')),1)==47.1
for a in c:
    q=[r for r in p if (a['scene'],a['seed'])==(r['scene'],r['seed'])]
    assert len(q)==int(a['views'])
    for k in ['png_psnr','png_ssim','png_lpips_vgg']:
        assert abs(avg(q,k)-float(a[k]))<1e-6
for base in ['fastgs','a06']:
    ref={(r['scene'],r['view']):r for r in read(base+'_official')}
    for r in v:
        b=ref[r['scene'],r['view']]
        assert r['target']==b.get('target',b.get('target_sha256'))
        for k in ['psnr','ssim','lpips_vgg']:
            assert abs(float(r['png_'+k])-float(b[k])-float(r['vs_'+base+'_'+k]))<1e-6
print('Speed',avg(d,'a0_seconds')/avg(d,'seconds'),'means',*[avg(o,k) for k in ['png_psnr','png_ssim','png_lpips_vgg']])
blue,green,orange='#315D85','#008476','#C45229'
def panels(name,rows,fields):
    fig,axes=plt.subplots(1,len(fields),figsize=(7.1,3.15),layout='constrained')
    for i,(ax,(key,title,baseline,sign)) in enumerate(zip(axes,fields)):
        x=numbers(rows,key)
        ax.barh(range(len(rows)),x,left=0,color=[green if (a-baseline)*sign>0 else orange for a in x],height=.58)
        ax.set_yticks(range(len(rows)),[r['scene'].title() if not i else '' for r in rows])
        ax.invert_yaxis()
        ax.set_title(title,fontsize=10,loc='left')
        ax.axvline(baseline,color='#233747',lw=.85)
        if baseline: ax.set_xlim(1.65,2.08)
        ax.tick_params(length=0,pad=4,labelsize=8)
        ax.grid(axis='x',alpha=.25)
        ax.set_axisbelow(True)
    save(name)
panels('development',d,[('vs_clip_png_psnr','PSNR (dB)',0,1),('vs_clip_png_ssim','SSIM',0,1),('vs_clip_png_lpips_vgg','LPIPS',0,-1),('speedup','Speed factor',2,1)])
panels('official',o,[('vs_fastgs_psnr','PSNR (dB)',0,1),('vs_fastgs_ssim','SSIM',0,1),('vs_fastgs_lpips_vgg','LPIPS',0,-1)])
panels('archive',o,[('vs_a06_psnr','PSNR (dB)',0,1),('vs_a06_ssim','SSIM',0,1),('vs_a06_lpips_vgg','LPIPS',0,-1)])
fig,ax=plt.subplots(figsize=(7,3))
for i,r in enumerate(d):
    x,y=float(r['seconds']),float(r['a0_seconds'])
    ax.plot([x,y],[i,i],lw=2,color='#C5D2DC')
    ax.scatter([x,y],[i,i],color=[green,blue],s=32)
ax.set_yticks(range(9),[r['scene'].title() for r in d])
ax.invert_yaxis()
ax.set_xlabel('Method time per scene (seconds)')
ax.grid(axis='x',alpha=.2)
ax.text(300,-.9,'DRGS',ha='center',color=green)
ax.text(570,-.9,'30K baseline',ha='center',color=blue)
save('seconds')
b=sorted([r for r in p if r['scene']=='bicycle' and r['seed']=='44'],key=lambda r:float(r['delta_png_ssim']))
x=numbers(b,'delta_png_ssim')
fig,ax=plt.subplots(figsize=(7.1,2.85))
ax.bar(range(22),x,color=[green if t>0 else orange for t in x])
ax.axhline(0,color='black',lw=.6)
ax.axhline(mean(x),color=blue,ls='--',lw=1)
ax.set_xticks(range(22),[r['view'][-8:-4] for r in b],rotation=60,fontsize=8)
ax.set_ylabel('Change in PNG SSIM')
ax.set_xlabel('Bicycle camera number, ordered by change')
save('repeat')
print('Bicycle losses',sum(t<0 for t in x),mean(x))
metrics=[('png_psnr','.3f'),('png_ssim','.6f'),('png_lpips_vgg','.5f')]
diff=[('vs_clip_png_psnr','+.3f'),('vs_clip_png_ssim','+.6f'),('vs_clip_png_lpips_vgg','+.5f')]
write('dev',[[r['scene'].title(),r['views']]+vals(r,metrics+[('a0_seconds','.1f'),('seconds','.1f'),('speedup','.2f')]) for r in d])
write('test',[[r['scene'].title(),r['views']]+vals(r,metrics+[('seconds','.1f'),('fps_1080p','.1f'),('gaussians',',.0f')]) for r in o])
write('repeat',[[r['scene'].title(),r['seed']]+vals(r,diff+[('speedup','.2f')])+['Pass' if r['quality_pass']=='True' else 'Fail'] for r in c if r['seed']!='42'])
s=read('4ad_screen')
write('screen',[[r['arm'].replace('_',' ').capitalize()]+vals(r,diff)+vals(next(a for a in s if a['scene']=='flowers' and a['arm']==r['arm']),[diff[1]]) for r in s if r['scene']=='bicycle'])
ac=[r for r in read('4ac_comparisons') if r['policy']=='adaptive' and r['seed']=='42']
for name,arms in [('loss',['C0_standard','C1_dual','C2_standard_rms','C3_dual_rms','C4_rgb','C5_sparse']),('variants',['C3_dual_rms','grow_gated','sh4','C3_long'])]:
    rows=[]
    for arm in arms:
        group=[r for r in ac if r['arm']==arm and (name=='variants' or r['scene'] in ['garden','bicycle','bonsai','flowers'])]
        assert len(group)==(4 if name=='loss' else 9)
        rows.append([{'C0_standard':'Standard','C1_dual':'Dual range','C2_standard_rms':'Standard + RMS','C3_dual_rms':'Dual range + RMS' if name=='loss' else 'DRGS','C4_rgb':'RGB only after 15K','C5_sparse':'Sparse refinement','grow_gated':'Gated growth','sh4':'SH every fourth step','C3_long':'Extended to 23K'}[arm]]+[format(avg(group,k),fmt) for k,fmt in metrics+[('seconds','.2f')]])
    write(name,rows)
plates=[]
for r in o:
    scene=r['scene']
    views=[a for a in v if a['scene']==scene]
    assert len(views)==int(r['views'])
    for k,_ in metrics: assert abs(avg(views,k)-float(r[k]))<1e-6
    plates.append(r'\clearpage\subsection{'+scene.title()+'}\n'+r'\textbf{Reference photograph}\hfill\textbf{DRGS rendering}\par')
    for a in [views[0],views[len(views)//2],views[-1]]:
        file=scene+a['index']+'.png'
        path=Path('figures')/file
        assert hashlib.sha256(path.read_bytes()).hexdigest()==a['pair_sha256']
        im=Image.open(path).convert('RGB')
        assert hashlib.sha256(im.crop((0,0,im.width//2,im.height)).tobytes()).hexdigest()==a['target']
        plates.append(r'\includegraphics[width=\linewidth]{'+file+r'}\par{\small '+a['view'].replace('_',r'\_')+r'\hfill '+ ' dB / '.join(vals(a,metrics[:2]))+' / '+vals(a,metrics[2:])[0]+r'}\par\medskip')
Path('data/gallery.tex').write_text('\n'.join(plates).removeprefix(r'\clearpage'),encoding='utf8')



