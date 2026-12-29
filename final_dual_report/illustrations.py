"""Build the quantitative displays and image plates directly from the returned benchmark."""
from pathlib import Path
import io, json, sys, zipfile
import pandas as pd
import numpy as np
from PIL import Image
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Rectangle, Polygon
sys.path.insert(0,str(Path.home()/".agents/skills/nature-figure/scripts"))
from audit_panel_alignment import require_matplotlib_panel_alignment
mpl.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42,'font.family':'Arial','font.size':10,
 'axes.spines.right':False,'axes.spines.top':False,'legend.frameon':False,
 'axes.labelcolor':'#132737','text.color':'#132737','axes.linewidth':.65})
z=zipfile.ZipFile(sys.argv[1] if len(sys.argv)>1 else r'D:\gsplat\drgs_final_review.zip')
def read(n):
    return json.loads(z.read(n))
def img(n):
    return Image.open(io.BytesIO(z.read(n))).convert("RGB")
def frame(s):
    return pd.read_csv("evidence/"+s+".csv")
p=frame('benchmark_per_scene').set_index(['scene','method'])
m=frame('benchmark_mesh')
v=frame('benchmark_per_view')
s='room kitchen bonsai counter bicycle flowers garden stump treehill'.split()
eligible=[a for a in s if p.loc[a].isolated.all()]
assert len(eligible)==5
methods=['Graphdeco','FastGS','DRGS']
names=['Graphdeco 3DGS','FastGS','DRGS']
navy,amber,teal='#40587A','#B36122','#007968'
colors=[navy,amber,teal]
d=p.xs('DRGS',level=1).loc[s]
def save(f,k):
    f.canvas.draw()
    require_matplotlib_panel_alignment(f,json_out='qa/'+k+'.alignment.json',strict=True)
    f.savefig('assets/'+k+'.pdf',dpi=600)
    f.savefig('build/'+k+'.svg')
    plt.close(f)
def table(k,rows):
    Path('rows/'+k+'.tex').write_text('\n'.join(' & '.join(map(str,r))+r'\\' for r in rows)+'\n',encoding='utf8')
def fig(h,left=.16,bottom=.19):
    f,a=plt.subplots(figsize=(6.6,h))
    f.subplots_adjust(left=left,right=.97,top=.95,bottom=bottom)
    return f,a
def key(a,n=3):
    a.legend(loc="upper center",ncol=n,frameon=False,fontsize=9,bbox_to_anchor=(.5,1.02))
delta=[d[['psnr','ssim','lpips_vgg','lpips_alex']]-p.xs(b,level=1).loc[s,d.columns.intersection(['psnr','ssim','lpips_vgg','lpips_alex'])] for b in methods[:2]]
table('scene',[[i.capitalize(),*[f'{p.loc[(i,j),"psnr"]:.3f}' for j in methods],*[f'{x.loc[i,"psnr"]:+.3f}' for x in delta]] for i in s])
table('diff',[[i.capitalize(),*[f'{x.loc[i,t]:+.5f}' for x in delta for t in ('ssim','lpips_vgg','lpips_alex')]] for i in s])
table('cost',[[i.capitalize(),*[f'{p.loc[(i,j),t]:.1f}' for t in ('seconds','fps') for j in methods]] for i in eligible])
table('storage',[[i.capitalize(),*[f'{p.loc[(i,j),"gaussians"]/1e6:.3f}' for j in methods],f'{d.loc[i,"model_bytes"]/2**20:.1f}',f'{d.loc[i,"peak_bytes"]/2**30:.2f}',f'{d.loc[i,"reserved_bytes"]/2**30:.2f}'] for i in s])
b=frame('drgs_blocks')
diag=frame('drgs_diagnostics').set_index('scene')
table('guard',[[i.capitalize(),*[f'{diag.loc[i,t]:.5f}' for t in ('nominal','mse_db','structure_db','deployed')]] for i in s])
growth=[]
for i in s:
    g=pd.DataFrame(read('runs/official/'+i+'/42/DRGS/fit/growth.json'))
    assert (g.before+g.added-g.pruned-g.recycled==g.after).all()
    growth.append([i.capitalize(),*[f'{x:,}' for x in (g.before.iloc[0],g.added.sum(),g.recycled.sum(),g.pruned.sum(),g.after.iloc[-1],diag.loc[i,'redistributed'])]])
table('growth',growth)
table('blocks',[[i.capitalize(),*[f'{b[(b.scene==i)&(b.end>lo)&(b.end<=hi)].seconds.mean():.2f}' for lo,hi in ((0,12000),(12000,14000),(14000,15000),(15000,21000))],f'{diag.loc[i,"conflict"]*100:.3f}'] for i in s])
mm=m[m.condition=='matched'].sort_values(['scene','method'])
table('topology',[[r.scene.capitalize(),r.method,*[f'{x:,}' for x in (r.raw_triangles,r.clean_triangles,r.clean_components,r.clean_boundary)],f'{100*r.clean_largest/r.clean_triangles:.1f}'] for r in mm.itertuples()])
table('error',[[r.scene.capitalize(),r.method,f'{100*r.valid:.2f}',f'{100*r.clean_hit:.2f}',f'{r.clean_self_median:.6f}',f'{r.cross_view_median:.6f}',f'{r.cross_view_count:,}'] for r in mm.itertuples()])
table('clip',[[r.scene.capitalize(),r.method,f'{r.near:.5f}',f'{r.clean_components:,}',f'{100*r.clean_hit:.2f}',f'{r.clean_self_median:.6f}',f'{r.cross_view_median:.6f}'] for r in m[m.condition=='deployed'].sort_values(['scene','method']).itertuples()])
edit=[]
for i in ['room','kitchen','bonsai']:
    for j in ('DRGS','Graphdeco'):
        pair=m[(m.scene==i)&(m.method==j)].set_index('condition').loc[['matched','deployed']]
        edit.append([i.capitalize(),j,*[f'{r.edit_selection} / {r.edit_modified}' for r in pair.itertuples()],int(pair.edit_outside.sum()),f'{pair.mesh_wall_s.iloc[0]:.1f}'])
table('edit',edit)
f,a=fig(3.6)
a.axvline(0,ymax=.902,color='#424a51',lw=.9)
a.axhline(3.5,color='.75',lw=.7,ls='--')
for j,x in enumerate(delta):
    y=np.arange(9)+(.13 if j else -.13)
    a.hlines(y,0,x.psnr,color=colors[j],lw=1.4)
    a.scatter(x.psnr,y,s=26,color=colors[j],marker=['s','o'][j],label='DRGS minus '+names[j])
a.set(yticks=np.arange(9),yticklabels=[i.capitalize() for i in s],ylim=(8.55,-1.6),xlim=(-.43,.71),xlabel='PSNR difference (dB)    •    positive favors DRGS')
key(a,2)
save(f,'paired')
f,a=fig(3.5,.17,.2)
a.axhline(0,c='.5',lw=.7)
a.axvline(0,ymax=.84,c='.5',lw=.7)
for j,x in enumerate(delta):
    a.scatter(x.lpips_vgg,x.lpips_alex,marker=['s','o'][j],color=colors[j],s=33,label='DRGS minus '+names[j])
a.set(xlim=(-.096,.044),ylim=(-.122,.049),xlabel='LPIPS difference, VGG',ylabel='LPIPS difference, AlexNet')
for j,i,x,y in [(1,'treehill',-.073,-.11),(1,'bicycle',-.077,-.085),(0,'garden',.011,.015)]:
    a.text(x,y,i.capitalize(),fontsize=9,va='center')
key(a,2)
save(f,'perception')
f,a=fig(2.9,.15,.23)
for j,method in enumerate(methods):
    a.scatter(p.xs(method,level=1).loc[eligible].seconds,np.arange(5)+(.18*(j-1)),color=colors[j],s=36,marker=['s','o','D'][j],label=names[j])
a.set(xlim=(0,2200),ylim=(4.55,-1.5),yticks=np.arange(5),yticklabels=[i.capitalize() for i in eligible],xlabel='Charged time per scene (s)')

a.set_axisbelow(True)
key(a)
save(f,'charged')
f,a=fig(3.1,.12,.2)
for i in s:
    sub=b[b.scene==i]
    a.plot(sub.end/1000,sub.gaussians/1e6,color={'room':amber,'bicycle':teal}.get(i,'#9CA9BA'),lw=1.9 if i in ('room','bicycle') else 1,ls='--' if i=='room' else '-',zorder=4 if i in ('room','bicycle') else 2)
a.axvline(12,ls=':',lw=1,color=navy)
a.text(12.4,2.12,'Fixed count',color=navy)
a.text(18,1.99,'Bicycle',color=teal)
a.text(18,.74,'Room',color=amber)
a.set(xticks=range(0,22,3),xlim=(0,21.4),ylim=(0,2.34),xlabel='Completed updates (thousands)',ylabel='Gaussians (millions)')
save(f,'population')


def mesh(i,k,method='DRGS',cond='deployed'):
    return img(f'runs/mesh/{i}/42/{method}/mesh/{cond}/{k}.png')
def crop(im,frac=.34,center=(.5,.5)):
    w,h=im.size
    x,y=round(center[0]*w),round(center[1]*h)
    l=int(min(w,h)*frac/2)
    return im.crop((x-l,y-l,x+l,y+l))
def plate(k,entries,labels,columns):
    n=len(entries)//columns
    w,h=entries[0].size
    assert all(abs(u.width/u.height-w/h)<.015 for u in entries)
    height=6.6/columns*h/w+.29
    f,axs=plt.subplots(n,columns,figsize=(6.6,height*n),squeeze=False)
    f.subplots_adjust(left=.005,right=.995,bottom=.012/n,top=1-.26/(height*n),hspace=.30/(height-.29),wspace=.03)
    for a,im,title in zip(axs.flat,entries,labels):
        a.imshow(im,interpolation="none")
        a.set_axis_off()
        a.set_title(title,fontsize=9,pad=4)
    save(f,k)
def views(file):
    out=[]
    for method in methods:
        row=v[(v.view==file)&(v.method==method)].iloc[0]
        im=img(row.path)
        assert im.width==2*row.width
        if not out:
            out.append(im.crop((0,0,row.width,row.height)))
        out.append(im.crop((row.width,0,row.width*2,row.height)))
    return out
from comparisons import render
render(z)
plate('opening',[mesh('room','reference'),views('DSCF4819.JPG')[-1],mesh('room','reopen')],['Test photograph','Held-out rendering','Reopened surface'],3)
plate('pipeline',[mesh('room',k) for k in ('reference','prediction','depth','raw','clean','wire')],['Test photograph','Prediction','Expected depth','Raw mesh','After cleanup','Wireframe'],3)
def sketch(h):
    f=plt.figure(figsize=(6.6,h/72))
    a=f.add_axes([0,0,1,1],xlim=(0,475),ylim=(0,h))
    a.set_axis_off()
    return f,a
def txt(x,y,t,c=navy,bold=False,size=10):
    a.text(x,y,t,ha='center',va='center',color=c,fontsize=size,weight='bold' if bold else 'normal')
def arrow(x,y,X,Y,c=navy):
    a.annotate('',(X,Y),(x,y),arrowprops=dict(arrowstyle='-|>',color=c,lw=1.2))
def node(x,y,w,t,c=navy):
    a.add_patch(Rectangle((x-w/2,y-18),w,36,lw=.8,ec=c,fc='#f7fafb'))
    txt(x,y,t,c,True,9.5)
f,a=sketch(151)
node(58,75,110,'Photographs\nPoses and points')
for y,l,r,c in [(115,'Official fits\n9 scenes × 3 methods','Held-out RGB\n246 views per method',teal),(35,'Mesh parents\n3 scenes × 2 methods','Depth → TSDF → edit\n2 cutoffs per parent',navy)]:
    arrow(114,75,160,y,c)
    node(232,y,142,l,c)
    arrow(304,y,333,y,c)
    node(403,y,137,r,c)
save(f,'study')
f,a=sketch(160)
a.add_patch(Polygon([(26,77),(302,149),(302,5)],fc='#eef4f5',ec=navy,lw=.8))
a.plot([26,315],[77,77],ls='--',lw=.9,color=navy)
a.plot([26,273],[77,118],lw=1,color=amber)
a.plot([143,143],[28,132],color=teal,lw=2)
a.scatter([26,143,273],[77,96.4,118],s=[20,26,20],color=[navy,teal,amber],zorder=3)
txt(40,52,'Camera')
txt(143,145,'Image plane',teal,True)
txt(177,88,'Pixel',teal)
txt(249,145,'Point',amber)
a.add_patch(Ellipse((273,118),53,17,angle=20,color=amber,alpha=.3))
arrow(321,77,354,77)
a.add_patch(Rectangle((363,29),104,99,fc='#f4f6f9',ec=navy))
for w in (79,53,28):
    a.add_patch(Ellipse((415,80),w,w*.4,angle=27,ec=teal,fc='#d8eee8'))
txt(415,145,'Footprint',teal,True)
txt(415,14,'Image coordinates')
txt(232,44,'Optical axis')
save(f,'camera')
f,a=sketch(130)
for x,y,w,h,c in [(102,71,124,46,navy),(306,57,68,41,teal),(395,91,68,41,teal)]:
    a.add_patch(Ellipse((x,y),w,h,angle=21,ec=c,fc='#e4f0f1',lw=1.2))
    a.scatter([x],[y],color=c,s=16,zorder=4)
a.plot([31,173],[44,98],'--',color=navy,lw=.9)
a.plot([263,435],[41,106],'--',color=teal,lw=.9)
arrow(185,72,243,72)
txt(215,87,'Split')
txt(102,15,'Parent and principal axis',navy,True)
txt(353,15,'Two narrower children',teal,True)
save(f,'split')
f,a=fig(2.8,.22,.21)
for y,label,lo,hi,c in [(4,'Growth',.6,12,navy),(3,'Fitted near plane',9,21,teal),(2,'Paired SH steps',12,21,navy),(1,'Feature terms',14,21,teal),(0,'Rate taper',19.2,21,amber)]:
    a.barh(y,hi-lo,left=lo,height=.46,color=c)
    a.text(-.4,y,label,ha='right',va='center',fontsize=9.5)
a.barh(1,1,left=14,height=.46,color=amber)
a.text(17.8,1,'Dual range',color='white',ha='center',va='center',fontsize=9)
a.scatter([3,6],[4,4],marker='D',color=amber,s=38,zorder=4)
a.scatter([12],[4],marker='o',color=teal,s=45,zorder=4)
a.text(12.8,4,'Redistribute once',va='center',fontsize=9)
a.text(4.5,4.56,'Opacity resets',ha='center',fontsize=9,color=amber)
a.spines.left.set_visible(False)
a.set(yticks=[],xticks=[0,3,6,9,12,14,15,18,21],xlim=(0,21.2),ylim=(-.5,4.99),xlabel='Training index (thousands)')
save(f,'schedule')
f,a=sketch(169)
node(55,88,106,'Render\nand target')
node(220,137,162,'Full-image loss gradient',navy)
node(186,43,108,'Detached patch\nOne range per call',teal)
node(322,43,115,'Frozen VGG16\nBlock projection',teal)
node(423,137,97,'Sum and\nbackpropagate')
arrow(109,94,139,137)
arrow(109,78,131,44,teal)
arrow(241,43,264,43,teal)
arrow(380,43,424,43,teal)
arrow(424,43,424,118,teal)
arrow(302,137,374,137)
txt(259,10,'Patch correction only on scheduled updates',teal)
txt(337,151,'All pixels',navy,False,9)
save(f,'feature')



from matplotlib.collections import LineCollection
base="runs/mesh/room/42/DRGS/mesh/deployed/"
unpack=lambda n:np.load(io.BytesIO(z.read(base+n)))
surf=unpack('surface.npz')
sel=np.array(read(base+'create.json')['indices'])
plan=read(base+'edit.json')
cam=np.array(read(base+'cameras.json')['poses'][0])[:3,:3]
up=np.array(plan['delta'])/np.linalg.norm(plan['delta'])
side=cam[:,0]-up*np.dot(cam[:,0],up)
coords=lambda x: (x-plan['anchor'])@np.column_stack((side/np.linalg.norm(side),up))/plan['radius']
xy=coords(surf['points'])
post=coords(unpack('reopen.npy'))
faces=surf['faces']
tri=faces[np.isin(faces,sel).any(axis=1)]
f,a=fig(3.4,.09,.08)
a.set_aspect('equal')
a.add_collection(LineCollection(xy[tri[:,[0,1,2,0]]],colors='#a1afbe',linewidths=.6))
a.scatter(*xy[sel].T,s=13,color=navy,label='Selected vertices')
a.scatter(*post[sel].T,s=12,marker='D',color=teal,label='Reopened positions')
a.add_collection(LineCollection(np.stack([xy[sel],post[sel]],axis=1),colors=amber,linewidths=1))
a.set(xlim=(-2.45,2.45),ylim=(-1.35,1.45))
a.axis('off')
a.legend(loc='upper left',fontsize=9)
a.annotate('',(1.58,.38),(1.58,-.2),arrowprops=dict(arrowstyle='-|>',color=amber,lw=1.4))
a.text(1.58,-.33,'Camera up',ha='center',fontsize=9)
save(f,'patch')



