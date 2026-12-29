from pathlib import Path
import sys,subprocess,pymupdf as pdf
from PIL import Image
cmd=Path.home()/'.agents/skills/nature-figure/scripts'
page=Image.new('RGB',(1190,3200),'white')
y=[0,0]
fs=sorted(Path('assets').glob('*.pdf'))
for i,k in enumerate(fs):
    with pdf.open(k) as doc:
        pix=doc[0].get_pixmap(matrix=pdf.Matrix(1.2,1.2))
        j=y.index(min(y))
        page.paste(Image.frombytes('RGB',(pix.width,pix.height),pix.samples),(j*595,y[j]))
        y[j]+=pix.height+18
page.crop((0,0,1190,max(y))).save("build/plots.png")
for k in fs:
    for task,args in [('audit_pdf_text',[]),('audit_figure_collisions',['--json-out',f'qa/{k.stem}.json','--overlay-pdf',f'build/{k.stem}.overlay.pdf'])]:
        r=subprocess.run([sys.executable,str(cmd/(task+'.py')),str(k),*args],capture_output=True)
        Path(f'qa/{k.stem}.{task}.txt').write_bytes(r.stdout+r.stderr)
        if r.returncode: print(k,task,r.returncode)
