"""Check the physical page budget, links, contents and printable area after compiling."""
import pymupdf as fitz
import json,sys
from pathlib import Path
from PIL import Image,ImageDraw
sys.stdout.reconfigure(encoding='utf-8')
doc=fitz.open(sys.argv[1] if len(sys.argv)>1 else 'build/main.pdf')
print(len(doc),'pages')
root=Path("build")
root.mkdir(exist_ok=True)
counts=[]
issues=[]
links=0
for i,p in enumerate(doc):
    if i%16==0: grid=Image.new('RGB',(1100,1596),'#cccccc')
    text=p.get_text()
    if '??' in text or '\ufffd' in text:issues.append([i+1,'missing text'])
    if abs(p.rect.width-595)>1 or abs(p.rect.height-842)>1:issues.append([i+1,'paper'])
    words=[w for w in p.get_text('words') if w[1]>75 and w[1]<772]
    if len(words)<25:issues.append([i+1,'sparse'])
    for w in words:
        if w[0]<54 or w[2]>541:issues.append([i+1,w[4],w[0],w[2]])
    for l in p.get_links():
        links+=1
        if l['kind'] in (fitz.LINK_GOTO,fitz.LINK_NAMED) and l.get('page',-1) not in range(len(doc)): issues.append([i+1,'link'])
        if l['kind']==fitz.LINK_URI and not l.get('uri','').startswith('https://'): issues.append([i+1,'uri'])
    counts.append(len(words))
    print(i+1,len(words),round(max(w[3] for w in words)) if words else 0,' '.join(w[4] for w in words[:6]))
    pix=p.get_pixmap(matrix=fitz.Matrix(.445,.445))
    grid.paste(Image.frombytes('RGB',(pix.width,pix.height),pix.samples),((i%4)*275+4,((i%16)//4)*399+2))
    ImageDraw.Draw(grid).text(((i%4)*275+127,((i%16)//4)*399+378),str(i+1),fill='black')
    if i%16==15 or i+1==len(doc):grid.save(f'build/grid{i//16}.png')
assert all(1<=ref[2]<=len(doc) for ref in doc.get_toc())
assert all(x in doc[0].get_text() for x in ['Nguyễn Vũ Long','Nguyễn Tuấn Khôi','HK261-DAGD1-578'])
assert sum('27.58988' in p.get_text() for p in doc)>=2
assert all(('Page '+str(i-5)+'/'+str(len(doc)-6)) in doc[i].get_text() for i in range(6,len(doc)))
print('issues',issues[:12],'links',links)
Path('qa/document.json').write_text(json.dumps(dict(pages=len(doc),words=counts,links=links,issues=issues),indent=2))
assert len(doc)<=65 and not issues
