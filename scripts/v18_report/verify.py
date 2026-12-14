import csv,json,hashlib,subprocess,zipfile,re
from pathlib import Path
from pypdf import PdfReader
import pypdfium2 as pdf
from PIL import Image
P=Path('runtime/v18');D=P/'HANDOVER';R=P/'render'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
reg=json.loads((D/'RX-EXPERIMENT-REGISTRY.json').read_text())
assert reg['head']==subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
for f,s in reg['files'].items():assert sha(f)==s,f
for p in D.glob('*TEACHER*.csv'):
    for row in csv.DictReader(p.open()):assert abs(float(row['percent'])-100*int(row['correct'])/int(row['n']))<1e-7
for p in sorted(D.glob('*.pdf')):
    lang=p.stem[-2:];pages=json.loads((R/(lang+'.json')).read_text())
    doc=PdfReader(p);assert len(doc.pages)==len(pages)
    render=pdf.PdfDocument(str(p));sheet=Image.new('RGB',(6*150,((len(pages)+5)//6)*212),'#dde9ef')
    for i,page in enumerate(doc.pages):
        text=page.extract_text()
        assert len(text)>105 and chr(0xfffd) not in text,(p,i,len(text))
        frame=render[i].render(scale=.85).to_pil().convert('RGB')
        if i in (0,7,9,12,19,20,25,31,35,40,42):frame.save(R/f'{lang}-{i}.png')
        frame.thumbnail((148,210));sheet.paste(frame,(i%6*150,i//6*212))
    sheet.save(R/f'{lang}-overview.png')
files=sorted(p for p in D.iterdir() if p.name!='SHA256SUMS.txt')
assert len(files)==18,len(files)
for p in files:
    if p.suffix in ('.md','.csv','.json'):
        s=p.read_text()
        assert not re.search(r'(PRIVATE KEY|github_pat_|ghp_\w{20}|hf_\w{32}|rx18=[0-9a-f]|"session"\s*:)',s)
(D/'SHA256SUMS.txt').write_text(''.join(sha(f)+'  '+f.name+'\n'for f in files))
z=P/'REVOLUTION-X-v1.8-RX-GENESIS-EVOLUTION-HANDOVER-20261214.zip'
with zipfile.ZipFile(z,'w',compression=zipfile.ZIP_DEFLATED) as a:
    for f in sorted(D.iterdir()):a.write(f,f.name)
with zipfile.ZipFile(z) as a:
    assert len(a.namelist())==19 and a.testzip() is None
    for f in D.iterdir():assert hashlib.sha256(a.read(f.name)).hexdigest()==sha(f)
(P/'bundle.sha256').write_text(sha(z)+'\n')
print('verified',len(reg['files']),len(files),len(doc.pages),sha(z))
