"""Learned shared trilingual operation and intent encoder. Arithmetic is explicit."""
from train import *
import re,zlib
def features(q):
    s=' '+re.sub(r'\d+','@',q.lower())+' '
    v=torch.zeros(2048)
    idx=[zlib.crc32(s[j:j+i].encode())%2048 for i in range(2,6)for j in range(len(s)-i+1)]
    v.scatter_add_(0,torch.tensor(idx),torch.ones(len(idx)))
    return F.normalize(v,dim=0)
def controller():return nn.Sequential(nn.Linear(2048,48),nn.SiLU(),nn.Linear(48,8))
def calc(q,k):
    nums=re.findall(r'\d+',q)
    if len(nums)!=2 or max(map(len,nums))>32 or re.search(r'\d[.,٫]\d|(?:^|\s)-\d',q)or k>=6:return ''
    a,b=map(int,nums)
    return str([a+b,a-b,max(a,b),min(a,b),a*b,a//max(b,1)][k]) if k!=5 or b else ''
def data():
    frames=[
    ['Add X and Y','Omar had X and received Y','X + Y','What is the total of X and Y?','عددها X وأضفنا Y كم المجموع','اجمع X و Y','عندي X زاد Y شكد صار','X plus Y'],
    ['Subtract Y from X'.replace('Y from X','X then Y in order'),'X - Y','I had X and spent Y','X minus Y','شكد بقى من X بعد صرف Y','اطرح X ثم Y','كان X وخسر Y كم بقي','الباقي من X بعد خصم Y'],
    ['larger of X and Y','X max Y','أي عدد أكبر X أو Y','أعلى سعر بين X و Y','الأكبر X لو Y','maximum of X or Y'],
    ['smaller of X and Y','X min Y','أي عدد أصغر X أو Y','أدنى سعر بين X و Y','الأصغر X لو Y','minimum of X or Y'],
    ['multiply X by Y','X * Y','X boxes with Y each','X bags of Y each, total?','X صناديق في كل منها Y','اضرب X في Y','X مرات Y','X دفاتر سعر كل واحد Y'],
    ['divide X by Y','X / Y','share X equally among Y','X divided by Y','وزع X بالتساوي على Y','اقسم X على Y','قسمة X على Y'],
    ['Define TOPIC','Tell me about TOPIC','اشرح TOPIC','شنو TOPIC','عرف TOPIC','ما معنى TOPIC','صف TOPIC'],
    ['Do not add X and Y','Copy X + Y','لا تجمع X و Y','لا تحسب X - Y','اطبع X * Y','كم سعر TOPIC','انقل TOPIC','لماذا TOPIC','What does TOPIC cost','Repeat TOPIC','لا تشرح TOPIC','قارن TOPIC','user X code Y']]
    for k,group in enumerate(frames):
        for fmt in group:
            for subject in ['الماء','البيت','a clock','a stack','الوقت','a tree']:
                for prefix in ['','please ','ممكن ','اليوم ']:
                    yield prefix+fmt.replace('TOPIC',subject).replace('X','81').replace('Y','9'),k
def fit(seed,d):
    torch.manual_seed(seed);net=controller();o=torch.optim.AdamW(net.parameters(),lr=.009)
    rows=list(data());x=torch.stack([features(q)for q,k in rows]);y=torch.tensor([k for q,k in rows])
    for step in range(300):
        i=torch.randint(len(rows),(64,));l=F.cross_entropy(net(x[i]),y[i]);o.zero_grad();l.backward();o.step()
    torch.save(dict(weights=net.state_dict(),step=300,opt=o.state_dict(),rng=torch.get_rng_state(),seed=seed),d/f'gate-{seed}.pt')
    return net.eval()
if __name__=='__main__':fit(1901,Path(sys.argv[1]))

