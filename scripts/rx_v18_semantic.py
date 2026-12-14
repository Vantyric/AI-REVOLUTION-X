"""Follow-up local facts. No answer lookup, lexical rules, topic lists or calculators at inference."""
from rx_v18_math import *
# Each item is a concept, with two surfaces and three independently authored short descriptions.
topics=[
('a magnet','المغناطيس','can attract iron','يجذب الحديد','يجذب الحديد'),
('a cube','المكعب','has six square faces','له ستة أوجه مربعة','عنده ست أوجه مربعة'),
('a hexagon','السداسي','has six sides','له ستة أضلاع','عنده ست أضلاع'),
('a prism','المنشور الزجاجي','can split white light into colors','قد يحلل الضوء الأبيض إلى ألوان','يگدر يفرّق الضوء الأبيض لألوان'),
('an echo','الصدى','is reflected sound','صوت منعكس','صوت يرجع من ينعكس'),
('a filter','المرشح','can remove particles from water','قد يزيل الشوائب من الماء','ينظف المي من بعض الشوائب'),
('a keyboard','لوحة المفاتيح','lets us type text','تتيح كتابة النص','نكتب بيها نص'),
('a compiler','المترجم البرمجي','translates code','يترجم الشيفرة','يحوّل الكود'),
('a stack','المكدس','removes the last item added first','يخرج آخر عنصر مضاف أولا','يطلع آخر شي ضفناه بالبداية'),
('a queue','الطابور','serves the first arrival first','يخدم أول من يصل أولا','يخدم اللي يجي أول واحد'),
('a byte','البايت','usually has eight bits','يتكون عادة من ثمانية بتات','عادة بيه ثمان بتات'),
('a password','كلمة المرور','should be kept secret','يجب إبقاؤها سرية','لازم تبقى سرية'),
('a seed','البذرة','needs water to germinate','تحتاج إلى الماء للإنبات','تحتاج مي حتى تنبت'),
('a root','الجذر','can absorb water from soil','يمتص الماء من التربة','يمتص المي من التراب'),
('a leaf','الورقة الخضراء','can use sunlight to make sugars','تستعمل الضوء لإنتاج السكريات','تستعمل الضوء حتى تصنع سكر'),
('the heart','القلب','pumps blood','يضخ الدم','يضخ الدم'),
('a lens','العدسة','bends light','تكسر مسار الضوء','تغيّر مسار الضوء'),
('an insulator','العازل الحراري','slows heat transfer','يقلل انتقال الحرارة','يبطئ انتقال الحرارة'),
('a kilometer','الكيلومتر','equals a thousand meters','يساوي ألف متر','يساوي ألف متر'),
('a minute','الدقيقة','has sixty seconds','تساوي ستين ثانية','بيها ستين ثانية'),
('a chord','وتر الدائرة','connects two points on a circle','يصل بين نقطتين على محيطها','يوصل نقطتين على محيطها'),
('a diameter','قطر الدائرة','is twice the radius','يساوي ضعف نصف القطر','يساوي ضعفين نص القطر'),
('a remainder','باقي القسمة','is zero for exact division','يساوي صفرا عند القسمة التامة','يصير صفر إذا القسمة تامة'),
('a negative integer','العدد الصحيح السالب','is less than zero','أصغر من الصفر','أصغر من الصفر')]
def examples():
    A=[['Define {}.','Explain {} simply.','What is {}?','Tell me one fact about {}.','Describe {} in one sentence.','What about {}?'],
       ['عرف {}.','حدثني عن {}.','ما هو {}؟','ما وظيفة {}؟','معلومة عن {}','اشرح لي {}.'],
       ['شنو {}؟','احچيلي عن {}','شنو تعرف عن {}؟','فسرلي {}','شنو فايدة {}؟','عرفلي {}.']]
    B=[['Briefly describe {} for a child.','Can you say something about {}?'],['بم يتميز {}؟','أريد وصفا موجزا عن {}.'],['أگلك شنو سالفة {}؟','ممكن تشرحلي {} بكلمتين؟']]
    out=[]
    for k,(u,v,*a) in enumerate(topics):
        for l in range(3):
            ans=(v if l else u[0].upper()+u[1:])+' '+a[l]+'.'
            for frame in A[l]+B[l]:
                out.append(dict(q=frame.format(v if l else u),a=ans,topic=k,lang=l,train=frame in A[l]))
    return out
class Voice(nn.Module):
    def __init__(self,m):
        super().__init__()
        self.register_buffer('E',m.E.weight.detach())
        self.down=nn.Sequential(nn.Linear(1200,96),nn.Tanh())
        self.gate=nn.Linear(96,1)
        self.gru=nn.GRU(176+96,96,batch_first=True)
        self.up=nn.Linear(96,176)
    def forward(self,tok,z,h=None):
        x=torch.cat([self.E[tok]*16,z[:,None].expand(-1,tok.shape[1],-1)*3],-1)
        y,h=self.gru(x,h)
        return self.up(y)@self.E.T,h
@torch.no_grad()
def generate(net,m,x,arm):
    z=net.down(x);gate=net.gate(z).flatten().sigmoid()
    if arm=='shuffle':z=z.roll(13,0)
    if arm=='zero':z=z*0
    if arm=='noE':z=net.down(torch.cat([x[:,:1024],0*x[:,1024:]],1))
    out=[];ids=torch.full((len(x),1),m.bos);h=None
    for k in range(56):
        logits,h=net(ids,z,h);ids=logits.argmax(-1);out.append(ids)
    return [m.text(q[:q.index(m.eos)])if m.eos in q else ''for q in torch.cat(out,1).tolist()],gate
def run(s):
    job=Run(f'voice-{s}','factual generation',s)
    torch.manual_seed(s);m=frozen('prime')
    train=[r for r in examples()if r['train']]
    test=[r for r in examples()if not r['train']]
    old=protected()
    extra=[r for r in read(V/'corpus/train.json')if r['q']]+read(P/'data/train.json')[:1200]
    assert not {r['q']for r in test}&{r['q']for r in train+extra+old+pil()}
    x=inputs(m,train);neg=inputs(m,extra)
    ids=nn.utils.rnn.pad_sequence([torch.tensor([m.bos]+encode(' '+r['a'])+[m.eos]) for r in train],batch_first=True,padding_value=-100)
    net=Voice(m);opt=torch.optim.AdamW(net.parameters(),lr=.005)
    t=clock();curve=[];total=0
    for i in range(760):
        ix=torch.randint(len(x),(32,))
        z=net.down(x[ix]);p,_=net(ids[ix,:-1].clamp_min(0),z)
        y=ids[ix,1:];total+=int((y!=-100).sum())
        l=F.cross_entropy(p.flatten(0,1),y.flatten())
        a=net.gate(z);b=net.gate(net.down(neg[torch.randint(len(neg),(48,))]))
        loss=l+.4*(F.softplus(-a).mean()+F.softplus(b).mean())
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        if i%40==39:curve.append([i+1,l.item(),loss.item(),total])
    dt=clock()-t
    torch.save(dict(weights=net.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),step=760,seed=s,parent=sha(D/'2560.pt')),job.path/'voice.pt')
    prior=answers(m,old[:90],64)+answers(m,old[90:],32)
    base=answers(m,test,56);raw=read(P/'grow-control-1801-0/answers.json')
    rows=[];replaced=[]
    for group,bank,prev in [('old',old,prior),('pilot',pil(),raw),('new',test,base)]:
        vec=inputs(m,bank)
        for arm in (['full','zero','shuffle','noE','parent']if group=='new'else ['full']):
            generated,p=generate(net,m,vec,arm)
            active=p>=.95 if arm!='parent'else p<0
            out=[z if flag else w for z,w,flag in zip(generated,prev,active)]
            if arm=='full':save(job.path/(group+'.json'),out)
            correct=[int(t==r['a'])for t,r in zip(out,bank)if r['a']]
            lost=[i for i,(r,z,w)in enumerate(zip(bank,out,prev))if r['a'] and z!=r['a']==w]
            if group=='old':replaced=lost
            rows.append(dict(bank=group,arm=arm,hits=sum(correct),flags=correct,lost=lost,n=len(correct),routed=int(active.sum()),languages=[sum(b==r['a'] for b,r in zip(out,bank)if r['lang']==l)for l in range(3)]))
    job.finish(params=sum(p.numel()for p in net.parameters()),fit=dt,steps=760,train=len(train),targets=total,positions=int((ids[:,1:]!=-100).sum()),curve=curve,rows=rows,lost=replaced,approved=False)
if __name__=='__main__':
    for s in seeds:run(s)
