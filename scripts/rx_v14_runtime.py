"""AI REVOLUTION-X • COMPETITION EDITION 2026. Experimental local CLI."""
from rx_v14_core import *
import argparse
def learn_once():
    # The subprocess receives no conversation, arguments, code or model output.
    from revolution_x.resources import snapshot
    h=snapshot()
    if h['host_available_bytes']<6*G or shutil.disk_usage('.').free<20*G:raise RuntimeError('headroom')
    env=dict(os.environ,HF_HUB_OFFLINE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    proc=subprocess.run([sys.executable,'scripts/rx_v14_cycle.py'],timeout=25,check=True,
        stdin=subprocess.DEVNULL,capture_output=True,env=env,text=True)
    return json.loads(proc.stdout)
def independent(message):
    from rx_v14_genesis import vocab,ix,torch
    try:tokens=[ix[w] for w in message.strip().split()]
    except KeyError:return None
    if not tokens or len(tokens)>80 or min(tokens)<3:return None
    return torch.tensor(tokens)
class OmegaChat:
    def __init__(self):
        self.router=Router();self.q=None;self.student=None;self.records=[];self.session=[];self.used=False
    def language(self):
        if self.q is None:
            from rx_v12_infer import setup
            self.q=setup();self.q[0].eval()
        return self.q
    def scratch(self):
        if self.student is None:
            from rx_v14_genesis import Omega,torch,vocab
            file=P/'gen-compact-48-2203/1200.pt'
            if sha(file)!=read(P/'student.json')['sha256']:raise ValueError('student checksum')
            ck=torch.load(file,map_location='cpu',weights_only=True)
            assert ck['vocab']==vocab
            self.student=Omega('compact',48);self.student.load_state_dict(ck['model']);self.student.eval()
        return self.student
    def raw(self,text):
        from rx_v14_genesis import vocab,torch
        s=independent(text)
        if s is None:return None
        with torch.no_grad():p=self.scratch()(s[None])[0]
        return ' '.join(vocab[i] for i in p.tolist() if i>2)
    def once(self,text,mode='base',messages=None,cap=96,allowed=None,learned=True,history=False):
        if not isinstance(text,str) or not text.strip() or len(text)>6000:raise ValueError('طول المدخل غير مناسب')
        if mode not in ['base','hybrid','independent']:raise ValueError('mode')
        t=clock();result=None
        if allowed is None:
            gate=P/'arena/gate.json'
            allowed=tuple(k for k in read(gate)['allowed'] if k in (1,2)) if gate.exists() else ()
        if mode=='hybrid':result=self.router.answer(text,learned,allowed)
        route=clock()-t
        if mode=='independent':
            y=self.raw(text)
            result=dict(engine='genesis' if y else 'abstain',text=y or 'خارج نطاق نموذج الحركات التجريبي ذي الثمانية مواضع')
        if result is None:
            from rx_v14_stream import run,health
            m,tok=self.language();health()
            msgs=messages or ([dict(role='system',content='Answer concisely in the user language. Do not claim to use unavailable tools.')]+(self.session[-4:] if history else [])+[dict(role='user',content=text)])
            start=clock();z=run(m,tok,msgs,cap)
            result=dict(engine='Qwen3-4B',text=''.join(z['chunks']),ttft=z['ttft']+start-t,inp=z['inp'],n=z['n'],in_tps=z['in_tps'],out_tps=z['out_tps'],prep=z['prep'],peak=z['peak'])
        seconds=clock()-t;result.setdefault('ttft',seconds)
        result.update(mode=mode,seconds=seconds,dispatch_s=route)
        if history:self.session=(self.session+[dict(role='user',content=text),dict(role='assistant',content=result['text'])])[-4:]
        self.records=(self.records+[{k:v for k,v in result.items() if k!='text'}])[-64:]
        return result
    def command(self,s):
        # Called only by operator console on literal input. Model outputs never feed this interface.
        s=s.strip().rstrip('؟.').strip()
        if s.startswith('/ring '):
            from rx_v14_power import test_operator
            return test_operator(s[6:])
        if s in ['طور نفسك في الرياضيات','تعلم مهارة رياضية جديدة','نفذ دورة تطوير بحثية']:
            if self.used:return 'استُهلكت دورة التعلّم الواحدة في هذه الجلسة'
            self.used=True
            return dict(skill='addition 0..31, retention subtraction',order=['old','new'],denominator=256,next='تقييم مستقل على مدى أوسع قبل أي قرار',**learn_once())
        if s=='اختبر قدراتك':
            result=[self.once(p,'hybrid') for p in ['احسب 127 * 17','سجل المشروع version']]
            return dict(answers=result,passed=sum(z['text']==v for z,v in zip(result,['2159','1.4'])))
        if s=='قارن نموذجك الحالي بالأساس' or s.startswith('قارن نموذجك الحالي بالأساس |'):
            p=s.partition('|')[2].strip() or 'احسب (75 + 13) * 4'
            return [self.once(p,m) for m in ('base','hybrid','independent')]
        if s.startswith('اقرأ هذه النتائج وقارنها '):return choose(s.removeprefix('اقرأ هذه النتائج وقارنها '))
        if s.startswith('حل هذه المسألة بعدة مسارات '):
            k,arg=extract(s.removeprefix('حل هذه المسألة بعدة مسارات '))
            if k!=1:return 'المتاح تعبير حسابي فقط'
            return dict(methods=['bounded AST','precedence reduction'],verified=safe_calc(arg))
        if s=='نفذ عشر مهام بالتزامن' or s.startswith('نفذ عشر مهام بالتزامن |'):
            data=s.partition('|')[2].strip()
            return ten([v.strip() for v in data.split(';')] if data else [f'{j} * {j}' for j in range(1,11)])
        if s=='اعرض مقدار الوقت والذاكرة التي استخدمتها':
            return dict(recent=self.records[-5:],rss_high_water_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if s=='اعرض نتائج التطوير الأخير':
            return dict(saved_research=True,student=read(P/'gen-compact-48-2203/result.json')['scores'],learning=read(P/'local-2321/result.json')['arms']['active'])
        return None
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--mode',choices=['base','hybrid','independent'],default='base')
    args=parser.parse_args();bot=OmegaChat()
    print('AI REVOLUTION-X — COMPETITION EDITION 2026 · experimental, local only')
    print('Base = Qwen3-4B | Hybrid = Qwen3-4B + gated tools | Independent = Genesis, 8-position instructions only')
    print('اختبر قدراتك  ·  قارن نموذجك الحالي بالأساس | احسب 17 * 19  ·  نفذ عشر مهام بالتزامن')
    print('حل هذه المسألة بعدة مسارات 6 * 7  ·  اقرأ هذه النتائج وقارنها 6 * 7 | 41 42 44')
    print('تعلم مهارة رياضية جديدة  ·  اعرض مقدار الوقت والذاكرة التي استخدمتها  ·  اعرض نتائج التطوير الأخير')
    print('/ring start 3 add 2 double 2   ·   0..7   ·   +/− 1..3')
    print('/base  /hybrid  /independent  /clear  /quit  |  ابدأ 3 ثم زد 2')
    for line in sys.stdin:
        s=line.strip()
        if s=='/quit':break
        if s in ('/base','/hybrid','/independent','/clear'):
            if s!='/clear':args.mode=s[1:]
            bot.session.clear();print(args.mode);continue
        try:
            if not s:continue
            if len(s)>6000:raise ValueError('length')
            out=bot.command(s)
            if out is None:out=bot.once(s,args.mode,history=True)
            print(json.dumps(out,ensure_ascii=False,indent=2),flush=True)
        except (subprocess.SubprocessError,TimeoutError,ValueError,KeyError,ArithmeticError,SyntaxError,FileNotFoundError,RuntimeError) as e:
            print('تعذر تنفيذ الطلب ضمن الإمكانيات المحلية',type(e).__name__,flush=True)
if __name__=='__main__':main()
