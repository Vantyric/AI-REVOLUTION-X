"""Offline dataset construction. Only approved rows and clean project-authored examples."""
from rx_v16_common import *
from tokenizers import Tokenizer,models,pre_tokenizers,decoders,trainers
C=P/'corpus'
# English, Arabic, Iraqi QA. Generated locally, no owner transcripts.
facts=[
('water','الماء','freezes at zero degrees Celsius','يتجمد عند صفر درجة مئوية','يجمد عند الصفر المئوي'),
('a shadow','الظل','appears when something blocks the light','يظهر عندما يحجب جسم الضوء','يبين من شي يحجب الضوء'),
('a rainbow','قوس قزح','appears when light passes through water drops','يظهر حين يمر الضوء في قطرات الماء','يبين من يمر الضوء بقطرات المي'),
('a battery','البطارية','stores chemical energy','تخزن طاقة كيميائية','تخزن طاقة كيميائية'),
('the moon','القمر','reflects sunlight','يعكس ضوء الشمس','يعكس ضوء الشمس'),
('the sun','الشمس','provides light and heat','تمدنا بالضوء والحرارة','تنطينا ضوء وحرارة'),
('a mirror','المرآة','reflects light','تعكس الضوء','تعكس الضوء'),
('a compass','البوصلة','helps us find north','تساعدنا على تحديد الشمال','تساعدنا نعرف وين الشمال'),
('a map','الخريطة','shows where places are','توضح مواقع الأماكن','تبين وين الأماكن'),
('a thermometer','ميزان الحرارة','measures temperature','يقيس درجة الحرارة','يقيس شكد الحرارة'),
('a clock','الساعة','measures time','تقيس الوقت','تبين شكد الوقت'),
('a function','الدالة','takes inputs and can return a value','تستقبل مدخلات وقد تعيد قيمة','تاخذ مدخلات وممكن ترجع قيمة'),
('a loop','الحلقة البرمجية','repeats a block of instructions','تكرر مجموعة من التعليمات','تكرر نفس الأوامر'),
('a list','القائمة','keeps items in order','تحفظ العناصر بالترتيب','تحفظ الأشياء بالترتيب'),
('a variable','المتغير','gives a name to a value','يربط اسما بقيمة','يربط اسم بقيمة'),
('a test','الاختبار','checks whether a result matches an expectation','يفحص مطابقة النتيجة للتوقع','يتأكد إذا النتيجة مثل ما نتوقع'),
('a dictionary','القاموس','maps keys to values','يربط المفاتيح بالقيم','يربط كل مفتاح بقيمته'),
('a fraction','الكسر','can express part of a whole','قد يمثل جزءا من كل','ممكن يعبر عن جزء من شي'),
('a triangle','المثلث','has three sides','له ثلاثة أضلاع','عنده ثلاث أضلاع'),
('a square','المربع','has four equal sides','له أربعة أضلاع متساوية','عنده أربع أضلاع متساوية'),
('a telescope','التلسكوب','helps us see distant objects','يساعدنا على رؤية الأجسام البعيدة','يخلينا نشوف الأشياء البعيدة'),
('a scale','الميزان','helps us compare masses','يساعدنا على مقارنة الكتل','يساعدنا نقارن الكتل'),
('a planet','الكوكب','orbits a star in a solar system','يدور حول نجم في نظام شمسي','يدور حول نجم بالمجموعة الشمسية'),
('a calendar','التقويم','organizes days and months','ينظم الأيام والشهور','يرتب الأيام والأشهر')]
def qa(lang,q,a,kind,source='original'):
    return dict(lang=lang,q=q,a=str(a),family=kind,source=source)
def examples():
    for i,(e,a,u,v,w) in enumerate(facts):
        for lang,topic,phrase,frames in [
        ('en',e,u,['Explain {}.','What do you know about {}?','Tell me about {}.','Describe {} briefly.','In simple terms, what about {}?']),
        ('ar',a,v,['اشرح لي {}.','ماذا تعرف عن {}؟','حدثني عن {}.','صف {} باختصار.','ما الذي يميز {}؟']),
        ('iq',a,w,['احچيلي عن {}','شنو تعرف عن {}؟','فهمني شنو {}','ببساطة شنو {}؟','أكلك شنو سالفة {}؟'])]:
            answer=(topic[0].upper()+topic[1:] if lang=='en' else topic)+' '+phrase+'.'
            for k,f in enumerate(frames):
                split='concept' if i>=21 else ('valid' if k==4 else 'train')
                yield split,qa(lang,f.format(topic),answer,'science-'+str(i))
    for lang,sents in {
    'iq':['هلا|هلا بيك، شلون أگدر أساعدك؟','شلونك؟|زين، شخبارك إنت؟','شكرا|تدلل، بالخدمة.','وين أبدي؟|خل نحدد شنو تريد توصل له ونقسم الشغل لخطوات صغيرة.','ما فهمت|خل نجرب مثال أبسط. أي نقطة تريد أوضحها؟','أريد أتعلم|شنو الموضوع اللي تحب نبدي بيه؟','شكد الوقت؟|ما عندي وصول مباشر للساعة.','منو انت؟|آني نموذج لغوي تجريبي أشتغل على جهازك.','فسرلي|تگدر تحدد شنو تريد أفسر؟','ما أدري شسوي|گلي شنو المشكلة حتى نفكر بيها خطوة خطوة.'],
    'ar':['مرحبا|أهلا بك، كيف أساعدك؟','شكرا لك|على الرحب والسعة.','كيف أتعلم البرمجة؟|اختر مسألة صغيرة واكتب حلا ثم اختبره.','من أنت؟|أنا نموذج لغوي تجريبي يعمل محليا.','هل تستطيع الشرح؟|نعم، ما الموضوع الذي تود فهمه؟','لا أفهم|ما الجزء الذي يحتاج إلى توضيح؟','كيف أراجع دروسي؟|لخص الفكرة بكلماتك ثم جرب حل سؤال جديد.','ما اسمي؟|لم تذكر اسمك بعد.','أحتاج مساعدة|ما المشكلة التي تريد حلها؟','كم عمري؟|لا أملك معلومة كافية لتحديد عمرك.'],
    'en':['Hello|Hello, how can I help?','Thanks|You are welcome.','Who are you?|I am an experimental local language model.','How can I learn?|Try one small example and check your answer.','Can you explain?|What would you like me to explain?','How old am I?|There is not enough information to tell.','I need help|What is the problem?','How do I debug?|Reproduce the error, isolate the cause and test a fix.','I am stuck|Which step is unclear?','Good morning|Good morning. What would you like to work on?']}.items():
        for x in sents:
            q,a=x.split('|');yield 'train',qa(lang,q,a,'greeting')
    for i in range(96):
        e,a,name=['Ada','Jin','Ben','Lin'][i%4],['ريم','حسن','نور','سعد'][i%4],['رنا','علي','داليا','مهند'][i%4]
        t=['notebook','map','book','pencil','letter','key'][i//4%6]
        u=['دفتر','كتاب','قلم','مفتاح','صندوق','ظرف'][i//4%6]
        loc=['desk','chair','shelf','table'][i//24]
        place=['المكتب','الكرسي','الرف','الطاولة'][i//24]
        for l,q,b in [('en',f'{e} put a {t} on the {loc}. Where is the {t}?',f'On the {loc}.'),
          ('ar',f'وضع {a} ال{u} على {place}. أين ال{u}؟',f'على {place}.'),
          ('iq',f'{name} خلى ال{u} على {place}. وين صار ال{u}؟',f'على {place}.')]:
            yield ('valid' if i%11==0 else 'train'),qa(l,q,b,'place')
        if i%4==0:
            yield 'train',qa('en',f'Tell a short story with a {t} and a {loc}.',f'{e} found a {t} on the {loc}. A friend came back looking for it. {e} returned it and the friend smiled.','story')
            yield 'train',qa('ar',f'اكتب قصة قصيرة عن {u} و{place}.',f'كان هناك {u} على {place}. عاد صاحبه يبحث عنه. وجده في مكانه وعاد إلى بيته سعيدا.','story')
    for i in range(1,34):
        for j in range(1,10):
            for l,q,b,k in [
              ('en',f'What is {i} plus {j}?',i+j,'add'),('ar',f'كم يساوي {i} زائد {j}؟',i+j,'add'),
              ('iq',f'عندي {i} كتب وزدت {j}. شكد صار؟',i+j,'add'),
              ('en',f'Python output of {i} % {j}',i%j,'python'),
              ('ar',f'ما ناتج {i} ضرب {j}؟',i*j,'mult'),
              ('iq',f'ياهو الأكبر، {i} لو {j}؟',max(i,j),'compare')]:
                yield ('train' if i<30 else 'number'),qa(l,q,b,k)
        for l,q,b in [('en',f'Python expression to add {i} to x',f'x + {i}'),('ar',f'اكتب تعبير بايثون لضرب x في {i}',f'x * {i}')]:
            yield ('train' if i<30 else 'number'),qa(l,q,b,'write')
def prompt(q):return 'Q: '+q.strip()+'\nA:'
def render(r):return prompt(r['q'])+' '+r['a'] if r['q'] else r['a']
def build():
    bank=collections.defaultdict(list);sources=[];seen=set()
    def insert(k,r):
        h=render(r)
        if h not in seen:bank[k].append(r);seen.add(h)
    for k,r in examples():insert(k,r)
    for lang,ids,hold in [('ar',[0,1,3,7,10,11,13,17,18,19,20,21,22,25,28,30,31,32,34,36,39,45,48,56,66,71,75,78,79],{7,31,34,78}),
        ('simple',[0,1,2,4,10,11,12,13,14,15,16,20,22,23,24,25,27,33,35,36,42,43,44,47,48,49,51,53,54,55,56,57,59,60,62,65,67,71,73,75,76,78],{16,27,43,73})]:
        f=C/f'wiki-{lang}.json';arr=read(f)['rows'];info=[]
        for i in ids:
            r=arr[i]['row'];k='held-doc' if i in hold else 'train'
            info.append(dict(id=r['id'],url=r['url'],title=r['title'],split=k))
            text=r['text'][:4200]
            for s in re.split(r'[\r\n]+|(?<=[.!؟]) +',text):
                s=' '.join(s.split())
                if 40<=len(s)<=310 and not re.search(r'https?:|@|www\.|<|>|\|',s):
                    insert(k,qa(lang,'',s,'document',r['url']))
        sources.append(dict(name=f.name,sha256=sha(f),articles=info,license='CC BY-SA 3.0 (dataset card), preserve attribution and share-alike; research only here',
        author='Wikipedia contributors per linked article revision history',url=f'https://datasets-server.huggingface.co/rows?dataset=wikimedia%2Fwikipedia&config=20231101.{lang}&split=train&offset=0&length=80'))
    for k,rows in bank.items():save(C/(k+'.json'),rows)
    from tokenizers.pre_tokenizers import ByteLevel
    bpe=Tokenizer(models.BPE());bpe.pre_tokenizer=ByteLevel(add_prefix_space=False)
    bpe.decoder=decoders.ByteLevel()
    bpe.train_from_iterator((render(r) for r in bank['train']),trainer=trainers.BpeTrainer(vocab_size=768,min_frequency=3,initial_alphabet=ByteLevel.alphabet(),show_progress=False))
    assert not (C/'tok.json').exists();bpe.save(str(C/'tok.json'))
    checks=['صِفْ لي بَيْتًا.','ليش المي بارد؟ ٠١٢٣','𐍈 🌊 漢字 × 1.02','λ(x): x**2','á','A\n B\t#']
    for s in checks:
        for k in ['bpe','byte']:assert decode(encode(s,k),k)==s
    stats={k:{t:sum(len(encode(render(r),t))+2 for r in vals) for t in ('bpe','byte')}|dict(n=len(vals),sha256=sha(C/(k+'.json'))) for k,vals in bank.items()}
    save(C/'manifest.json',dict(sources=sources,stats=stats,tokenizer=sha(C/'tok.json'),roundtrips=len(checks)*2,
      cleaning='scripts/rx_v16_data.py build, first 4200 chars, sentence filter, dedup before split export. No private conversation. Local use only.',
      primary='Fresh authored synthetic questions, microstories and code created for project research. No independent dialect review or third-party redistribution grant assumed.'))
    print(stats)
_tok=None
def tokenizer():
    global _tok
    if _tok is None:_tok=Tokenizer.from_file(str(C/'tok.json'))
    return _tok
def encode(s,t='bpe'):
    return list(s.encode()) if t=='byte' else tokenizer().encode(s).ids
def decode(ids,t='bpe'):
    return bytes(ids).decode(errors='replace') if t=='byte' else tokenizer().decode(ids)
if __name__=='__main__':build()
