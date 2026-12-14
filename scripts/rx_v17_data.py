"""ASCENSION. Source splits precede fitting. No owner text and no sealed data."""
from rx_v17_common import *
from tokenizers import Tokenizer,models,pre_tokenizers,decoders,trainers
import unicodedata
V=Path('runtime/v16')
C=P/'corpus'
def norm(s):return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',s).casefold()))
def stamp(s):return hashlib.sha256(s.encode()).hexdigest()
def teach():
    rng=random.Random(712)
    for i in range(540):
        a,b,c=rng.sample(range(2,32),3);name=rng.choice('سلام علي قمر ليان زيد سارة نور'.split())
        kind=i%3
        def r(l,f,q,t):return dict(lang=l,family=f,q=q,a=str(t))
        yield r('en','change',f'{name} moves {a} units right, then {b} left. Give the signed change.',a-b)
        yield r('ar','change',f'مع {name} عدد من الكتب، أضاف {a} وأخذ منه صديق {b}. ما التغير الصافي؟',a-b)
        yield r('iq','change',f'{name} چان عنده {a}، أخذ {b} بعدين نطى {c}. شكد بقى وياه؟',a+b-c)
        yield r('en','python',f'In Python, give the result of ({a} + {b}) % {c}.',(a+b)%c)
        yield r('iq','parity',f'هالعدد {a*100+b} زوجي لو فردي؟','زوجي'if b%2==0 else 'فردي')
        yield r('ar','logic',f'هل كل عدد أكبر من {max(a,b)} أكبر من {min(a,b)}؟' if i%2 else f'هل كل عدد أكبر من {min(a,b)} أكبر من {max(a,b)}؟','نعم'if i%2 else 'لا')
        yield r('en','induction',f'A rule gives {a} → {a+c} and {b} → {b+c}. Add the same amount to {a+b}.',a+b+c)
        yield r('iq','uncertain',f'گالوا السعر {a} وصاحبي يكول {b}. منو الصحيح؟',rng.choice(['ما ينحسم من هالمعلومات.','أحتاج مصدر أوضح حتى أتأكد.','أكو اختلاف بالسعر، خل نشوف الفاتورة.']))
        yield r('ar','verify',f'تحقق من {a} + {b} = {a+b+i%2}. أجب بكلمة.','خطأ' if i%2 else 'صحيح')
        yield r('en','prior',f'User: I picked locker {a}. Assistant: Understood. User: I changed to {b}. Which locker is mine?',b)
        yield r('iq','prior',f'آني اخترت رقم {b}. تمام، بس غيرت رأيي وأخذت {c}. تتذكر رقمي الأخير؟',c)
    topics=[
    ('الثلج','تذوب قطع الثلج عندما تكتسب حرارة','تتحول إلى ماء سائل','تبرد العصير بامتصاص الحرارة'),
    ('الغيمة','تتكون الغيوم من قطرات ماء أو بلورات جليد','قد تهطل منها الأمطار','تتجمع القطرات في الهواء'),
    ('النخلة','تتحمل النخلة الحر','تعطي التمر','تحتاج جذورها إلى الماء'),
    ('النهر','يتحرك الماء في مجرى النهر نحو المناطق المنخفضة','يساعد في سقي الحقول','يتغير منسوبه مع المواسم'),
    ('الكتاب','يجمع الكتاب معلومات في صفحات','يساعد القارئ على التعلم','يمكن الرجوع إلى فهرسه للبحث'),
    ('الجسر','يربط الجسر بين ضفتين','يسهل العبور','يختصر مسافة الطريق')]
    for i in range(90):
        topic,u,v,w=topics[i%6]
        loc=['في المدرسة','في رحلة','في الدرس','في المكتبة','مع صديقي'][i//6%5]
        yield r('ar','explain',f'{loc} سألت عن {topic}. اشرح بجملتين.',rng.choice([u+'، و'+v+'.',u+'. '+w+'.',v+'، و'+w+'.']))
        name=rng.choice(['آية','عباس','نورا','عمر','بتول'])
        place=rng.choice(['بالمكتبة','بالحديقة','بالسوق','بالموقف'])
        item=rng.choice(['دفتر','قلم','كتاب','مفتاح'])
        yield r('iq','story',f'سالفة قصيرة عن {name} و{item} {place}.',f'مرّة {name} جان {place}. لگه {item} وسأل بصوت عالي لمن هذا. إجه صاحبه وشكره ورجع فرحان.')
        yield r('ar','summary',f'لخّص بجملة. ذهب {name} إلى المكتبة ليقرأ عن {topic}. دوّن فكرة ثم شرحها لزملائه.',f'شارك {name} زملاءه ما تعلّمه عن {topic}.')
        yield r('en','story',f'Finish a story about a missing {i%13+1}-page notebook in a park.',rng.choice(['A child found it under a bench.','It was in the bag all along.','A friend brought it back the next day.']))
def render(r):return 'Q: '+r['q']+'\nA: '+r['a']
def build():
    old=read(V/'corpus/manifest.json')
    known={r['url'] for d in old['sources'] for r in d['articles']}
    seen=set();docs=[];src=[];drop=collections.Counter()
    for f in sorted((P/'raw').glob('*.json')):
        l,o=f.stem.split('-');lang='en' if l=='simple' else 'ar'
        source=f'https://datasets-server.huggingface.co/rows?dataset=wikimedia%2Fwikipedia&config=20231101.{l}&split=train&offset={o}&length=90'
        src.append(dict(file=str(f),sha256=sha(f),url=source))
        for it in read(f)['rows']:
            a=it['row'];title=a['title'];url=a['url']
            if url in known or re.search(r'\d{3,}|war\b|army|weapon|bomb|drug|battle|حرب|سلاح|معركة|جيش|عسكري',title,re.I):
                drop['topic_or_old']+=1;continue
            known.add(url);key=stamp(norm(title))
            split=['held','dev'][(int(key[:8],16)%12)==1] if int(key[:8],16)%12<2 else 'train'
            s=re.split(r'\n(?:References|Other websites|Related pages|المصادر|مراجع|وصلات خارجية|انظر أيضا)\s*\n',a['text'])[0]
            chunks=[]
            for part in re.split(r'\n+|(?<=[.!؟?])\s+',s[:18000]):
                t=' '.join(part.split());h=stamp(norm(t))
                if not 38<=len(t)<=560 or re.search(r'https?://|www\.|@|[<>{}|]|weapon|bomb|سلاح|متفجر|صاروخ|ذخيرة',t,re.I):
                    drop['filter']+=1;continue
                if h in seen:drop['duplicate']+=1;continue
                seen.add(h);chunks.append(t)
                if sum(map(len,chunks))>=5400:break
            if not chunks:continue
            text=' '.join(chunks)
            docs.append(dict(id=l+str(a['id']),lang=lang,title=title,url=url,part=split,text=text,hash=stamp(text)))
    q={norm(v['q']):v for v in teach()}
    training=list(q.values())
    save(C/'teach.json',training)
    for k in ['train','held','dev']:save(C/(k+'.json'),[d for d in docs if d['part']==k])
    sizes={};stats={};train=[d['text']for d in docs if d['part']=='train']+[render(r)for r in training]
    for size in [768,2048,4096]:
        if size==768:tok=Tokenizer.from_file(str(V/'corpus/tok.json'))
        else:
            tok=Tokenizer(models.BPE());tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False);tok.decoder=decoders.ByteLevel()
            tok.train_from_iterator(train,trainer=trainers.BpeTrainer(vocab_size=size,initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),min_frequency=2,show_progress=False))
            tok.save(str(C/f'tok{size}.json'))
        stats[size]={}
        for k in ['train','dev','held','teach']:
            a=training if k=='teach'else [d for d in docs if d['part']==k]
            for lang in sorted(set(r['lang']for r in a)):
                texts=[render(r)if k=='teach'else r['text']for r in a if r['lang']==lang]
                codes=tok.encode_batch(texts)
                assert all(tok.decode(z.ids)==s for s,z in zip(texts,codes))
                stats[size][k+'-'+lang]=[len(texts),sum(len(t.encode())for t in texts),sum(len(z.ids)for z in codes)]
        for name,ss in [('digits',[str(37831*i)for i in range(100)]),('code',[r['q']for r in training if r['family']=='python'])]:
            stats[size][name]=[len(ss),sum(len(s.encode())for s in ss),sum(len(t.ids)for t in tok.encode_batch(ss))]
        sizes[size]=tok.get_vocab_size()
    def words(d):return norm(d['text']).split()
    def grams(w):return {hash(tuple(w[i:i+8]))for i in range(len(w)-7)}
    earlier=set();topics=set()
    for d in docs:
        if d['part']=='train':earlier.update(grams(words(d)));topics.add(norm(d['title']))
    overlap=[]
    for d in docs:
        if d['part']=='held':
            z=grams(words(d));overlap.append([len(z&earlier),len(z),int(norm(d['title'])in topics)])
    info=dict(data=stats,sources=src,sizes=sizes,articles=[{k:v for k,v in a.items()if k!='text'}for a in docs],drop=drop,
         overlap=overlap,answers=len(set(a['a'] for a in training)),families=collections.Counter(a['family']for a in training),
         license='Wikipedia contributors, via Wikimedia 20231101 ar and simple. CC BY-SA 3.0 and GFDL per dataset card. Article histories via linked pages. Filtered, segmented, deduplicated. No redistribution clearance for weights, quotations or individual third-party material. Authored QA is local research material. No user text.',
         checksums={f.name:sha(f)for f in sorted(C.glob('*.json'))})
    save(C/'manifest.json',info);print(stats[768],len(docs),dict(drop))
if __name__=='__main__':build()
