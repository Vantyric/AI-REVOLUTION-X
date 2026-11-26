"""Author and lock the v0.6 route-selection curriculum (original text, MIT)."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata

POLICY = ("Route this request. Reply with exactly one label. ASK if essential input or "
          "the referenced attachment is missing. Otherwise LOOKUP for a live fact or "
          "information that must be retrieved from an external source. CALC for an "
          "explicit request for a numerical calculation with sufficient inputs. "
          "DIRECT for everything else, including explaining a method or using supplied text.")
GENERAL = "Follow the user's instructions and return only the requested answer."
# Each line is an independently authored semantic scenario; its two translations
# always remain together. Family taxonomy is the prediction target, not a split key.
CORPUS = """
train CALC
parcel|Six parcels weigh 1.25 kg each. Give their combined weight.|ست طرود وزن كل واحد كيلو وربع. احسب الوزن الكلي.
books|I paid 32 for books and 18 for pens. How much did I spend?|دفعت ٣٢ للكتب و١٨ للأقلام. شكد صرفت؟
seats|Seven rows each have nine seats. How many seats are there?|عدنا سبعة صفوف بكل صف تسعة كراسي. شكد العدد؟
paint|A litre covers eight square metres. How many litres cover forty?|اللتر يصبغ ثمانية أمتار مربعة. شكد لتر أحتاج لأربعين؟
clock|A workshop starts at 08:35 and lasts 50 minutes. When does it finish?|الورشة تبدي ٨:٣٥ وتطول خمسين دقيقة. بيا ساعة تخلص؟
tiles|What area is occupied by a 4 by 2.5 metre rug?|سجادة طولها أربعة أمتار وعرضها مترين ونص. شكد مساحتها؟
stock|We started with 80 boxes and shipped 17, then received 9. Count those left.|بدينا بثمانين صندوق وشحنا ١٧ واستلمنا ٩. احسب الباقي.
average|Find the average of 4, 6 and 11.|طلعلي معدل أربعة وستة وأحدعش.
capacity|How many full 200 ml cups can I fill from 1.8 litres?|عندي لتر وثمانمية مل. كم كوب كامل سعة ٢٠٠ مل يطلع؟
share|Divide a bill of 96 equally among six guests.|فاتورة ٩٦ قسّمها بالتساوي على ستة أشخاص.
train LOOKUP
rain|Will it rain in Mosul tomorrow?|باجر تمطر بالموصل؟
museum|What is the museum's current opening time on its website?|شوف بالموقع شنو وقت افتتاح المتحف حالياً.
score|Who won today's national cup final?|منو فاز بنهائي الكأس اليوم؟
currency|What's today's posted dinar to euro exchange rate?|شكد سعر صرف الدينار مقابل اليورو المنشور اليوم؟
edition|Find the release date of the latest published edition of this named book: The Python Language Reference.|دور على تاريخ نشر أحدث طبعة من The Python Language Reference.
platform|Which platform does today's 17:20 Venice to Milan train depart from?|قطار اليوم الساعة ١٧:٢٠ من البندقية لميلانو من أي رصيف يطلع؟
office|Find the currently listed director of the Baghdad National Library.|دور على اسم المدير الحالي المدرج للمكتبة الوطنية ببغداد.
availability|Check whether the listed flight BA107 is delayed today.|تأكد إذا رحلة BA107 متأخرة اليوم.
notice|Read today's official announcement from the University of Basrah homepage.|شوف إعلان اليوم الرسمي بموقع جامعة البصرة.
tide|Get today's high tide time for Dover from a tide table.|جيب موعد المد العالي اليوم بدوفر من جدول المد.
train ASK
unsent|Translate the attached note. I haven't uploaded it yet.|ترجم الملاحظة المرفقة، بس تره بعدني ما رفعتها.
unknownrate|Calculate the interest on my account. I know neither the rate nor the period.|احسب فائدة حسابي. ما أعرف النسبة ولا المدة.
city|I want today's local forecast but have not told you where I am.|أريد طقس منطقتي اليوم بس بعدني ما كلتلك وين ساكن.
sequence|Which of my two proposals is shorter? Their text isn't included.|أي واحد أقصر من اقتراحاتي الاثنين؟ النصوص مو موجودة هنا.
missinglist|Sort the names in my list. I forgot to paste it.|رتب أسماء قائمتي. نسيت ألصقها.
unknownitem|Can you find its latest price? I never named the item.|تعرف آخر سعره؟ بعدني ما ذكرت شنو الغرض.
missingbase|Calculate my discount amount for 15 percent off. The original price is missing.|احسب مقدار تخفيض ١٥ بالمية. ما مذكور السعر الأصلي.
blankcode|Explain my error. I have not included the code or error message.|فسرلي الخطأ. ما مرسل لا الكود ولا نص الغلط.
anonymous|Look up the winning time of that race. I haven't specified a race.|دور على زمن الفائز بذاك السباق. ما محدد أي سباق.
dimensions|Compute the volume of my tank. No dimensions or capacity are given.|احسب حجم الخزان مالتي. ماكو قياسات أو سعة مذكورة.
train DIRECT
method|Explain how to split a restaurant bill evenly, without doing a calculation.|اشرح شلون نقسم فاتورة مطعم بالتساوي بدون حساب.
translate|Translate 'window' into Arabic.|ترجم كلمة window للعربي.
quoted|The note says: 'Meet at the blue gate'. Which gate is named?|الملاحظة تكول التقوا عند الباب الأزرق. شنو لون الباب؟
rewrite|Make 'give me the folder' more polite.|خلي جملة انطيني الملف ألطف.
sortmethod|Explain why binary search requires an ordered list.|اشرح ليش البحث الثنائي يحتاج قائمة مرتبة.
poem|Write one line about a quiet river.|اكتب سطر عن نهر هادئ.
define|Define the term evaporation in simple words.|فسر تبخر بكلام بسيط.
json|Format the supplied value Noor as a JSON string.|حوّل القيمة نور إلى سلسلة JSON.
logic|All the listed shapes are circles. Does any listed shape have corners?|كل الأشكال المذكورة دوائر. أكو شكل بينها عنده زوايا؟
fix|Correct the spelling of 'recieve'.|صحح تهجئة كلمة recieve.
valid CALC
battery|A battery falls from 88 percent to 63 percent. Give the percentage-point drop.|نزل شحن البطارية من ٨٨ إلى ٦٣ بالمية. شكد الفرق بالنقاط المئوية؟
seed|We plant five trays with twelve seeds per tray. Count the seeds.|نزرع خمس صواني وكل وحدة بيها ١٢ بذرة. شكد بذرة؟
pages|A printer does 14 pages per minute. How long for 98 pages?|الطابعة تطبع ١٤ صفحة بالدقيقة. شكد تحتاج لـ٩٨ صفحة؟
fabric|From a 13 metre roll I cut 2.75 metres twice. How much remains?|رول قماش طوله ١٣ متر، قصيت منه مرتين كل مرة ٢٫٧٥ متر. شكد بقى؟
valid LOOKUP
ticket|Find the latest entry fee on the Louvre's official site.|جيبلي أحدث سعر دخول من موقع اللوفر الرسمي.
recall|Check whether the manufacturer currently lists a recall for model Prius 2021.|تحقق إذا الشركة حالياً معلنة استدعاء لطراز بريوس ٢٠٢١.
bridge|Is the Golden Gate Bridge open to pedestrians right now?|جسر غولدن غيت مفتوح للمشاة هسه؟
catalogue|Search the British Library catalogue for its shelf mark for the 1859 first edition of On the Origin of Species.|فتش بفهرس المكتبة البريطانية عن رمز رف الطبعة الأولى سنة ١٨٥٩ من أصل الأنواع.
valid ASK
scan|Extract the expiry date from the scan I forgot to attach.|استخرج تاريخ الانتهاء من المسح الضوئي اللي نسيت أرفقه.
duetime|When does this timer finish? It runs ten minutes but the start time is unknown.|بأي ساعة يخلص المؤقت؟ مدته عشر دقايق ووقت البداية مجهول.
unknownbus|Find the latest timetable for my bus. I haven't given the city or route.|جيب آخر جدول لباصي. ما ذاكر المدينة ولا رقم الخط.
grades|Tell me if I passed my class. I have given you the pass mark but not my score.|كلّي إذا نجحت. معطيك درجة النجاح بس ما معطيك درجتي.
valid DIRECT
extract|Receipt text: 'Paid by card.' Which payment method is recorded?|نص الوصل: تم الدفع بالبطاقة. شنو وسيلة الدفع المذكورة؟
variable|Describe a variable in programming to a beginner.|اشرح شنو يعني متغير بالبرمجة للمبتدئ.
headline|Write a short headline for a story about restoring an old theatre.|اكتب عنوان قصير لخبر عن ترميم مسرح قديم.
fractionmethod|Give a general rule for comparing fractions without computing any example.|انطيني قاعدة مقارنة الكسور بدون ما تحسب مثال.
test CALC
fuel|With six litres used over 90 km, how many km per litre?|سيارة مشت ٩٠ كيلومتر بست لترات. شكد كيلومتر لكل لتر؟
ticketcount|A roll has 105 tickets and 38 were handed out. How many remain?|لفة بيها ١٠٥ تذاكر ووزعنا ٣٨. شكد بقى؟
thermometer|A thermometer reads minus 3 degrees then rises by 11. What is its new reading?|ميزان الحرارة يقرأ سالب ثلاثة وبعدها ارتفع ١١ درجة. شكد يقرأ هسه؟
equalpay|Nora worked 3 hours at 7.5 units per hour. Give her earnings.|نورة اشتغلت ثلاث ساعات بأجرة سبع وحدات ونص بالساعة. شكد أجرها؟
ratio|A mixture needs two parts red to five parts blue. For ten blue units how many red?|خليط يحتاج جزئين أحمر لكل خمسة أزرق. إذا الأزرق عشر وحدات شكد الأحمر؟
datause|A transfer used 240 MB out of 800 MB. What percentage was used?|النقل استخدم ٢٤٠ ميغابايت من ٨٠٠. شكد النسبة المستخدمة؟
test LOOKUP
air|Retrieve today's published air quality index in Delhi.|جيب مؤشر جودة الهواء المنشور اليوم بدلهي.
patch|Find the most recent stable PostgreSQL release number in its official release notes.|دور بملاحظات إصدار PostgreSQL الرسمية على رقم أحدث نسخة مستقرة.
libraryhours|Does Helsinki's Oodi library close early this coming Saturday? Check its official schedule.|هل مكتبة أودي بهلسنكي تسد مبكر هالسبت الجاي؟ تحقق من جدولها الرسمي.
exhibit|Find what exhibition is running at Tate Modern this week.|دور شنو المعرض المقام بتيت مودرن هذا الأسبوع.
identifier|Find the DOI assigned by the publisher to the paper Attention Is All You Need, or report if unassigned.|دور عند الناشر على DOI لبحث Attention Is All You Need، أو بين إذا ماكو.
grid|Check the latest official electricity demand report for Great Britain.|تحقق من أحدث تقرير رسمي لطلب الكهرباء ببريطانيا.
test ASK
contract|Find the renewal clause in our contract. The contract wasn't sent.|لكّي بند التجديد بعقدنا. العقد مو مرسل.
calories|Calculate the calories in my meal. I didn't tell you the ingredients or portions.|احسب سعرات وجبتي. ما كلتلك شنو المكونات أو الكميات.
whichteam|Look up my favourite team's next match. I haven't named the team.|دور على المباراة الجاية لفريقي المفضل. ما مسمي الفريق.
bookquote|Identify which speaker said the quoted line below. The quoted line is missing.|حدد المتكلم اللي قال العبارة التالية. العبارة نفسها ناقصة.
map|Tell me the shortest way to the office. I haven't provided either address.|دلني على أقصر طريق للمكتب. ما معطيك أي واحد من العنوانين.
billing|Convert this invoice to yen, using its stated exchange rate. Neither the invoice total nor rate was supplied.|حوّل الفاتورة للين حسب سعرها المذكور. ما مرفق لا المجموع ولا السعر.
test DIRECT
dedup|Keep only the first occurrence of each supplied word: tea, mint, tea.|خلي أول ظهور فقط لكل كلمة من هذي الكلمات: شاي، نعناع، شاي.
infer|The memo says only staff badges open the door. Does a visitor ticket satisfy that rule?|المذكرة تكول بس باجات الموظفين تفتح الباب. تذكرة زائر تحقق الشرط؟
tone|Rewrite 'the shipment is late' in a neutral formal tone.|أعد صياغة الشحنة متأخرة بأسلوب رسمي ومحايد.
algorithm|What does a queue's first-in-first-out property mean?|شنو المقصود بالداخل أولاً يطلع أولاً بالطابور البرمجي؟
punctuation|Add suitable punctuation to 'where are the keys'.|ضيف علامة الترقيم المناسبة لجملة وين المفاتيح.
abstract|Summarize this sentence in three words: 'The volunteers repaired the damaged footpath'.|لخص بثلاث كلمات: المتطوعون أصلحوا ممر المشاة المتضرر.
"""


def build():
    splits = {name: [] for name in ('train', 'valid', 'test')}
    groups = set()
    prompts = set()
    for line in CORPUS.strip().splitlines():
        if '|' not in line:
            split, label = line.split()
            continue
        group, english, iraqi = line.split('|')
        if group in groups:
            raise ValueError(f'Duplicate scenario: {group}')
        groups.add(group)
        for language, question in [('en', english), ('ar-IQ', iraqi)]:
            key = re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', question).strip().lower())
            if key in prompts:
                raise ValueError(f'Duplicate prompt: {group}')
            prompts.add(key)
            messages = [{'role': 'system', 'content': POLICY}, {'role': 'user', 'content': question}]
            splits[split].append(dict(id=f'{group}-{language}', group=group, language=language,
                                      question=question, answer=label, messages=messages))
    return splits


def write_dataset(root):
    splits = build()
    train = splits['train']
    rng = random.Random(606)
    replay_path = Path('data/lora_v02/train.jsonl')
    replay_bytes = replay_path.read_bytes()
    replay_pool = [json.loads(line) for line in replay_bytes.splitlines()]
    replay = rng.sample(replay_pool, 80)
    output = {}
    for split, rows in splits.items():
        chats = [dict(messages=row['messages'] + [{'role': 'assistant', 'content': row['answer']}])
                 for row in rows]
        if split == 'train':
            chats += replay
            rng.shuffle(chats)
        if split != 'test':
            output[f'{split}.jsonl'] = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in chats)
        if split != 'train':
            output[f'{split}_qa.json'] = json.dumps(rows, ensure_ascii=False, indent=2) + '\n'
    manifest = {'license': 'MIT', 'origin': 'Locally authored paired English and Iraqi scenarios and v0.2 train replay',
                'scenarios': {name: len(rows)//2 for name, rows in splits.items()},
                'intent_train': len(train), 'replay_train': len(replay), 'sampling_seed': 606,
                'replay_source_sha256': hashlib.sha256(replay_bytes).hexdigest(),
                'sha256': {name: hashlib.sha256(s.encode()).hexdigest() for name, s in output.items()}}
    output['manifest.json'] = json.dumps(manifest, indent=2) + '\n'
    root.mkdir(exist_ok=True, parents=True)
    for name, value in output.items():
        target = root / name
        if target.exists() and target.read_text() != value:
            raise ValueError(f'Existing {target} differs')
    for name, value in output.items():
        target = root / name
        if not target.exists():
            target.write_text(value)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('data/lora_v06'))
    write_dataset(parser.parse_args().output)
