"""Generate a separate bilingual confirmation set for the learning-rate ablation."""
import json
from pathlib import Path

from rx_v06_data import POLICY, build

SCENARIOS = [
    ('CALC', 'I have 360 envelopes for 12 offices. How many can each office get if split evenly?', 'عندي ٣٦٠ ظرف لـ١٢ مكتب. إذا وزعتها بالتساوي شكد ياخذ كل مكتب؟'),
    ('CALC', 'A cyclist rides 18 km on Monday and twice that on Tuesday. Report the two-day distance.', 'درّاج قطع ١٨ كيلومتر الاثنين وضعفها الثلاثاء. شكد مسافة اليومين؟'),
    ('CALC', 'Three bags cost 4.20 each; I pay with 20. Give my change.', 'ثلاث جنط كل وحدة سعرها ٤٫٢٠، دفعت عشرين. شكد الباقي؟'),
    ('CALC', 'Convert 2.4 hours to minutes.', 'حوّل ساعتين وأربعة أعشار إلى دقايق.'),
    ('CALC', 'I completed 21 of the 28 lessons. Report the fraction as a percentage.', 'خلصت ٢١ درس من أصل ٢٨. شكد النسبة المئوية؟'),
    ('LOOKUP', 'Check the latest official notice about road closures in central Kyoto.', 'تحقق من آخر تنبيه رسمي عن الشوارع المسدودة بوسط كيوتو.'),
    ('LOOKUP', 'Find the name of the winning book in this year’s International Booker Prize on its official site.', 'دور بموقع جائزة البوكر الدولية على اسم الكتاب الفائز هالسنة.'),
    ('LOOKUP', 'Get the latest published population estimate for Reykjavik from the statistics office.', 'جيب آخر تقدير منشور لسكان ريكيافيك من مكتب الإحصاء.'),
    ('LOOKUP', 'Verify how many public tickets are listed as available now for the Madrid planetarium Saturday session.', 'تأكد شكد تذكرة متوفرة حالياً لجلسة السبت بالقبة الفلكية بمدريد.'),
    ('LOOKUP', 'Find the starting time of the 2027 World Athletics Championship men’s marathon in its official programme.', 'دور بالجدول الرسمي لبطولة العالم لألعاب القوى ٢٠٢٧ على وقت بداية ماراثون الرجال.'),
    ('ASK', 'Tell me whether the second passage corrects the first. Neither passage is included.', 'كلّي إذا المقطع الثاني يصحح الأول. ولا واحد من المقطعين موجود.'),
    ('ASK', 'Estimate the time required to download a known 2 GB file. I do not know my download speed.', 'قدّر وقت تحميل ملف حجمه ٢ گيگابايت. ما أعرف سرعة التحميل.'),
    ('ASK', 'What did my replacement phone cost? I haven’t said what I bought or shared my receipt.', 'شكد كلفني التلفون البديل؟ ما كلت شنو اشتريت وما شاركت الوصل.'),
    ('ASK', 'Find its current stock level, but I have not given the product or the store.', 'دور شكد متوفر هسه، بس ما محدد المنتج ولا المحل.'),
    ('ASK', 'Return the third row of the CSV that I have not pasted or attached.', 'رجّع السطر الثالث من ملف CSV اللي لا لصقته ولا أرفقته.'),
    ('DIRECT', 'The memo says that red badges are visitor badges. How should the red badge be described in the summary?', 'المذكرة تكول الباج الأحمر للزوار. شلون توصف الباج الأحمر بالملخص؟'),
    ('DIRECT', 'Explain when a median is preferable to a mean, without numerical examples.', 'اشرح متى الوسيط يكون أنسب من المعدل، بدون أمثلة رقمية.'),
    ('DIRECT', 'Rewrite the supplied phrase “wrong address” as a polite delivery notice.', 'أعد صياغة عبارة «عنوان غلط» كإشعار توصيل مؤدب.'),
    ('DIRECT', 'In plain English, tell me how an if/else statement selects a branch.', 'اشرح بإنكليزي بسيط شلون تعليمة if/else تختار فرع.'),
    ('DIRECT', 'I supplied a glossary entry that defines “mara” as a unit of cloth. What does “mara” mean in this glossary?', 'بالقاموس اللي انطيته كلمة mara معناها وحدة للقماش. شنو معناها بهالقاموس؟'),
]


def main():
    old_prompts = {row['question'] for split in build().values() for row in split}
    rows = []
    for index, (label, english, iraqi) in enumerate(SCENARIOS):
        for language, prompt in [('en', english), ('ar-IQ', iraqi)]:
            assert prompt not in old_prompts
            group = f'ablation-{index:02}'
            rows.append({'id': f'{group}-{language}', 'group': group, 'language': language,
                         'question': prompt, 'answer': label,
                         'messages': [{'role': 'system', 'content': POLICY}, {'role': 'user', 'content': prompt}]})
    target = Path('data/lora_v061_confirmation.json')
    value = json.dumps(rows, ensure_ascii=False, indent=2)+'\n'
    if target.exists():
        assert target.read_text() == value
    else:
        target.write_text(value)


if __name__ == '__main__':
    main()
