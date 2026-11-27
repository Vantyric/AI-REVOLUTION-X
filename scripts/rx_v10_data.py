"""Deterministic, original v1.0 development and supervised training tasks."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random

from revolution_x.data_factory import normalized
from revolution_x.research import file_sha256, read_jsonl, write_json
from rx_v09_public_code import score

SEED = 1010
ROOT = Path("runtime/v10")
DOMAINS = ("debug", "trace", "math", "logic", "iraqi", "instructions")
SPLITS = {"train": 48, "validation": 4, "development": 12, "confirmation": 24, "final_locked": 24}
DIALECT = (
    ("من عيوني", "يوافق على الطلب", "يشكو من ألم في عينيه"),
    ("الك شغل وياي؟", "يسأل إن كان يحتاج منه شيئاً", "يسأل عن عقد توظيف"),
    ("لا تردني", "يرجو ألا يُرفض طلبه", "يطلب ألا يتلقى رداً مكتوباً"),
    ("بعد روحي", "يعبّر عن المودة", "يحدّد موعداً لاحقاً"),
    ("زعلتك عليه؟", "يسأل إن كان قد أغضبه بشأن الأمر", "يسأل إن كان الشيء ملكاً له"),
    ("أخذ بخاطره", "شعر بالاستياء", "أخذ منه شيئاً مادياً"),
    ("طوّل بالك", "يطلب الصبر", "يطلب زيادة الطول"),
    ("مشيها هالمرة", "يطلب التجاوز عن المشكلة استثناءً", "يطلب المشي مرة أخرى"),
    ("ماكو داعي", "يقول إن الأمر غير ضروري", "يخبر أن الدعوة لم تُرسل"),
    ("يالله بالستر", "يدعو للسلامة", "يعلن بدء تمرين رياضي"),
    ("حطها براسك", "يطلب أن يتذكر الأمر", "يطلب وضع شيء فوق الرأس فعلاً"),
    ("ما ينوخذ بحچيه", "ينصح بألا يُعتمد على كلامه", "يقول إنه لا يستطيع الكلام"),
)
SCENES = ("في ورشة صيانة", "في مكتبة الحي", "في اجتماع فريق", "في رحلة مدرسية",
          "في سوق شعبي", "في مخزن صغير", "في محطة نقل", "بعد مباراة",
          "في معرض كتب", "في مزرعة", "في مختبر مدرسي", "في مكتب بريد",
          "في مطبخ جماعي", "في مركز تدريب", "في مخبز", "في مقهى")

def case(split, domain, family, index, prompt, answer, scorer="number", **extra):
    return {"id": f"v10-{split}-{domain}-{index}", "domain": domain,
            "group": f"{domain}-{family}", "question": prompt, "answer": answer,
            "scorer": scorer, "messages": [{"role": "system", "content": "Follow the requested output format."},
                                             {"role": "user", "content": prompt}], **extra}

def make(split, n, split_index):
    rng = random.Random(SEED + split_index)
    for i in range(n):
        family = i % 4
        boundary = 10 + split_index * 77 + i
        a, b, c = rng.sample(range(2, 35), 3)
        # A deliberate boundary or comparison error, with unseen numeric thresholds.
        bug, fixed, description, oracle = (
            (">=", ">", "strictly above", lambda x: x > boundary),
            ("<=", "<", "strictly below", lambda x: x < boundary),
            ("!=", "==", "equal to", lambda x: x == boundary),
            ("==", "!=", "different from", lambda x: x != boundary),
        )[family]
        broken = f"def tally(xs):\n    return sum(x for x in xs if x {bug} {boundary})"
        solution = broken.replace(f" {bug} ", f" {fixed} ")
        inputs = [[], [boundary], [boundary - 1, boundary, boundary + 1], [boundary, boundary, -1]]
        tests = [f"assert tally({xs!r}) == {sum(x for x in xs if oracle(x))}" for xs in inputs]
        yield case(split, "debug", family, i,
            f"Fix the predicate bug below. Return only a complete Python function tally. "
            f"It sums entries {description} {boundary}. Keep duplicates.\n{broken}",
            "tally", "code", solution=solution, broken=broken, tests=tests)

        values = [a, -b, c, -a, b, -c]
        rng.shuffle(values)
        variants = (
            ("sum(x for j, x in enumerate(xs) if j % 2 == 1 and x < 0)", sum(x for j, x in enumerate(values) if j % 2 == 1 and x < 0)),
            ("sum(x * x for x in xs[1:-1] if x > 0)", sum(x * x for x in values[1:-1] if x > 0)),
            ("sum(sorted(set(xs))[-3:]) - min(xs)", sum(sorted(set(values))[-3:]) - min(values)),
            ("sum(j * x for j, x in enumerate(xs[::-1]) if x < 0)", sum(j * x for j, x in enumerate(values[::-1]) if x < 0)),
        )
        expr, result = variants[family]
        yield case(split, "trace", family, i,
            f"اكتب العدد الناتج فقط.\nxs = {values}\nprint({expr})", str(result))

        # Different affine transformations, with an independently reversible relation.
        if family == 0:
            prompt = f"بعد إضافة {b} إلى عدد وضرب الناتج في {c} حصلنا على {(a+b)*c}. ما العدد؟"
            result = (a + b) * c // c - b
        elif family == 1:
            prompt = f"اشترى متجر {c} علب بسعر {a} للعلبة وحصل على حسم إجمالي {b}. ما الكلفة؟"
            result = sum([a] * c) - b
        elif family == 2:
            prompt = f"مجموع ثلاثة أعداد صحيحة متتالية هو {3*(a+boundary)}. ما أصغرها؟"
            result = (3 * (a + boundary) - 3) // 3
        else:
            prompt = f"بعد توزيع {c} قطع لكل واحد من {a} أشخاص بقي {b} قطع. كم كان العدد أولاً؟"
            result = sum([c] * a) + b
        yield case(split, "math", family, i, f"المسألة {boundary}. {prompt} اكتب العدد فقط.", str(result))

        order = list("ABCD")
        rng.shuffle(order)
        condition = [f"{left} قبل {right}" for left, right in zip(order, order[1:])]
        rng.shuffle(condition)
        asked = (i + split_index) % len(order)
        yield case(split, "logic", family, i,
            f"في الترتيب {boundary}، {'، '.join(condition)}. اكتب حرف العنصر في الموضع {asked+1} فقط.",
            order[asked], "exact")

        # Separate dialect phrases across train/selection/confirmation/final; no claim of human review.
        phrase_index = ((0, 4), (4, 6), (6, 8), (8, 10), (10, 12))[split_index]
        phrase_offset = phrase_index[0] + i % (phrase_index[1] - phrase_index[0])
        phrase, meaning, wrong = DIALECT[phrase_offset]
        choices = [meaning, wrong, "يطلب تأجيل الحديث إلى الأسبوع القادم", "يسأل عن موقع مكان عام"]
        rng.shuffle(choices)
        options = "، ".join(f"{letter}) {option}" for letter, option in zip("ABCD", choices))
        yield case(split, "iraqi", phrase_offset, i,
            f"{SCENES[(i // 2) % len(SCENES)]}، قال شخص لصديقه «{phrase}». "
            f"ما المقصود الأقرب في الاستعمال العراقي؟ {options}. اكتب حرفاً واحداً.",
            "ABCD"[choices.index(meaning)], "choice")

        target = {"keep": [value for value in (a, b, c) if value >= b], "tag": f"r{boundary}"}
        fields = [f'ضع القيم التي لا تقل عن {b} من [{a}, {b}, {c}] في keep بالترتيب',
                  f'اجعل tag النص r{boundary}']
        if family % 2:
            fields.reverse()
        yield case(split, "instructions", family, i,
            "أعِد كائن JSON بمفتاحين فقط. " + "، ".join(fields) + ". دون غلاف أو شرح.",
            target, "json")

def as_training(row):
    answer = row.get("solution", row["answer"])
    if not isinstance(answer, str):
        answer = json.dumps(answer, ensure_ascii=False, separators=(",", ":"))
    return {"id": row["id"], "domain": row["domain"], "messages": [
        *row["messages"], {"role": "assistant", "content": answer}], "difficulty": 2}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    prior = read_jsonl(Path("runtime/v09/sign-balanced-data/train.jsonl"))
    seen = {normalized(row["messages"][1]["content"]) for row in prior}
    good, rejected, counts = {}, Counter(), {}
    verified_debug = 0
    for split_index, (split, n) in enumerate(SPLITS.items()):
        good[split] = []
        for row in make(split, n, split_index):
            prompt = normalized(row["question"])
            if prompt in seen:
                rejected[split] += 1
                continue
            seen.add(prompt)
            if row["scorer"] == "code":
                if not score(row["solution"], row["answer"], row["tests"]):
                    raise RuntimeError(f"Reference did not pass for {row['id']}")
                if score(row["broken"], row["answer"], row["tests"]):
                    raise RuntimeError(f"Tests do not distinguish the bug in {row['id']}")
                verified_debug += 1
            good[split].append(row)
        counts[split] = len(good[split])
    for split, rows in good.items():
        if split != "train":
            write_json(output / f"{split}.json", rows)
    for label, rows in (("train", [*prior, *map(as_training, good["train"])]),
                        ("valid", list(map(as_training, good["validation"])))) :
        with (output / f"{label}.jsonl").open("x", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(output / "manifest.json", {"split_counts": counts, "training_total": len(prior) + counts["train"],
        "verified_bug_reference_pairs": verified_debug, "duplicate_rejections": dict(rejected),
        "prior_train_sha256": file_sha256("runtime/v09/sign-balanced-data/train.jsonl"),
        "files": {p.name: file_sha256(p) for p in sorted(output.iterdir())},
        "seed": SEED, "rights": "New authored examples MIT; inherited rows preserve v0.9 lineage.",
        "limits": "Prompt deduplication. Debug/trace/math/instruction families recur across splits with different instances. Iraqi phrases disjoint. Synthetic labels have no independent human review."})
    print(counts, "debug witnesses", verified_debug, flush=True)

if __name__ == "__main__":
    main()
