"""Local, auditable inference. The vocabulary filter contains no answers."""
from rx_v16_prime import C, P, L, decode, encode, load_prime, prompt, read, sha, torch
import re
import time

GEN = "RX-GENESIS PRIME"
PIN = "dfae7077222bf07b1f99bd14fa0e820f45719b542fe86a044e1776df5b71978e"
PARENT = "c0b8499e51f2ab7f9931bfaffed54569890ade69ff5a6539f1ac3425681afdc1"
CLOCK = time.perf_counter


def words(q):
    return set(re.findall(r'\w+',q.casefold()))


class LocalPrime:
    def __init__(self):
        p = P / "candidate.json"
        if sha(p) != PIN:
            raise RuntimeError("Candidate registry mismatch")
        v = self.spec = read(p)
        if sha(v['path']) != v['hash'] or sha(C/'tok.json') != v['tokenizer']:
            raise RuntimeError("PRIME weights or tokenizer mismatch")
        self.model = load_prime(v['path'])
        if sum(p.numel() for p in self.model.parameters()) != v['params']:
            raise RuntimeError("Shape mismatch")
        from rx_v16_data import examples, facts
        # Only topic labels from the teaching split. No answer text is retrieved.
        self.topics = [words(label) for en,ar,*_ in facts[:21] for label in (en,ar)]
        self.lexicon = set()
        for split, r in examples():
            if split == 'train' and r['family'].startswith(('science-', 'place', 'story', 'greeting')):
                self.lexicon.update(words(r['q']))

    def supports(self, q):
        terms = words(q)
        topic = len(terms)<=9 and any(t.issubset(terms) for t in self.topics)
        # Allow unfamiliar paraphrases about one learned topic, reject time/quantity questions.
        topical = topic and not terms.intersection(words('how much when where why كم متى لماذا عدد وين شوكت ليش شكد'))
        return (bool(terms) and (terms.issubset(self.lexicon) or topical)
                and len(q) <= 260 and len(encode(prompt(q))) < L
                and not re.search(r'[\d=+*/{}]',q))

    @torch.inference_mode()
    def stream(self, q, history, emit, start):
        m = self.model
        seq = m.prefix(q)
        turns = 0
        for j in range(len(history)-2,-1,-2):
            part = m.prefix(history[j]['content']) + encode(' '+history[j+1]['content']) + [m.eos]
            if len(part)+len(seq) > L-32:
                break
            seq = part+seq
            turns += 1
        tokens = []
        prev = ''
        n = len(seq)
        first = None
        conf = []
        count = 0
        repeated = False
        for _ in range(64):
            logits = m(torch.tensor([seq[-L:]]))[0,-1]
            probs = logits.softmax(-1)
            v = int(probs.argmax())
            count += 1
            if first is None:
                first = CLOCK()-start
            if v >= m.eos:
                break
            conf.append(float(probs[v]))
            seq.append(v)
            tokens.append(v)
            if any(len(tokens)>=k*5 and tokens[-k:]*5==tokens[-k*5:] for k in (1,2,3,4,5,6)):
                repeated = True
                break
            txt = decode(tokens).rstrip('\ufffd').lstrip()
            if not txt.startswith(prev) or '\ufffd' in txt:
                break
            if len(txt)>len(prev):
                emit(dict(delta=txt[len(prev):]))
                prev = txt
        low = not conf or sum(conf)/len(conf)<.83 or repeated or '\ufffd' in decode(tokens)
        if not prev:
            emit(dict(delta='لم يولّد النموذج نصاً قابلاً للعرض.'))
        return dict(engine=GEN, params=self.spec['params'], weights=self.spec['hash'],
                    systems=['CPU · BPE','PRIME × 2','فحص المفردات'], output_tokens=count,
                    input_tokens=n, history_turns=turns, ttft=first, tps=count/max(CLOCK()-start,1e-6),
                    truncated=count==64, repetition_stop=repeated, uncertain=low, abstained=not prev,
                    independent=True)


def train_head(goal, dest):
    from rx_v16_skills import acquire
    return acquire(goal, 4601, dest, expected=PARENT)


if __name__ == '__main__':
    import os,sys,json
    os.umask(0o077)
    print(json.dumps(train_head(sys.argv[1], P/'interactive'/str(int(sys.argv[2])))))
