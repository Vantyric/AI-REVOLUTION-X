"""Scratch-only tokenizers trained on train text and measured on development text."""
import json
from pathlib import Path
from time import perf_counter
import tokenizers
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
import sentencepiece as spm
from revolution_x.research import file_sha256, write_json


def main():
    output=Path('runtime/v08/tokenizers')
    output.mkdir(parents=True,exist_ok=False)
    rows=json.loads(Path('runtime/v08/data-v2/train.json').read_text())
    train=[row['question']+'\n'+str(row.get('training_answer',row['answer'])) for row in rows]
    development=json.loads(Path('runtime/v08/data-v2/development.json').read_text())
    evaluation=[(row['domain'],row['question']) for row in development]
    evaluation += [('unicode-stress','سُؤال عراقي\nچ ش گ 🙂 ١٢٣ ۳۴۵ + − × ÷ = 3.14\tdef f(x):\n    return x + 1\n')]
    corpus=output/'training.txt'
    corpus.write_text('\n'.join(train),encoding='utf-8')
    outcomes=[]
    results=[{'name':'utf8-bytes','train_seconds':0.0,'vocabulary':256,
              'encode':lambda text:list(text.encode('utf-8')),'decode':lambda ids:bytes(ids).decode('utf-8')}]
    for size in (512,768):
        bpe=Tokenizer(models.BPE())
        bpe.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False,use_regex=True)
        bpe.decoder=decoders.ByteLevel()
        trainer=trainers.BpeTrainer(vocab_size=size,initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),show_progress=False)
        tick=perf_counter()
        bpe.train_from_iterator(train,trainer)
        seconds=perf_counter()-tick
        path=output/f'byte-bpe-{size}.json'
        bpe.save(str(path))
        restored=Tokenizer.from_file(str(path))
        results.append({'name':f'byte-bpe-{size}','train_seconds':seconds,
            'vocabulary':restored.get_vocab_size(),'sha256':file_sha256(path),
            'encode':lambda text,t=restored:t.encode(text).ids,'decode':restored.decode})
    tick=perf_counter()
    spm.SentencePieceTrainer.train(input=str(corpus),model_prefix=str(output/'unigram-768'),
        vocab_size=768,model_type='unigram',byte_fallback=True,character_coverage=1.0,
        normalization_rule_name='identity',remove_extra_whitespaces=False,add_dummy_prefix=False,
        num_threads=2,shuffle_input_sentence=False,bos_id=-1,eos_id=-1,minloglevel=2)
    sentencepiece=spm.SentencePieceProcessor(model_file=str(output/'unigram-768.model'))
    results.append({'name':'sentencepiece-unigram-768','train_seconds':perf_counter()-tick,
        'vocabulary':sentencepiece.vocab_size(),'sha256':file_sha256(output/'unigram-768.model'),
        'encode':sentencepiece.encode,'decode':sentencepiece.decode})
    for tokenizer in results:
        domains={}
        mismatches=[]
        start=perf_counter()
        for index,(domain,text) in enumerate(evaluation):
            ids=tokenizer['encode'](text)
            restored=tokenizer['decode'](ids)
            if restored!=text:mismatches.append(index)
            metric=domains.setdefault(domain,{'tokens':0,'utf8_bytes':0,'words':0,'items':0})
            metric['tokens']+=len(ids);metric['utf8_bytes']+=len(text.encode('utf-8'))
            metric['words']+=len(text.split());metric['items']+=1
        for metric in domains.values():
            metric['tokens_per_word']=metric['tokens']/metric['words']
            metric['bytes_per_token']=metric['utf8_bytes']/metric['tokens']
        outcome={key:value for key,value in tokenizer.items() if key not in {'encode','decode'}}
        outcome.update(domains=domains,round_trip_failures=mismatches,evaluation_seconds=perf_counter()-start)
        outcomes.append(outcome)
    write_json('reports/v08/tokenizers.json',{'training_source_sha256':file_sha256(corpus),
        'evaluation_source_sha256':file_sha256('runtime/v08/data-v2/development.json'),
        'n':len(evaluation),'runs':outcomes,
        'limits':'Compression and round-trip measurements only. No Qwen tokenizer replacement or cross-tokenizer NLL comparison.'})
    print([(row['name'],len(row['round_trip_failures'])) for row in outcomes],flush=True)


if __name__=='__main__':main()
