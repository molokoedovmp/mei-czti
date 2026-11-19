"""Воспроизводимые проверки ЛР2 и измерения КР. Запуск: python evaluate.py."""
import json
import hashlib
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from pdn import *

ROOT=Path(__file__).resolve().parent
LAB1=ROOT.parent/'lab-1'


def exercise_anonymizer():
    checks=0
    def verify(value,label,check):
        nonlocal checks
        for _ in range(30):
            new=anon(value,[[label,0,len(value)]])
            assert new!=value,(label,'value unchanged')
            assert check(value,new),(label,value,new)
            checks+=1
    verify('ivanov@example.ru','EMAIL',lambda a,b:a.split('@')[1]==b.split('@')[1])
    verify('7707083893','INN',lambda a,b:a[:4]==b[:4] and valid_inn(b))
    verify(inn_complete('7707123456'),'INN',lambda a,b:a[:4]==b[:4] and valid_inn(b))
    verify('+7 (999) 123-45-67','PHONE',lambda a,b:digits(a)[:4]==digits(b)[:4] and re.sub(r'\d','X',a)==re.sub(r'\d','X',b))
    verify('4111 1111 1111 1111','BANK_CARD',lambda a,b:digits(a)[:6]==digits(b)[:6] and digits(a)[-4:]==digits(b)[-4:] and valid_card(b))
    verify('112-233-445 95','SNILS',lambda a,b:valid_snils(b))
    verify('45 08 123456','PASSPORT',lambda a,b:digits(a)[:4]==digits(b)[:4])
    verify('https://person.ru/ivan?id=42','URL',lambda a,b:b.startswith('https://') and '.example/' in b)
    verify('IV-АБ № 123456','MARRIAGE_CERT',lambda a,b:a[:8]==b[:8])
    verify('77:01:0004012:123','CADASTRAL',lambda a,b:a.rsplit(':',1)[0]==b.rsplit(':',1)[0])
    for text,gender in [('Саша пришёл на встречу.','masc'),('Саша пришла на встречу.','femn'),
                        ('Женя подписал договор.','masc'),('Женя подписала договор.','femn')]:
        old=text.split()[0]
        result=anon(text,[['NAME',0,len(old)]])
        assert person_parse(result.split()[0],'NAME').tag.gender==gender,result
        checks+=1
    for value,label in [('Иванову','SURNAME'),('Петром','NAME'),('Анне','NAME'),('Ивановым-Петровым','SURNAME')]:
        new=anon(value,[[label,0,len(value)]])
        source=person_parse(value.split('-')[0],label)
        replacement=person_parse(new.split('-')[0],label)
        assert source.tag.case==replacement.tag.case,(value,new)
        assert source.tag.number==replacement.tag.number,(value,new)
        checks+=1
    session=Anonymizer()
    text='Пётр передал Петру договор.'
    items=[['NAME',0,4],['NAME',13,18]]
    # Координаты проверяются по исходному тексту, не по длине замены.
    items=[['NAME',m.start(),m.end()] for m in re.finditer(r'П[ёе]тр\w*',text)]
    a=session(text,items); b=session(text,items)
    assert a==b
    words=re.findall(r'[А-Яа-яЁё]+',a)
    assert person_parse(words[0],'NAME').normal_form==person_parse(words[2],'NAME').normal_form,a
    checks+=2
    assert len({anon('7707083893',['INN',0,10]) for _ in range(20)})==20
    checks+=1
    for text,items in [('x',[['NAME',-1,1]]),('abc',[['OTHER',0,1]]),
                       ('Иван',[['NAME',0,4],['SURNAME',1,3]]),
                       ('123',[['NAME',0,3]]),('7707083894',[['INN',0,10]]),
                       ('4111111111111112',[['BANK_CARD',0,16]]),
                       ('broken',[['EMAIL',0,6]])]:
        try: anon(text,items)
        except (ValueError,TypeError): checks+=1
        else: raise AssertionError(('invalid accepted',text))
    assert anon('',[])==''
    checks+=1
    return checks


def make_corpus():
    """120 смешанных синтетических текстов плюс реальные тестовые документы ЛР1.

    Синтетическая часть не участвует в обучении. Сохраняется точная разметка,
    имеются разные контексты, разделители, длины ИНН и отрицательные тексты.
    """
    from faker import Faker
    rng=random.Random(20261119)
    fake=Faker('ru_RU'); fake.seed_instance(20261119)
    corpus=[]
    names=['Борис','Пётр','Андрей','Михаил','Дмитрий','Алексей','Анна','Мария','Елена','Ирина']
    surnames=['Громов','Соколов','Иванов','Петров','Волков','Орлов','Соколова','Иванова','Петрова','Орлова']
    for i in range(120):
        row={'id':f'synthetic-{i:03d}','source':'synthetic','text':'','entities':[]}
        def add(label,value):
            start=len(row['text']); row['text']+=value
            row['entities'].append([label,start,len(row['text'])])
        row['text']=['Заявитель: ','Клиент ','Данные получателя: ','Участник сделки: '][i%4]
        j=i%10
        add('NAME',names[j]); row['text']+=' '; add('SURNAME',surnames[j])
        for label,prefix,value in [
            ('INN',', ИНН: ',inn_complete('7707'+''.join(str(rng.randrange(10)) for _ in range(5 if i%2==0 else 6)))),
            ('PASSPORT',', паспорт: ',f'45 08 {rng.randrange(100000,999999)}'),
            ('BANK_CARD',', карта: ','4111 1111 1111 1111'),
            ('SNILS',', СНИЛС: ',restore_format('000-000-000 00',snils_complete(str(rng.randrange(1001999,1000000000)).zfill(9)))),
            ('URL',', URL: ',f'https://profile.example/person/{i}?ref=private'),
            ('PHONE',', телефон: ',f'+7 (9{rng.randrange(10,99)}) {rng.randrange(100,999)}-{rng.randrange(10,99)}-{rng.randrange(10,99)}'),
            ('MARRIAGE_CERT',', свидетельство о браке: ',f'IV-АБ № {rng.randrange(100000,999999)}'),
            ('CADASTRAL',', кадастровый номер: ',f'77:01:0004012:{100+i}')]:
            if label=='BANK_CARD':
                prefix_card='427612'+''.join(str(rng.randrange(10)) for _ in range(9))
                value=next(prefix_card+str(k) for k in range(10) if valid_card(prefix_card+str(k)))
                if i%3==0: value=restore_format('0000 0000 0000 0000',value)
            if label=='PHONE' and i%3==1: value=digits(value)
            if label=='PHONE' and i%3==2: value='8'+digits(value)[1:]
            row['text']+=prefix; add(label,value)
        row['text']+='.'
        corpus.append(row)
    # Тот же исходный порядок corus и seed, что в локальном main.ipynb ЛР1.
    from corus import load_factru
    import corus.sources.factru as f
    f.load_text=lambda path:Path(path).read_text(encoding='utf-8')
    records=list(load_factru(str(LAB1/'factRuEval-2016-master')))
    random.Random(42).shuffle(records)
    test=records[int(len(records)*0.9):]
    test_ids=[]
    for rec in test:
        test_ids.append(rec.id)
        gold=sorted(set((s.type.upper(),s.start,s.stop) for o in rec.objects for s in o.spans
                        if s.type.upper() in ('NAME','SURNAME')))
        # Короткие непересекающиеся фрагменты: BERTScore не обрезает конец.
        start=0
        while start<len(rec.text):
            end=min(start+650,len(rec.text))
            if end<len(rec.text):
                pos=rec.text.rfind(' ',start+400,end)
                if pos>start: end=pos
                crossing=[b for _,a,b in gold if a<end<b]
                if crossing: end=max(crossing)
            text=rec.text[start:end]
            items=[[label,a-start,b-start] for label,a,b in gold if start<=a and b<=end]
            if text.strip(): corpus.append({'id':f'factru-{rec.id}-{start}','source':'factru','text':text,'entities':items})
            start=end
    negatives=['В отчёте указано 12345 записей.','Неверный ИНН: 7707083894.',
               'Неверная карта: 4111 1111 1111 1112.','Неверный СНИЛС: 112-233-445 96.',
               'Величина 42 не является номером паспорта.']
    for i,text in enumerate(negatives):
        corpus.append({'id':f'negative-{i}','source':'negative','text':text,'entities':[]})
    # Faker применяется в ЛР2 для дополнительной проверки сохранения домена.
    for _ in range(30):
        email=fake.ascii_free_email()
        new=anon(email,[['EMAIL',0,len(email)]])
        assert email.split('@')[1]==new.split('@')[1]
    return corpus,test_ids


def run(rebuild=False):
    import torch
    from seqeval.metrics import classification_report
    from seqeval.scheme import IOB2
    torch.set_num_threads(min(8,torch.get_num_threads()))
    checks=exercise_anonymizer()
    print('Проверок обезличивания:',checks,flush=True)
    if not rebuild and (ROOT/'test_corpus.json').exists() and (ROOT/'results.json').exists():
        saved=json.loads((ROOT/'test_corpus.json').read_text(encoding='utf-8'))
        corpus=[{k:r[k] for k in ('id','source','text','entities')} for r in saved]
        test_ids=json.loads((ROOT/'results.json').read_text(encoding='utf-8'))['factru_test_ids']
    else:
        corpus,test_ids=make_corpus()
    texts=[r['text'] for r in corpus]
    print('Текстов:',len(texts),'источники:',Counter(r['source'] for r in corpus),flush=True)
    recognizer=Recognizer(LAB1/'res_model_base')
    predictions=[[x for x in row if x[0] in COURSE_LABELS] for row in recognizer.many(texts)]
    gold=[bio(r['text'],r['entities']) for r in corpus]
    predicted=[bio(text,p) for text,p in zip(texts,predictions)]
    report=classification_report(gold,predicted,mode='strict',scheme=IOB2,output_dict=True,zero_division=0)
    print(classification_report(gold,predicted,mode='strict',scheme=IOB2,digits=4,zero_division=0),flush=True)
    for label in COURSE_LABELS: assert report[label]['support']>=50
    # Реальные предсказания объединённой системы подаются в обезличивание.
    session=Anonymizer()
    transformed=[]
    for text,items in zip(texts,predictions):
        # Нейросеть иногда выделяет фрагмент с пробелом. Каждый русский компонент
        # получает собственные координаты, а разделители сохраняются.
        transformed.append(session(text,clean_person_spans(text,items)))
    masked=[mask(text,items) for text,items in zip(texts,predictions)]
    # Независимая базовая модель, а не классификатор, дообученный на test.
    from bert_score import BERTScorer
    scorer=BERTScorer(model_type='DeepPavlov/rubert-base-cased',num_layers=12,
                      batch_size=4,device='cuda' if torch.cuda.is_available() else 'cpu',
                      idf=False,rescale_with_baseline=False,lang='ru')
    # В карточке старого RuBERT предел токенизатора не задан. Его служебное
    # огромное значение несовместимо с Rust-tokenizers при truncation=True.
    scorer._tokenizer.model_max_length=512
    max_tokens=max(len(scorer._tokenizer.encode(t)) for t in texts+transformed+masked)
    assert max_tokens<=512, ('BERTScore would truncate',max_tokens)
    print('Вычисление BERTScore для',len(texts),'текстов...',flush=True)
    scores={}
    for name,candidates in [('synonym',transformed),('mask',masked)]:
        precision,recall,f1=scorer.score(candidates,texts,batch_size=4)
        scores[name]={'precision':float(precision.mean()),'recall':float(recall.mean()),
                      'f1':float(f1.mean()),'min_f1':float(f1.min()),'max_f1':float(f1.max())}
        print('BERTScore',name,scores[name],flush=True)
        for i,v in enumerate(f1.tolist()): corpus[i][name+'_bertscore_f1']=v
    examples=[]
    for i,row in enumerate(corpus):
        row['predicted_entities']=predictions[i]
        row['anonymized']=transformed[i]
        row['masked']=masked[i]
    for value,label in [('Саша пришёл на встречу.','NAME'),('Саша пришла на встречу.','NAME'),
                        ('Женя подписала договор.','NAME'),('Иванову','SURNAME'),
                        ('Ивановым-Петровым','SURNAME')]:
        end=len(value.split()[0])
        examples.append({'original':value,'anonymized':anon(value,[[label,0,end]])})
    result={'created':'2026-11-19','texts':len(corpus),'max_bertscore_tokens':max_tokens,'sources':dict(Counter(r['source'] for r in corpus)),
            'factru_test_ids':test_ids,'checks_passed':checks,'recognition':report,'bertscore':scores,
            'bertscore_config':{'model':'DeepPavlov/rubert-base-cased','num_layers':12,'idf':False,
                               'baseline':False,'hash':scorer.hash},'examples':examples,
            'versions':{},'model_sha256':hashlib.file_digest(open(LAB1/'res_model_base/model.safetensors','rb'),'sha256').hexdigest()}
    import importlib.metadata as md
    for key in ['torch','transformers','pymorphy3','bert-score','seqeval','Faker']:
        result['versions'][key]=md.version(key)
    (ROOT/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,
                                               default=lambda x:x.item()),encoding='utf-8')
    (ROOT/'test_corpus.json').write_text(json.dumps(corpus,ensure_ascii=False,indent=2),encoding='utf-8')
    assert result['recognition']['weighted avg']['f1-score']>=0.85
    assert result['recognition']['macro avg']['f1-score']>=0.8
    print('Результаты сохранены в results.json и test_corpus.json',flush=True)
    return result


if __name__=='__main__': run()
