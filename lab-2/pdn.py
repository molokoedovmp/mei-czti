"""ЛР2 и КР, вариант 21: распознавание и согласованная синонимическая замена.

anon(text, entities) — интерфейс ЛР2. Anonymizer хранит соответствия одного
сеанса. Для нового случайного набора замен создайте новый экземпляр.
"""
import re
from pathlib import Path
from random import SystemRandom
from urllib.parse import urlsplit, urlunsplit
import pymorphy3

COURSE_LABELS = ('NAME', 'SURNAME', 'INN', 'PASSPORT', 'BANK_CARD', 'SNILS',
                 'URL', 'PHONE', 'MARRIAGE_CERT', 'CADASTRAL')
SUPPORTED = set(COURSE_LABELS) | {'EMAIL'}
MORPH = pymorphy3.MorphAnalyzer()
DIGITS = re.compile(r'[0-9]')
TOKEN_RE = re.compile(r'\w+|[^\w\s]', re.UNICODE)


def digits(value):
    return ''.join(DIGITS.findall(value))


def restore_format(source, number):
    """Сохраняет позиции и значения всех разделителей исходного номера."""
    if len(digits(source)) != len(number):
        raise ValueError('Длина номера изменилась')
    it = iter(number)
    return ''.join(next(it) if c in '0123456789' else c for c in source)


def inn_complete(prefix):
    def check(s, weights):
        return str(sum(int(a) * b for a, b in zip(s, weights)) % 11 % 10)
    if len(prefix) == 9:
        return prefix + check(prefix, (2, 4, 10, 3, 5, 9, 4, 6, 8))
    if len(prefix) == 10:
        prefix += check(prefix, (7, 2, 4, 10, 3, 5, 9, 4, 6, 8))
        return prefix + check(prefix, (3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8))
    raise ValueError('Для ИНН нужны 9 или 10 исходных цифр')


def valid_inn(value):
    s = digits(value)
    return len(s) in (10, 12) and inn_complete(s[:9] if len(s) == 10 else s[:10]) == s


def valid_card(value):
    s = digits(value)
    if len(s) != 16 or len(set(s)) == 1:
        return False
    return sum((int(c)*2-9 if int(c)*2 > 9 else int(c)*2) if i % 2 == 0
               else int(c) for i,c in enumerate(s)) % 10 == 0


def snils_complete(prefix):
    total = sum(int(c)*(9-i) for i,c in enumerate(prefix))
    check = total if total < 100 else total % 101
    return prefix + f'{0 if check == 100 else check:02d}'


def valid_snils(value):
    s = digits(value)
    return len(s) == 11 and int(s[:9]) > 1001998 and snils_complete(s[:9]) == s


# Правила ЛР1 сохранены по назначению; добавлены три типа нечётного варианта.
PATTERNS = [
    ('URL', 120, re.compile(r'https?://[^\s<>"«»]+', re.I), None),
    ('EMAIL', 115, re.compile(r'(?<![\w.+-])[\w.%+-]+@[\w-]+(?:\.[\w-]+)+(?![\w.-])', re.I), None),
    ('BANK_CARD', 110, re.compile(r'(?<!\d)(?:\d[ -]?){15}\d(?!\d)'), valid_card),
    ('SNILS', 110, re.compile(r'(?<!\d)\d{3}[ -]\d{3}[ -]\d{3} ?\d{2}(?!\d)'), valid_snils),
    ('MARRIAGE_CERT', 105, re.compile(r'свидетельств\w*\s+о\s+браке\s*[:№]?\s*(?P<value>[IVXLCDM]+[ -]?[А-ЯЁ]{2}\s*№?\s*\d{6})(?!\d)', re.I), None),
    ('CADASTRAL', 105, re.compile(r'(?<!\d)\d{2}:\d{2}:\d{6,7}:\d{1,10}(?!\d)'), None),
    ('PASSPORT', 100, re.compile(r'(?:паспорт(?:а|у|ом)?|серия и номер паспорта)\s*[:№-]?\s*(?P<value>\d{2} ?\d{2} \d{6})(?!\d)', re.I), None),
    ('INN', 95, re.compile(r'(?<!\d)(?:\d[ -]?){11}\d(?!\d)'), valid_inn),
    ('INN', 95, re.compile(r'(?<!\d)(?:\d[ -]?){9}\d(?!\d)'), valid_inn),
    ('PHONE', 90, re.compile(r'(?<!\d)(?:\+?7|8)[ -]*\(?\d{3}\)?[ -]*\d{3}[ -]*\d{2}[ -]*\d{2}(?!\d)'), None),
]


def overlap(a,b):
    return a[1] < b[2] and b[1] < a[2]


def find_structured(text):
    candidates = []
    for label, priority, regex, validator in PATTERNS:
        for m in regex.finditer(text):
            start,end = m.span('value') if 'value' in regex.groupindex else m.span()
            if label == 'URL':
                end = start + len(text[start:end].rstrip('.,;!?)'))
            if validator is None or validator(text[start:end]):
                candidates.append((priority,(label,start,end)))
    chosen=[]
    for _,item in sorted(candidates,key=lambda x:(-x[0],x[1][1])):
        if not any(overlap(item,other) for other in chosen):
            chosen.append(item)
    return sorted(chosen,key=lambda x:x[1])


class Recognizer:
    """Загружает уже обученный в ЛР1 RuBERT; обучение здесь не повторяется."""
    def __init__(self, model_path):
        if not (Path(model_path)/'config.json').is_file():
            raise FileNotFoundError('Нет сохранённой модели ЛР1: '+str(model_path)+
                                    '. Сначала выполните обучение в lab-1/main.ipynb.')
        import torch
        from transformers import pipeline
        self.ner = pipeline('token-classification', model=str(model_path),
                            tokenizer=str(model_path), aggregation_strategy='first',
                            stride=64, device=0 if torch.cuda.is_available() else -1)

    def many(self,texts):
        predictions=self.ner(texts,batch_size=4)
        results=[]
        for text,items in zip(texts,predictions):
            selected=find_structured(text)
            for item in items:
                label=re.sub(r'^[BI]-','',item.get('entity_group',item.get('entity','')))
                entity=(label,int(item['start']),int(item['end']))
                if label in ('NAME','SURNAME') and not any(overlap(entity,x) for x in selected):
                    selected.append(entity)
            results.append([list(x) for x in sorted(set(selected),key=lambda x:x[1])])
        return results

    def __call__(self,text):
        return self.many([text])[0]


def bio(text,entities):
    previous=None
    output=[]
    for m in TOKEN_RE.finditer(text):
        entity=next((tuple(x) for x in entities if m.start()<x[2] and x[1]<m.end()),None)
        output.append('O' if entity is None else ('I-' if entity==previous else 'B-')+entity[0])
        previous=entity
    return output


def person_parse(word,label):
    tag='Name' if label=='NAME' else 'Surn'
    choices=MORPH.parse(word)
    return next((p for p in choices if tag in p.tag), choices[0])


def context_gender(text,start,end):
    """Решённая неоднозначность Саша/Женя: согласование с ближайшим сказуемым."""
    after=re.split(r'[.!?;\n]',text[end:end+80])[0]
    before=re.split(r'[.!?;\n]',text[max(0,start-80):start])[-1]
    for chunk in (after,before):
        for word in re.findall(r'[А-Яа-яЁё-]+',chunk):
            for p in MORPH.parse(word):
                if p.tag.POS in ('VERB','ADJF','PRTS') and p.tag.gender in ('masc','femn'):
                    return p.tag.gender
    return None


class Anonymizer:
    """Один экземпляр — один случайный сеанс согласованных замен.

    Идемпотентность задания: одна нормальная сущность -> одна основа замены.
    Повтор той же пары (текст, разметка) в сеансе возвращает тот же результат.
    Новый экземпляр не имеет фиксированного seed и создаёт новые значения.
    """
    NAMES={'masc':('Андрей','Павел','Михаил','Алексей','Дмитрий','Николай'),
           'femn':('Анна','Мария','Ольга','Елена','Ирина','Наталья')}
    SURNAMES={'masc':('Соколов','Петров','Волков','Морозов','Орлов','Крылов'),
              'femn':('Соколова','Петрова','Волкова','Морозова','Орлова','Крылова')}

    def __init__(self):
        self.random=SystemRandom()
        self.mapping={}
        self.used={}
        self.results={}

    def _number(self,n):
        return ''.join(str(self.random.randrange(10)) for _ in range(n))

    def _person(self,value,label,text,start,end):
        parts=value.split('-')
        parsed=[person_parse(x,label) for x in parts]
        gender=context_gender(text,start,end) or parsed[0].tag.gender or 'masc'
        if gender not in ('masc','femn'): gender='masc'
        case=parsed[0].tag.case or 'nomn'
        number=parsed[0].tag.number or 'sing'
        normal='-'.join(p.normal_form for p in parsed)
        key=(label,normal,gender)
        if key not in self.mapping:
            pool=self.NAMES[gender] if label=='NAME' else self.SURNAMES[gender]
            # Базовая форма не совпадает с исходной; избегаем слияния разных лиц.
            taken=self.used.setdefault((label,gender),set())
            choices=[x for x in pool if x.lower()!=normal and x not in taken]
            if not choices:
                choices=[x for x in pool if x.lower()!=normal]
            replacement=self.random.choice(choices)
            if len(parts)>1 and label=='SURNAME':
                replacement += '-' + self.random.choice([x for x in pool if x!=replacement])
            self.mapping[key]=replacement
            taken.add(replacement)
        result=[]
        for part in self.mapping[key].split('-'):
            p=person_parse(part,label)
            form=p.inflect({case,number})
            result.append(form.word if form else part)
        result='-'.join(result)
        if value.isupper(): return result.upper()
        if value.islower(): return result.lower()
        return '-'.join(x.capitalize() for x in result.split('-'))

    def _structured(self,value,label):
        s=digits(value)
        if label=='EMAIL':
            if not re.fullmatch(r'[^\s@]+@[^\s@]+\.[^\s@]+',value):
                raise ValueError('Некорректный EMAIL')
            return 'user'+self._number(12)+'@'+value.split('@',1)[1]
        if label=='URL':
            u=urlsplit(value)
            if u.scheme not in ('http','https') or not u.netloc: raise ValueError('Некорректный URL')
            # Сохраняем протокол. Идентифицирующие домен, путь и параметры заменяем.
            return urlunsplit((u.scheme,'person-'+self._number(10)+'.example','/profile/'+self._number(8),'',''))
        if label=='MARRIAGE_CERT':
            if not re.fullmatch(r'[IVXLCDM]+[ -]?[А-ЯЁ]{2}\s*№?\s*\d{6}',value,re.I):
                raise ValueError('Некорректное свидетельство о браке')
            return restore_format(value,self._number(6))
        if label=='CADASTRAL':
            if not re.fullmatch(r'\d{2}:\d{2}:\d{6,7}:\d{1,10}',value):
                raise ValueError('Некорректный кадастровый номер')
            prefix,tail=value.rsplit(':',1)
            return prefix+':'+str(self.random.randrange(1,10))+self._number(len(tail)-1)
        if label=='INN':
            if not valid_inn(value): raise ValueError('Некорректный ИНН')
            return restore_format(value,inn_complete(s[:4]+self._number(5 if len(s)==10 else 6)))
        if label=='BANK_CARD':
            if not valid_card(value): raise ValueError('Некорректная карта')
            # Последняя цифра уже зафиксирована: подбираем середину, а не меняем конец.
            for _ in range(10000):
                candidate=s[:6]+self._number(6)+s[-4:]
                if candidate!=s and valid_card(candidate): return restore_format(value,candidate)
            raise RuntimeError('Не удалось построить карту')
        if label=='PHONE':
            if len(s)!=11 or s[0] not in '78': raise ValueError('Некорректный телефон')
            return restore_format(value,s[:4]+self._number(7))
        if label=='PASSPORT':
            if len(s)!=10: raise ValueError('Некорректный паспорт')
            return restore_format(value,s[:4]+self._number(6))
        if label=='SNILS':
            if not valid_snils(value): raise ValueError('Некорректный СНИЛС')
            return restore_format(value,snils_complete(str(self.random.randrange(1001999,1000000000)).zfill(9)))
        raise ValueError('Неизвестный тип '+label)

    def __call__(self,text,entities):
        if not isinstance(text,str): raise TypeError('Текст должен быть строкой')
        # Принимается как список сущностей, так и одна тройка из примера задания.
        if isinstance(entities,(list,tuple)) and len(entities)==3 and isinstance(entities[0],str):
            entities=[entities]
        if not isinstance(entities,(list,tuple)): raise TypeError('Разметка должна быть списком')
        items=[]
        for entity in entities:
            if not isinstance(entity,(list,tuple)) or len(entity)!=3: raise ValueError('Нужна тройка [тип,start,end]')
            label,start,end=entity
            if label not in SUPPORTED: raise ValueError('Неизвестный тип '+str(label))
            if type(start)!=int or type(end)!=int or not 0<=start<end<=len(text):
                raise ValueError('Неверные символьные границы')
            if label in ('NAME','SURNAME') and not re.fullmatch(r'[А-Яа-яЁё]+(?:-[А-Яа-яЁё]+)*',text[start:end]):
                raise ValueError('Для ФИО ожидаются русские буквы и дефис')
            items.append((label,start,end))
        items.sort(key=lambda x:x[1])
        if any(overlap(a,b) for a,b in zip(items,items[1:])): raise ValueError('Пересекающаяся разметка')
        cache_key=(text,tuple(items))
        if cache_key in self.results: return self.results[cache_key]
        replacements=[]
        for label,start,end in items:
            value=text[start:end]
            if label in ('NAME','SURNAME'):
                new=self._person(value,label,text,start,end)
            else:
                normalized=digits(value) if label in ('INN','PHONE','PASSPORT','BANK_CARD','SNILS') else value
                key=(label,normalized)
                if key not in self.mapping:
                    for _ in range(1000):
                        new=self._structured(value,label)
                        if new!=value: break
                    else: raise RuntimeError('Не найдена отличающаяся замена')
                    self.mapping[key]=digits(new) if label in ('INN','PHONE','PASSPORT','BANK_CARD','SNILS') else new
                new=restore_format(value,self.mapping[key]) if label in ('INN','PHONE','PASSPORT','BANK_CARD','SNILS') else self.mapping[key]
            replacements.append((start,end,new))
        result=text
        for start,end,new in reversed(replacements): result=result[:start]+new+result[end:]
        self.results[cache_key]=result
        return result


def anon(text,entities):
    """Независимый запуск ЛР2: новые случайные замены при каждом вызове."""
    return Anonymizer()(text,entities)


def mask(text,entities):
    result=text
    for _,start,end in sorted(entities,key=lambda x:x[1],reverse=True):
        result=result[:start]+'*'*(end-start)+result[end:]
    return result


def clean_person_spans(text,entities):
    """Отделяет русские компоненты, если NER включил в ФИО пробелы/пунктуацию."""
    cleaned=[]
    for label,start,end in entities:
        if label in ('NAME','SURNAME'):
            for m in re.finditer(r'[А-Яа-яЁё]+(?:-[А-Яа-яЁё]+)*',text[start:end]):
                cleaned.append([label,start+m.start(),start+m.end()])
        else: cleaned.append([label,start,end])
    return cleaned


def anonymize(text,recognizer,session=None):
    """Интерфейс КР: текст -> (обезличенный текст, исходные координаты сущностей)."""
    entities=recognizer(text)
    processor=session if session is not None else Anonymizer()
    return processor(text,clean_person_spans(text,entities)),entities
