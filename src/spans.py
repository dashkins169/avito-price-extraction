"""Extract candidate offsets without modifying the original text."""
import re

# Candidate spans from the original text, including alternative suffix boundaries.
# Numbers in grouped and decimal notation. Non-breaking spaces preserved.
NUM = re.compile(r'\d+(?:(?:[.,]\d+)|(?:[ \u00a0\u202f]\d{3}(?!\d)))*')
HSPACE=r'[ \t\u00a0\u202f]*'
# Boundaries prevent a short suffix from being confused with the start of an ordinary word.
UNITS=r'(?:тысяч(?:ами|ах|ам|ей|и|у|е)?|тыщ(?:а|и|у)?|тысч|тысич|тысячь|тысячь|тисяч|тыс|тыс\.|тсч|тис|тыч|тыр|т\s*\.\s*руб|т\s*\.\s*р\.?|т\s+р\.?|тр|т\.|т|миллион(?:ов|а|у)?|милион(?:ов|а)?|мильон(?:ов|а)?|млн\.?|мил\.?|мл|млн|м\.л|м|лям(?:ов|а)?|лимон|кк|к|k|K|рубл(?:ей|я|ь|е)|руб\.?|р\.?|рэ|₽|€|\$|доллар(?:ов|а)?|дирхам)'
UNIT_RE=re.compile(HSPACE+'('+UNITS+r')(?![а-яёa-z])',re.I)
# Units can be followed by a currency or another amount: 1 млн 200 тыс.
WORD_RE=re.compile(r'(?<![а-яёa-z])(?:один|одна|одну|два|две|двух|три|тр[её]х|четыре|пять|шесть|семь|восемь|девять|десять|одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|семнадцать|восемнадцать|девятнадцать|двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|сто|сотк[ауи]|двести|триста|четыреста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|полтора|полторы|полтинник|десятк[ау]|пят[её]рку|единичку|миллион(?:ов|а|у)?|мильон|милион|лям(?:ов|а|он)?|лимон|тысяч[ауие]?|тыщ[ауи]?|пару|полмиллиона|двестиписят)(?![а-яёa-z])', re.I)

def spans(text):
    result=set()
    def add(a,b):
        if b>a and b-a<=60:
            result.add((a,b))
    def extend(a,b,depth=0):
        add(a,b)
        if depth>=3:return
        m=UNIT_RE.match(text,b)
        if m:
            e=m.end(); add(a,e)
            if text[e-1:e]=='.': add(a,e-1)
            extend(a,e,depth+1)
            if re.search(r'(?:млн|миллион|лям|мл|мил)',m.group(1).lower()):
                n=re.match(HSPACE+r'\d{1,3}(?!\d)',text[e:])
                if n:extend(a,e+n.end(),depth+1)
    for m in NUM.finditer(text):
        a,b=m.span()
        # Do not generate IDs inside redacted phone/reference placeholders.
        if a>0 and text[a-1]=='#':continue
        extend(a,b)
        # Some labels preserve only an individual numerical group.
        for n in re.finditer(r'\d+',m.group()):
            aa,bb=a+n.start(),a+n.end()
            if aa!=a and text[aa-1] in ' \u00a0\u202f':
                extend(aa,b)
        # A leading currency symbol is sometimes part of the annotated span.
        if a and text[a-1] in '$€₽':add(a-1,b)
    words=list(WORD_RE.finditer(text))
    for i,w in enumerate(words):
        a,b=w.span();extend(a,b)
        for q in words[i+1:i+5]:
            if not re.fullmatch(HSPACE,text[b:q.start()]):break
            b=q.end();extend(a,b)
    return sorted(result)

# V2: additional price boundaries and rare formats seen in TRAIN data.
# Keep both the base candidate and extended variants, allowing the model to pick the span.
H = r'[ \t\u00a0\u202f]*'
NUM2 = re.compile(r'\d+(?:(?:[ \u00a0\u202f]+\d{2,3}(?!\d))|(?:[.,:/]'+H+r'\d+)|(?:'+H+r'[.,]'+H+r'\d+))*')
UNIT2 = re.compile(H+r'(?:[.,]'+H+r')?(?:тысяч(?:а|и|у|ей|е)?|тыщ(?:а|и|у)?|тыс\.?|тысч|тисич|тис|ты|тсч|тч|тыр|тым|тыч|миллион(?:ов|а|у)?|милион|мильон|миль|млн\.?|мил\.?|мл\.?|м\.?|лям(?:ов|а|чик)?|лимон(?:а|ов)?|л|лур|нал|кк|к|k|т\s*\.?\s*р(?:уб(?:лей|ля|ль)?\.?)?\.?|тр|т\.?|руб(?:лей|ля|ль|лях)?\.?|р\.?|рэ|доллар(?:ов|а)?|дирхам|штук|десятка|сот|[-]ку|[₽€$@])', re.I)
PERIOD = re.compile(H+r'(?:/\s*(?:мес(?:яц)?|час|сутки|м[²2]|кг)|в\s+месяц|в\s+сутки|за\s+(?:квадрат|куб|человека|1\s*кв\.?\s*м)|с\s+(?:ндс|ку)|\+\s*(?:ку|коммуналка|счетчики))', re.I)
WORD_PREFIX = re.compile(r'(?<![а-яёa-z])(?:тысяч(?:а|и|у)?|тыс\.?|тыщ[ауи]?|миллион(?:а|ов)?|мильон|милион|млн\.?|мил\.?|лям(?:а|ов)?|лимон|рубля|пол\s+цены|тр[её]хсот|полмиллиона|тыща)(?![а-яёa-z])',re.I)
RANGE = re.compile(r'\d+(?:[.,]\d+)?'+H+r'[-–—]'+H+r'\d+(?:[.,]\d+)?')
def spans_v2(text):
    known = set(spans(text))
    def add(a,b):
        if 0 < b-a <= 65 and text[a:b].strip()==text[a:b]:
            known.add((a,b))
    def expand(a,b,depth=0):
        add(a,b)
        if depth>=3:return
        m=UNIT2.match(text,b)
        if m:
            e=m.end()
            # Avoid interpreting the beginning of a normal word as abbreviation.
            if not (e<len(text) and text[e].isalpha() and text[e-1].isalpha()):
                add(a,e)
                if text[e-1]=='.':add(a,e-1)
                expand(a,e,depth+1)
                n=re.match(H+r'\d{1,3}(?!\d)',text[e:])
                if n and re.search(r'млн|мил|лям|[мл]$',m.group().strip(),re.I):
                    expand(a,e+n.end(),depth+1)
        p=PERIOD.match(text,b)
        if p:add(a,p.end())
    for m in NUM2.finditer(text):
        a,b=m.span()
        if a and text[a-1]=='#':continue
        expand(a,b)
        # Currency symbols do not need a word boundary (350₽цена).
        for c in '₽€$':
            q=re.match(H+re.escape(c),text[b:])
            if q:expand(a,b+q.end())
        # Abbreviations with a trailing period are alternative annotations.
        if b<len(text) and text[b]=='.':add(a,b+1)
    for m in WORD_PREFIX.finditer(text):
        a,b=m.span();expand(a,b)
        q=re.match(H+r'(?:за\s+)?\d+(?:[.,]\d+)?',text[b:])
        if q:expand(a,b+q.end())
    for m in RANGE.finditer(text):
        expand(*m.span())
    for a,b in list(known):
        p=PERIOD.match(text,b)
        if p:add(a,p.end())
    return sorted(known)
