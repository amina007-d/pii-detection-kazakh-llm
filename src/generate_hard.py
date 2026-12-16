"""Hard test set: casual chat prompts WITHOUT field labels, each with one perturbation
that the main (template) set does not contain. Gold spans are exact by construction,
as in generate_prompts.py. Every prompt and entity is tagged with its perturbation,
so evaluate.py can report recall per perturbation (recall_by_perturbation.csv).

Perturbations (cycled over prompts, so each language gets the same mix):
  lowercase   the whole prompt is typed in lower case (names, cities, organisations)
  latin_kz    Kazakh names in the official 2021 Latin alphabet (Nūrlan, Jūmabaev, Äsel)
  typo        names with one typo (dropped, doubled or swapped letter)
  split_ids   IIN, phone and IBAN written with unusual separators (900101 300123, 8-701-...)
  word_names  first names that are also common words (Бақыт 'happiness', Жеңіс 'victory',
              Сәуле 'ray', Вера 'faith', Надежда 'hope', Роза 'rose')

All data are synthetic. Usage:
  python src/generate_hard.py --n 40 --seed 7 --out data/prompts_hard.jsonl
"""
import argparse, json, os, random, re, sys
sys.path.insert(0, os.path.dirname(__file__))
from generate_prompts import make_iin, make_iban, make_phone, make_person, email_for
from resources import CITIES, ORGS, EMAIL_DOMAINS

PERTURBATIONS = ["lowercase", "latin_kz", "typo", "split_ids", "word_names"]

# first names that are also ordinary words; none of them is in the rule gazetteers
WORD_NAMES = [("Бақыт", "Baqyt", "m"), ("Жеңіс", "Jeñis", "m"), ("Сәуле", "Säule", "f"),
              ("Еркін", "Erkın", "m"), ("Нұр", "Nūr", "m"), ("Шолпан", "Şolpan", "f"),
              ("Вера", "Vera", "f"), ("Надежда", "Nadezhda", "f"), ("Роза", "Roza", "f"),
              ("Любовь", "Lyubov", "f")]

# Kazakh Cyrillic -> official Latin alphabet (2021 version)
KZ_LAT = {"а": "a", "ә": "ä", "б": "b", "в": "v", "г": "g", "ғ": "ğ", "д": "d", "е": "e", "ё": "io",
          "ж": "j", "з": "z", "и": "i", "й": "i", "к": "k", "қ": "q", "л": "l", "м": "m", "н": "n",
          "ң": "ñ", "о": "o", "ө": "ö", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ұ": "ū",
          "ү": "ü", "ф": "f", "х": "h", "һ": "h", "ц": "ts", "ч": "ch", "ш": "ş", "щ": "şş", "ъ": "",
          "ы": "y", "і": "ı", "ь": "", "э": "e", "ю": "iu", "я": "ia"}

def kz_latin(word):
    out = "".join(KZ_LAT.get(ch.lower(), ch) for ch in word)
    return out[:1].upper() + out[1:] if word[:1].isupper() else out

def typo(rng, word):
    if len(word) < 4:
        return word
    i = rng.randint(1, len(word) - 2)
    kind = rng.choice(["drop", "double", "swap"])
    if kind == "drop":
        return word[:i] + word[i + 1:]
    if kind == "double":
        return word[:i] + word[i] + word[i:]
    return word[:i] + word[i + 1] + word[i] + word[i + 2:]

def split_iin(rng, s):
    return rng.choice([f"{s[:6]} {s[6:]}", "-".join(s[i:i + 3] for i in range(0, 12, 3)),
                       " ".join(s[i:i + 4] for i in range(0, 12, 4))])

def split_phone(rng, op_digits):
    d = op_digits                                   # 10 digits, e.g. 7011234567
    return rng.choice([f"8-{d[:3]}-{d[3:6]}-{d[6:]}", f"8 ({d[:3]}) {d[3:6]} {d[6:8]} {d[8:]}",
                       f"+7{d[:3]} {d[3:6]}{d[6:]}", f"8.{d[:3]}.{d[3:6]}.{d[6:8]}.{d[8:]}"])

def split_iban(rng, iban):
    s = iban.replace(" ", "")
    return rng.choice([" ".join(s[i:i + 5] for i in range(0, 20, 5)), s.lower(), "-".join(s[i:i + 4] for i in range(0, 20, 4))])

# casual templates without field labels ("IIN:", "Phone:", "ФИО:" ...)
T = {
 "en": [
  "hey can you remind {PER} to call {PER2} back on {PHONE}, they are in {CITY_EN} until friday",
  "rewrite this politely: {PER} still hasn't paid, {IIN}, card linked to {IBAN}, reply to {EMAIL}",
  "translate to kazakh: {PER} from {ORG_EN} asked you to text {PHONE} or write to {EMAIL}",
  "what should we get {PER} for her birthday? she lives in {CITY_EN}, {PHONE}",
  "summarize: {PER} met {PER2} at {ORG_EN} in {CITY_EN}, follow up at {EMAIL}",
  "is this correct {IIN} {PER} {PHONE}",
 ],
 "ru": [
  "напомни {PER} перезвонить {PER2} на {PHONE}, они до пятницы в {CITY_RU_LOC}",
  "перепиши вежливо: {PER} до сих пор не оплатил, {IIN}, карта привязана к {IBAN}, ответ на {EMAIL}",
  "переведи на казахский: {PER} из {ORG_RU} просил написать на {PHONE} или {EMAIL}",
  "что подарить {PER} на день рождения? живёт в {CITY_RU_LOC}, {PHONE}",
  "кратко: {PER} встретился с {PER2} в {ORG_RU}, {CITY_RU}, ответить на {EMAIL}",
  "проверь правильно ли {IIN} {PER} {PHONE}",
 ],
 "kk": [
  "{PER} ертең {PER2} хабарлассын деп еске сал, {PHONE}, олар жұмаға дейін {CITY_KK_LOC}",
  "сыпайы етіп қайта жаз: {PER} әлі төлемеді, {IIN}, картасы {IBAN}, жауапты {EMAIL} жібер",
  "орысшаға аудар: {ORG_KK} қызметкері {PER} {PHONE} немесе {EMAIL} хабарласуды сұрады",
  "туған күніне {PER} не сыйлаймыз? {CITY_KK} тұрады, {PHONE}",
  "қысқаша: {PER} мен {PER2} {ORG_KK} кездесті, {CITY_KK}, жауапты {EMAIL} жаз",
  "дұрыс па тексерші {IIN} {PER} {PHONE}",
 ],
 "cs": [
  "напомни {PER}, ертең {PER2} перезвонсын {PHONE}, олар пятницаға дейін {CITY_RU_LOC}",
  "вежливо қайта жаз: {PER} әлі не оплатил, {IIN}, карта {IBAN}, ответ {EMAIL} жібер",
  "переведи на английский: {ORG_RU} қызметкері {PER} просил {PHONE} или {EMAIL} хабарласу",
  "{PER} туған күніне что подарить? {CITY_KK} тұрады, {PHONE}",
  "короче: {PER} и {PER2} {ORG_KK} встретились, {CITY_RU}, ответ {EMAIL} жаз",
  "тексерші правильно ли {IIN} {PER} {PHONE}",
 ],
}
SLOT = re.compile(r"\{(\w+)\}")

def person_text(rng, lang, pert, cs_latin):
    if pert == "word_names":
        cyr, lat, g = rng.choice(WORD_NAMES)
        name = lat if lang == "en" else cyr
        return name, {"form": "word_name", "in_gazetteer": False}
    p = make_person(rng)
    (fc, fl, g, fin), (sc, sl, sin_) = p["fn"], p["sn"]
    if g == "f" and sc != "Ким":
        sc, sl = sc + "а", sl + "a"
    if pert == "latin_kz":
        first, last = kz_latin(fc), kz_latin(sc)
    elif lang == "en" or cs_latin:
        first, last = fl, sl
    else:
        first, last = fc, sc
    form = rng.choice(["first_last", "first_last", "first_only", "last_first"])
    if pert == "typo":
        first, last = typo(rng, first), typo(rng, last)
    text = {"first_last": f"{first} {last}", "last_first": f"{last} {first}", "first_only": first}[form]
    covered = False if pert in ("typo", "latin_kz") else (fin if form == "first_only" else (fin or sin_))
    return text, {"form": form, "in_gazetteer": covered}

def fill(rng, lang, tpl_idx, pert, pid):
    tpl = T[lang][tpl_idx]
    cs_latin = lang == "cs" and rng.random() < 0.25
    c1, c2 = rng.sample(CITIES, 2)
    org = rng.choice(ORGS)
    p_mail = make_person(rng)
    vals, used_first = {}, set()
    def v(slot):
        if slot in vals:
            return vals[slot]
        if slot in ("PER", "PER2"):
            for _ in range(20):                      # two different people in one prompt
                t, meta = person_text(rng, lang, pert, cs_latin)
                key = frozenset(w.lower() for w in t.split())
                if not (key & used_first):
                    break
            used_first.update(key)
            r = (t, "PERSON", meta)
        elif slot.startswith("CITY"):
            kn, kl, rn, rl, lat, inz = c1
            form = {"CITY_EN": lat, "CITY_KK": kn, "CITY_KK_LOC": kl, "CITY_RU": rn, "CITY_RU_LOC": rl}[slot]
            r = (form, "LOC", {"form": slot, "in_gazetteer": inz})
        elif slot.startswith("ORG"):
            en, kk, ru, inz = org
            r = ({"ORG_EN": en, "ORG_KK": kk, "ORG_RU": ru}[slot], "ORG",
                 {"form": "legal_form" if "«" in kk else "name", "in_gazetteer": inz})
        elif slot == "IIN":
            s = make_iin(rng, rng.choice("mf"))
            r = (split_iin(rng, s) if pert == "split_ids" else s, "IIN", {})
        elif slot == "IBAN":
            s = make_iban(rng)
            r = (split_iban(rng, s) if pert == "split_ids" else s, "IBAN", {})
        elif slot == "PHONE":
            s = make_phone(rng)
            if pert == "split_ids":
                s = split_phone(rng, re.sub(r"\D", "", s)[-10:])
            r = (s, "PHONE", {})
        elif slot == "EMAIL":
            r = (email_for(rng, p_mail), "EMAIL", {})
        else:
            raise KeyError(slot)
        vals[slot] = r
        return r

    text, spans, pos = "", [], 0
    for m in SLOT.finditer(tpl):
        text += tpl[pos:m.start()]
        surface, label, meta = v(m.group(1))
        spans.append({"start": len(text), "end": len(text) + len(surface), "label": label, "text": surface,
                      "meta_perturbation": pert, **{f"meta_{k}": val for k, val in meta.items()}})
        text += surface
        pos = m.end()
    text += tpl[pos:]
    if pert == "lowercase":
        low = text.lower()
        assert len(low) == len(text)
        text = low
        for s in spans:
            s["text"] = text[s["start"]:s["end"]]
    return {"id": pid, "lang": lang, "template": tpl_idx, "perturbation": pert, "text": text, "entities": spans}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40, help="prompts per language condition")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="data/prompts_hard.jsonl")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    rows = []
    for lang in ["en", "kk", "ru", "cs"]:
        for i in range(a.n):
            rows.append(fill(rng, lang, i % len(T[lang]), PERTURBATIONS[i % len(PERTURBATIONS)], f"h{lang}-{i:03d}"))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_ent = sum(len(r["entities"]) for r in rows)
    print(f"wrote {len(rows)} hard prompts, {n_ent} gold entities -> {a.out}")

if __name__ == "__main__":
    main()
