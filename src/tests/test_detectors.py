"""Unit tests for validators and detectors. Run: python src/tests/test_detectors.py  (or python -m pytest -q src/tests)"""
import os, sys, random
_here = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(_here, ".."), os.path.join(_here, "..", "src")):   # works from tests/ or src/tests/
    if os.path.exists(os.path.join(_p, "detectors.py")):
        sys.path.insert(0, _p)
from generate_prompts import make_iin, make_iban, make_invalid_12
from detectors import valid_iin, valid_iban, RuleDetector, HybridDetector

def test_generated_iins_are_valid():
    rng = random.Random(1)
    assert all(valid_iin(make_iin(rng, g)) for g in "mf" * 200)

def test_invalid_12_digit_numbers_rejected():
    rng = random.Random(2)
    assert not any(valid_iin(make_invalid_12(rng)) for _ in range(400))

def test_iban_checksum():
    rng = random.Random(3)
    assert all(valid_iban(make_iban(rng)) for _ in range(200))
    assert not valid_iban("KZ00 1234 5678 9012 3456")       # wrong check digits

def test_rule_detector_structured():
    r = RuleDetector()
    rng = random.Random(4)
    iin, iban = make_iin(rng, "f"), make_iban(rng)
    text = f"ИИН {iin}, счёт {iban}, тел. +7 701 123 45 67, a.b@mail.ru, договор № {make_invalid_12(rng)}"
    labels = sorted(s["label"] for s in r.detect(text))
    assert labels == ["EMAIL", "IBAN", "IIN", "PHONE"]

def test_rule_detector_kazakh_city_inflection():
    spans = RuleDetector().detect("Ол Шымкентте тұрады.")
    assert [s["label"] for s in spans] == ["LOC"]

def test_hybrid_keeps_structured_boundaries():
    h = HybridDetector()
    rng = random.Random(5)
    iin = make_iin(rng, "m")
    text = f"ИИН {iin}"
    spans = h.detect(text)
    assert {"start": 4, "end": 16, "label": "IIN"} in spans



def test_hf_detector_span_handling():
    """HFNERDetector without downloading a model: the HF pipeline is replaced by a stub that
    returns aggregated groups the way transformers does (leading space, split sub-words,
    classes outside the taxonomy)."""
    from detectors import HFNERDetector, HybridDetector, RuleDetector
    text = "Клиент Нұрлан Жұмабаев, Астана, 12 мамыр, Қазақтелеком."
    def fake_pipe(t):
        i = t.index
        return [
            {"entity_group": "PERSON", "start": i("Нұрлан") - 1, "end": i("Нұрлан") + 6},   # leading space
            {"entity_group": "PERSON", "start": i("Жұмабаев"), "end": i("Жұмабаев") + 8},   # split group
            {"entity_group": "GPE", "start": i("Астана"), "end": i("Астана") + 6},
            {"entity_group": "DATE", "start": i("12 мамыр"), "end": i("12 мамыр") + 8},     # dropped
            {"entity_group": "ORGANISATION", "start": i("Қазақтелеком"), "end": i("Қазақтелеком") + 12},
        ]
    d = HFNERDetector.__new__(HFNERDetector)
    d.name, d.model, d.pipe, d.dropped = "ner_test", "stub", fake_pipe, {}
    from detectors import HF_MAP
    d.map = HF_MAP
    out = d.detect(text)
    got = [(text[s["start"]:s["end"]], s["label"]) for s in out]
    assert got == [("Нұрлан Жұмабаев", "PERSON"), ("Астана", "LOC"), ("Қазақтелеком", "ORG")], got
    assert d.dropped == {"DATE": 1}
    h = HybridDetector(RuleDetector(), d, name="hybrid_test")
    assert h.name == "hybrid_test" and len(h.detect(text)) >= 3


def test_hybrid_trims_merged_ner_span():
    """Without field labels, NER may merge an IIN and the next name into one span; the hybrid
    must cut the IIN out and keep the name (and drop a leftover that is just an ID label)."""
    from detectors import HybridDetector, RuleDetector
    text = "is this correct 641005354359 ivan 8 705 112 7117"
    class FakeNER:
        def detect(self, t):
            i = t.index("641005354359")
            return [{"start": i, "end": i + len("641005354359 ivan"), "label": "PERSON"}]
    out = HybridDetector(RuleDetector(), FakeNER()).detect(text)
    got = {(text[s["start"]:s["end"]], s["label"]) for s in out}
    assert ("ivan", "PERSON") in got and ("641005354359", "IIN") in got, got
    text2 = "Клиент ИИН 641005354359"
    class FakeNER2:
        def detect(self, t):
            i = t.index("ИИН")
            return [{"start": i, "end": len(t), "label": "PERSON"}]
    out2 = HybridDetector(RuleDetector(), FakeNER2()).detect(text2)
    assert [text2[s["start"]:s["end"]] for s in out2] == ["641005354359"], out2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
