from typing import List

from spacy.tokens import Doc

from edsnlp import registry
from edsnlp.core import PipelineProtocol
from edsnlp.matchers.regex import RegexMatcher
from edsnlp.pipes.base import BaseNERComponent, SpanSetterArg

from .patterns import patterns, person_patterns


@registry.factory.register("eds_pseudo.simple_rules")
class Pseudonymisation(BaseNERComponent):
    """
    The `eds_pseudo.simple_rules` component of the rules, which matches patient (IPP), stay (NDA) and doctor (RPPS)
    identifiers, phone numbers, emails and social security numbers with the regexes of `patterns.py`, and first and
    last names that follow a title such as "Dr" or "Madame", or an initial followed by a last name, e.g. "J. DUPONT"
    """

    def __init__(
        self,
        nlp: PipelineProtocol,
        name: str = None,
        *,
        attr: str = "NORM",
        pattern_keys: List[str] = [*patterns, "PERSON"],
        span_setter: SpanSetterArg = {
            "ents": True,
            "pseudo-rb": True,
            "*": True,
        },
    ):
        super().__init__(nlp, name, span_setter=span_setter)

        assert set(pattern_keys) <= {*patterns, "PERSON"}, f"Unknown pattern keys: {set(pattern_keys) - {*patterns}}"
        self.regex_matcher = RegexMatcher(attr=attr)
        self.regex_matcher.build_patterns({k: v for k, v in patterns.items() if k in pattern_keys})
        self.person_matcher = RegexMatcher(attr="TEXT")
        if "PERSON" in pattern_keys:
            self.person_matcher.build_patterns({"PERSON": person_patterns})

    def __call__(self, doc: Doc) -> Doc:
        matches = list(self.regex_matcher(doc, as_spans=True))
        # A person regex matches a title or an initial with the name, of which we keep the first and last names as
        # PRENOM and NOM spans (each person regex has its own group names, hence the `get`)
        for span, groups in self.person_matcher(doc, as_spans=True, return_groupdict=True):
            first_name = groups.get("FN0") or groups.get("FN1") or groups.get("FN2")
            last_name = groups.get("LN0") or groups.get("LN1") or groups.get("LN2") or groups.get("LN3")
            for value, label in ((first_name, "PRENOM"), (last_name, "NOM")):
                if value is not None:
                    begin = span[0].idx + span.text.index(value)
                    matches.insert(0, doc.char_span(begin, begin + len(value), label, alignment_mode="expand"))
        return self.set_spans(doc, matches)
