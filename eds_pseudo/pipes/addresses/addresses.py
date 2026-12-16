from spacy.tokens import Doc

from edsnlp import registry
from edsnlp.core import PipelineProtocol
from edsnlp.matchers.regex import RegexMatcher
from edsnlp.pipes.base import BaseNERComponent, SpanSetterArg
from edsnlp.utils.filter import filter_spans

from .patterns import address_patterns


@registry.factory.register("eds_pseudo.addresses")
class PseudonymisationAddresses(BaseNERComponent):
    """
    The `eds_pseudo.addresses` component of the rules, which matches street addresses with the regexes of
    `patterns.py` and also writes the zip code and the city found inside an address as `ZIP` and `VILLE` spans
    """

    def __init__(
        self,
        nlp: PipelineProtocol,
        name: str,
        *,
        attr: str = "NORM",
        span_setter: SpanSetterArg = {
            "ents": True,  # base filtered span group
            "pseudo-rb": True,  # base unfiltered span group
            "*": True,  # one group per label, e.g. the `VILLE` spans in doc.spans["VILLE"]
        },
    ):
        super().__init__(nlp, name, span_setter=span_setter)

        self.regex_matcher = RegexMatcher(attr=attr)
        self.regex_matcher.build_patterns({"ADRESSE": address_patterns})

    def __call__(self, doc: Doc) -> Doc:
        # Since the regexes are loose, we only keep a match with a number and a street in capitals, a number with a zip
        # code and a city, or a street piece next to a zip code, a city or a trigger such as "Adresse :" (`gd` only
        # holds the groups that matched)
        matches = []
        for span, gd in self.regex_matcher.match_with_groupdict_as_spans(doc):
            groups = gd.keys()
            street_piece = "STREET_PIECE" in groups or groups >= {"NUMERO", "LOWER_STREET_PIECE"}
            if (
                groups >= {"NUMERO", "UPPER_STREET"}
                or groups >= {"NUMERO", "ZIP", "VILLE"}
                or (groups & {"ZIP", "VILLE", "TRIGGER"} and street_piece)
            ):
                matches.append((span, gd))
        matches = filter_spans(matches)
        cities = [gd["VILLE"] for _, gd in matches if "VILLE" in gd]
        zip_codes = [gd["ZIP"] for _, gd in matches if "ZIP" in gd]
        return self.set_spans(doc, [*(span for span, _ in matches), *cities, *zip_codes])
