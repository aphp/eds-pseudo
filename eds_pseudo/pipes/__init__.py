from spacy.tokens import Doc

from eds_pseudo.converters import DOC_FIELDS

# The pipes read `doc._.context` and `doc._.note_datetime` even on docs that no converter of eds_pseudo built, e.g.
# `nlp("...")`, so we declare the record fields as Doc extensions when the package loads
for extension in DOC_FIELDS:
    if not Doc.has_extension(extension):  # pragma: no cover
        Doc.set_extension(extension, default=None)
