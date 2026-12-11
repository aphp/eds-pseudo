import hashlib
import re
import unicodedata


def text_hash(text: str) -> str:
    """
    Hash a text after collapsing spaces, casing and Unicode variants, so that " Alice  " and "alice" get the same hash.
    `prepare-data` compares these hashes to keep test texts out of train and dev, and uses one as the group of a
    record that has no group field, so the hash also ends up in the `group_id` of the prepared files
    """
    normalized = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip().casefold()
    return hashlib.sha256(normalized.encode()).hexdigest()
