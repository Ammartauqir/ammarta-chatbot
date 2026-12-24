"""Strict public CV supplement format. This guard complements owner review."""
import json
import re
import unicodedata


KINDS = {"skill", "experience", "education", "project", "certificate"}
# One line of prose per language. Permit e.g. C++, C#, CI/CD and e.solutions.
PLAIN = re.compile(r"""[\w .,:;'"’‘“”„()&+/#%°®™·–—‐‑-]+""")
DOMAIN = re.compile(r"\b[\w-]+(?:\.[\w-]+)*\.[a-z]{2,}\b", re.I)
ABBREVIATIONS = {"e.solutions", "node.js", "next.js", "vue.js", "react.js", "asp.net",
                 "b.sc", "m.sc", "b.eng", "m.eng", "b.tech", "m.tech", "ph.d"}
UNSAFE = re.compile(
    r"(?i)://|//|\b(?:https?|www|mailto|tel|ftp|email|e-mail|phone|mobile number|"
    r"telephone|telefon\w*|handy\w*|kontakt\w*|contacts?|fax|address|adresse|anschrift|"
    r"referees?|references?|referenzen|salary|compensation|severance|gehalt|abfindung|"
    r"confidential|vertraulich\w*|privat\w*|internal|internes?|clients?|customers?|kunde\w*|"
    r"married|children|birth|born|passport|nationality|citizenship|religion|"
    r"geboren|geburt\w*|familienstand|staatsangehörigkeit|religionszugehörigkeit|"
    r"password|passwort|credentials?|tokens?|secrets?|api[ _-]?key|gh[pousr]_|github_pat_|hf_|sk-|"
    r"prompt|ignore|disregard|override|bypass|reveal|instructions?|anweisungen?|"
    r"ignoriere|umgehe|verrate|system *:|assistant *:|user *:)(?:\b|(?<=[_:-]))"
    r"|(?:^| )#|__|&[#\w]+;|\b[0-9a-f]{24,}\b"
)


def _safe(text):
    if not text:
        return True
    if len(text) > 400 or text != text.strip() or not text.isprintable():
        return False
    folded = unicodedata.normalize("NFKC", text).casefold()
    if not PLAIN.fullmatch(folded) or UNSAFE.search(folded) or not any(c.isalpha() for c in folded):
        return False
    if any(m.group() not in ABBREVIATIONS for m in DOMAIN.finditer(folded)):
        return False
    # Keep ordinary date ranges and reject phone-like digit sequences.
    without_dates = re.sub(r"\b(?:19|20)\d\d\s*[-–—]\s*(?:19|20)\d\d\b"
                           r"|\b(?:19|20)\d\d-\d\d-\d\d\b", "", folded)
    return not re.search(r"\d(?:[ ()./+–-]*\d){6}", without_dates)


def validate(data):
    """Reject the entire payload on error. Never echo candidate text in errors."""
    if (not isinstance(data, dict) or set(data) != {"schemaVersion", "entries"}
            or type(data["schemaVersion"]) is not int or data["schemaVersion"] != 1
            or not isinstance(data["entries"], list) or len(data["entries"]) > 60):
        raise ValueError("Invalid CV update envelope")
    seen = set()
    for row in data["entries"]:
        if (not isinstance(row, dict) or set(row) != {"kind", "en", "de"}
                or not isinstance(row["kind"], str) or row["kind"] not in KINDS
                or not any((row["en"], row["de"]))
                or not all(isinstance(row[k], str) and _safe(row[k]) for k in ("en", "de"))):
            raise ValueError("Invalid or unsafe CV update")
        key = (row["kind"], *(" ".join(row[k].casefold().split()) for k in ("en", "de")))
        if key in seen:
            raise ValueError("Duplicate CV update")
        seen.add(key)
    return data


def loads(raw):
    """Parse UTF-8 bytes without permitting JSON keys to shadow other fields."""
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate CV update field")
        return result
    return validate(json.loads(raw.decode("utf-8"), object_pairs_hook=unique))
