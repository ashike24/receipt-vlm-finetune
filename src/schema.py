"""Target schema, CORD conversion, JSON parsing and value normalisation."""
import json
import re

FIELDS = ("total", "subtotal", "tax")

PROMPT = (
    "Extract the data from this receipt as JSON with exactly this structure:\n"
    '{"total": string or null, "subtotal": string or null, "tax": string or null, '
    '"items": [{"name": string, "price": string}]}\n'
    "Copy the values as printed. Use null for a field that is not on the receipt. "
    "The item price is the line total. Return only the JSON."
)


def _text(value):
    """CORD values are usually strings, sometimes lists of strings."""
    if isinstance(value, list):
        value = " ".join(str(v) for v in value if isinstance(v, (str, int, float)))
    if value is None or isinstance(value, dict):
        return None
    return str(value).strip() or None


def _as_dict(value):
    """Some CORD groups are a list of dicts: the first value of each key wins."""
    if isinstance(value, dict):
        return value
    merged = {}
    if isinstance(value, list):
        for part in value:
            if isinstance(part, dict):
                for key, val in part.items():
                    merged.setdefault(key, val)
    return merged


def _amount_text(value):
    """If a field was annotated more than once, keep the last printed value."""
    if isinstance(value, list):
        value = value[-1] if value else None
    return _text(value)


def to_target(gt_parse):
    """Map a CORD gt_parse object to {total, subtotal, tax, items}."""
    total = _as_dict(gt_parse.get("total"))
    sub = _as_dict(gt_parse.get("sub_total"))
    menu = gt_parse.get("menu") or []
    if isinstance(menu, dict):
        menu = [menu]
    items = []
    for line in menu:
        if not isinstance(line, dict):
            continue
        name = _text(line.get("nm"))
        price = _amount_text(line.get("price"))
        if name and price:  # lines without a price (notes, modifiers) are not items
            items.append({"name": name, "price": price})
    return {
        "total": _amount_text(total.get("total_price")),
        "subtotal": _amount_text(sub.get("subtotal_price")),
        "tax": _amount_text(sub.get("tax_price")),
        "items": items,
    }


def dump(target):
    return json.dumps(target, ensure_ascii=False)


def parse_json(text):
    """Return the JSON object in a model's output, or None if it is not valid.

    A surrounding markdown code fence is allowed; nothing else is repaired.
    """
    text = (text or "").strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.S | re.I)
    if fence:
        text = fence.group(1)
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, RecursionError):
        return None
    return obj if isinstance(obj, dict) else None


def norm_amount(value):
    """'Rp 45,500' / '45.500' / '45500.00' -> '45500'. None if there is no amount."""
    if value is None or isinstance(value, (bool, dict, list)):
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    s = re.sub(r"[^\d.,\-]", "", str(value)).strip(".,")
    if not re.search(r"\d", s):
        return None
    sign = "-" if s.startswith("-") else ""
    s = s.replace("-", "")
    # a final separator followed by 1-2 digits is a decimal part, any other
    # separator is a thousands separator
    m = re.fullmatch(r"(.*?)[.,](\d{1,2})", s)
    whole, frac = (m.group(1), m.group(2).rstrip("0")) if m else (s, "")
    whole = re.sub(r"[.,]", "", whole).lstrip("0") or "0"
    out = whole + ("." + frac if frac else "")
    return out if out == "0" else sign + out


def norm_name(value):
    """Case-insensitive, all whitespace removed."""
    if value is None or isinstance(value, (dict, list)):
        return ""
    return re.sub(r"\s+", "", str(value)).casefold()


def norm_items(obj):
    """List of (name, price) pairs in normalised form."""
    items = obj.get("items") if isinstance(obj, dict) else None
    if not isinstance(items, list):
        return []
    return [
        (norm_name(i.get("name")), norm_amount(i.get("price")))
        for i in items
        if isinstance(i, dict)
    ]
