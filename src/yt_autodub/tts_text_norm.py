from __future__ import annotations

import re

_PCT_RE = re.compile(r"(?<![A-Za-z0-9_])(\d+(?:\.\d+)?)%")
_TIME_RE = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)")
_DEC_RE = re.compile(r"(?<![A-Za-z0-9_])(\d+)\.(\d+)(?![A-Za-z0-9_])")
_INT_RE = re.compile(r"(?<![A-Za-z0-9_])(\d{1,3}(?:,\d{3})+|\d+)(?![A-Za-z0-9_])")


def _vi_under_1000(n: int, full_hundreds: bool = False) -> str:
    ones = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]
    h = n // 100
    t = (n % 100) // 10
    u = n % 10
    parts: list[str] = []
    if h > 0 or full_hundreds:
        parts.append(f"{ones[h]} trăm")
        if t == 0 and u > 0:
            parts.append("lẻ")
    if t == 1:
        parts.append("mười")
    elif t > 1:
        parts.append(f"{ones[t]} mươi")
    if u > 0:
        if u == 1 and t > 1:
            parts.append("mốt")
        elif u == 5 and t >= 1:
            parts.append("lăm")
        elif u == 4 and t > 1:
            parts.append("tư")
        else:
            parts.append(ones[u])
    return " ".join(parts) if parts else ones[0]


def _int_to_vi(n: int) -> str:
    if n == 0:
        return "không"
    units = ["", "nghìn", "triệu", "tỷ"]
    groups: list[int] = []
    while n > 0:
        groups.append(n % 1000)
        n //= 1000
    parts: list[str] = []
    for i in range(len(groups) - 1, -1, -1):
        g = groups[i]
        if g == 0:
            continue
        full = i < len(groups) - 1
        chunk = _vi_under_1000(g, full_hundreds=full)
        if units[i]:
            chunk = f"{chunk} {units[i]}"
        parts.append(chunk)
    return " ".join(parts)


def _int_to_th(n: int) -> str:
    if n == 0:
        return "ศูนย์"
    digits = ["ศูนย์", "หนึ่ง", "สอง", "สาม", "สี่", "ห้า", "หก", "เจ็ด", "แปด", "เก้า"]
    places = ["", "สิบ", "ร้อย", "พัน", "หมื่น", "แสน", "ล้าน"]
    if n >= 1_000_000:
        hi, lo = divmod(n, 1_000_000)
        return _int_to_th(hi) + "ล้าน" + (_int_to_th(lo) if lo else "")
    s = str(n)
    length = len(s)
    out: list[str] = []
    for idx, ch in enumerate(s):
        d = int(ch)
        pos = length - idx - 1
        if d == 0:
            continue
        if pos == 1 and d == 1:
            out.append("สิบ")
        elif pos == 1 and d == 2:
            out.append("ยี่สิบ")
        elif pos == 0 and d == 1 and length > 1:
            out.append("เอ็ด")
        else:
            out.append(digits[d] + places[pos])
    return "".join(out)


def _int_to_en(n: int) -> str:
    if n == 0:
        return "zero"
    ones = ["", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
            "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
    tens = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]

    def _under_1000(v: int) -> str:
        res: list[str] = []
        if v >= 100:
            res.append(ones[v // 100] + " hundred")
            v %= 100
        if v >= 20:
            res.append(tens[v // 10] + (" " + ones[v % 10] if v % 10 else ""))
        elif v > 0:
            res.append(ones[v])
        return " ".join(res)

    scales = ["", "thousand", "million", "billion"]
    parts: list[str] = []
    idx = 0
    while n > 0:
        n, rem = divmod(n, 1000)
        if rem:
            chunk = _under_1000(rem)
            parts.append(f"{chunk} {scales[idx]}".strip())
        idx += 1
    return " ".join(reversed(parts))


def _int_to_es(n: int) -> str:
    if n == 0:
        return "cero"
    if n < 0:
        return "menos " + _int_to_es(-n)
    ones = ["", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve",
            "diez", "once", "doce", "trece", "catorce", "quince", "dieciséis", "diecisiete", "dieciocho", "diecinueve",
            "veinte", "veintiuno", "veintidós", "veintitrés", "veinticuatro", "veinticinco", "veintiséis", "veintisiete", "veintiocho", "veintinueve"]
    tens = ["", "", "", "treinta", "cuarenta", "cincuenta", "sesenta", "setenta", "ochenta", "noventa"]
    hundreds = ["", "ciento", "doscientos", "trescientos", "cuatrocientos", "quinientos", "seiscientos", "setecientos", "ochocientos", "novecientos"]

    def _under_1000(v: int) -> str:
        if v == 100:
            return "cien"
        res: list[str] = []
        if v >= 100:
            res.append(hundreds[v // 100])
            v %= 100
        if v >= 30:
            t = tens[v // 10]
            res.append(f"{t} y {ones[v % 10]}" if v % 10 else t)
        elif v > 0:
            res.append(ones[v])
        return " ".join(res)

    if n >= 1_000_000:
        hi, lo = divmod(n, 1_000_000)
        head = "un millón" if hi == 1 else f"{_int_to_es(hi)} millones"
        return f"{head} {_int_to_es(lo)}".strip() if lo else head
    if n >= 1000:
        hi, lo = divmod(n, 1000)
        head = "mil" if hi == 1 else f"{_under_1000(hi)} mil"
        return f"{head} {_under_1000(lo)}".strip() if lo else head
    return _under_1000(n)


def _int_to_cjk(n: int, digits: list[str], ten: str, hundred: str, thousand: str, ten_thousand: str) -> str:
    if n == 0:
        return digits[0]
    if n >= 10000:
        hi, lo = divmod(n, 10000)
        head = ("" if hi == 1 and ten_thousand == "万" else _int_to_cjk(hi, digits, ten, hundred, thousand, ten_thousand)) + ten_thousand
        return head + (_int_to_cjk(lo, digits, ten, hundred, thousand, ten_thousand) if lo else "")
    parts: list[str] = []
    for unit, sym in ((1000, thousand), (100, hundred), (10, ten)):
        d, n = divmod(n, unit)
        if d:
            parts.append((digits[d] if d > 1 else "") + sym)
    if n:
        parts.append(digits[n])
    return "".join(parts)


def _int_to_id(n: int) -> str:
    if n == 0:
        return "nol"
    ones = ["", "satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "delapan", "sembilan"]
    if n < 10:
        return ones[n]
    if n == 10:
        return "sepuluh"
    if n == 11:
        return "sebelas"
    if n < 20:
        return f"{ones[n - 10]} belas"
    if n < 100:
        return f"{ones[n // 10]} puluh" + (f" {ones[n % 10]}" if n % 10 else "")
    if n < 200:
        return "seratus" + (f" {_int_to_id(n % 100)}" if n % 100 else "")
    if n < 1000:
        return f"{ones[n // 100]} ratus" + (f" {_int_to_id(n % 100)}" if n % 100 else "")
    if n < 2000:
        return "seribu" + (f" {_int_to_id(n % 1000)}" if n % 1000 else "")
    if n < 1_000_000:
        return f"{_int_to_id(n // 1000)} ribu" + (f" {_int_to_id(n % 1000)}" if n % 1000 else "")
    return str(n)


_CONVERTERS = {
    "vi": (_int_to_vi, "phẩy", "phần trăm", "giờ"),
    "th": (_int_to_th, "จุด", "เปอร์เซ็นต์", "นาฬิกา"),
    "en": (_int_to_en, "point", "percent", ":"),
    "es": (_int_to_es, "punto", "por ciento", ":"),
    "ja": (lambda n: _int_to_cjk(n, ["ゼロ", "一", "二", "三", "四", "五", "六", "七", "八", "九"], "十", "百", "千", "万"), "点", "パーセント", "時"),
    "ko": (lambda n: _int_to_cjk(n, ["영", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구"], "십", "백", "천", "만"), "점", "퍼센트", "시"),
    "zh": (lambda n: _int_to_cjk(n, ["零", "一", "二", "三", "四", "五", "六", "七", "八", "九"], "十", "百", "千", "万"), "点", "百分之", "点"),
    "id": (_int_to_id, "koma", "persen", ":"),
}


def normalize_tts_numbers(text: str, lang_code: str) -> str:
    """Convert Arabic numerals in TTS text to spoken target-language words so cross-lingual TTS never reads digits in Chinese."""
    code = (lang_code or "").lower().split("-")[0]
    if code not in _CONVERTERS or not text:
        return text

    conv, dec_word, pct_word, time_word = _CONVERTERS[code]

    def _num_str(raw: str) -> str:
        clean = raw.replace(",", "")
        if "." in clean:
            a, b = clean.split(".", 1)
            return f"{conv(int(a))} {dec_word} {' '.join(conv(int(ch)) for ch in b)}"
        return conv(int(clean))

    out = _PCT_RE.sub(lambda m: f"{_num_str(m.group(1))} {pct_word}", text)
    if time_word != ":":
        out = _TIME_RE.sub(lambda m: f"{conv(int(m.group(1)))} {time_word} {conv(int(m.group(2)))}", out)
    out = _DEC_RE.sub(lambda m: f"{conv(int(m.group(1)))} {dec_word} {' '.join(conv(int(ch)) for ch in m.group(2))}", out)
    out = _INT_RE.sub(lambda m: conv(int(m.group(1).replace(",", ""))), out)
    return out
