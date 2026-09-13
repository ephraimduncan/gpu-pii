from __future__ import annotations

import random
from collections.abc import Iterable
from typing import Any

LABELS = (
    "PERSON",
    "EMAIL",
    "PHONE",
    "ADDRESS",
    "DATE_OF_BIRTH",
    "US_SSN",
    "PAYMENT_CARD",
    "IP_ADDRESS",
)

DEFAULT_SEEDS = {"train": 41041, "validation": 52051, "test": 63067}

_NAMES = {
    "train": ("José Rivera", "Zoë O'Neil", "Amina Okafor", "Renée Dubois", "Søren Hale", "李 Mei", "Anne-Marie Cole"),
    "validation": ("Łukasz Nowak", "Chloë Martin", "Núria Soler", "İpek Kaya", "Māia Reed"),
    "test": ("Dvořák Lin", "Noémie Laurent", "Óscar Núñez", "Saša Petrović", "Ji-Woo Park"),
}
_DOMAINS = {
    "train": ("mail.train.example", "notice.train.example"),
    "validation": ("inbox.validation.example", "forms.validation.example"),
    "test": ("post.test.example", "alerts.test.example"),
}
_STREETS = {
    "train": (("Example Way", "Fictional, OR", "00010"), ("Sample Avenue", "Demo, NY", "00011")),
    "validation": (("Validation Lane", "Testville, CA", "00020"), ("Review Road", "Mock City, TX", "00021")),
    "test": (("Benchmark Boulevard", "Trial, WA", "00030"), ("Evaluation Street", "Fixture, IL", "00031")),
}
_FIELDS = {
    "PERSON": "full name",
    "EMAIL": "email address",
    "PHONE": "phone number",
    "ADDRESS": "street address",
    "DATE_OF_BIRTH": "date of birth",
    "US_SSN": "US Social Security number",
    "PAYMENT_CARD": "payment card number",
    "IP_ADDRESS": "IP address",
}
_FAMILY_NAMES = {
    "train": ("case-prose", "intake-form", "support-chat", "profile-json", "service-log"),
    "validation": ("review-prose", "quality-form", "auditor-chat", "change-json", "audit-log"),
    "test": ("benchmark-prose", "test-form", "operator-chat", "event-json", "gateway-log"),
}


def generate_split(split: str, count: int, seed: int | None = None) -> list[dict[str, Any]]:
    """Return deterministic safe synthetic records for one isolated split."""
    if split not in DEFAULT_SEEDS:
        raise ValueError(f"unknown split: {split}")
    if count < 0:
        raise ValueError("count must not be negative")

    rng = random.Random(DEFAULT_SEEDS[split] if seed is None else seed)
    records: list[dict[str, Any]] = []
    texts: set[str] = set()
    index = 0
    while len(records) < count:
        family_index = index % len(_FAMILY_NAMES[split])
        nonce = f"{split[0]}{index:06d}-{rng.randrange(1_000_000):06d}"
        if index % 7 == 0:
            parts = _negative_parts(split, family_index, nonce, index)
        else:
            label = LABELS[index % len(LABELS)]
            entities = [(label, _entity(split, label, index, rng))]
            if index % 5 == 0:
                second = LABELS[(index + 3) % len(LABELS)]
                entities.append((second, _entity(split, second, index + 10_000, rng)))
            parts = _positive_parts(split, family_index, nonce, entities)
        text, spans = _render(parts)
        index += 1
        if text in texts:
            continue
        texts.add(text)
        family = _FAMILY_NAMES[split][family_index]
        records.append(
            {
                "id": f"generated-{split}-{len(records):06d}",
                "source": f"generated/{split}",
                "text": text,
                "spans": spans,
                "ignore": [],
                "group": f"generated:{split}:{family}",
            }
        )
    return records


def augment_training(count: int, seed: int) -> list[dict[str, Any]]:
    """Build independent training examples with varied context and distractors."""
    rng = random.Random(seed)
    context_rng = random.Random(seed + 3)
    cues = {
        "PERSON": ("Name", "Attendee", "Patient", "Signed by", "Author", "Contact person", "Recipient"),
        "EMAIL": ("Email", "Mailbox", "Reply to", "Send mail to", "Contact", "E-mail", "To"),
        "PHONE": ("Telephone", "Call", "Mobile", "Fax", "Reach us at", "Phone", "Callback"),
        "ADDRESS": ("Address", "Deliver to", "Residence", "Ship to", "Located at", "Mailing address"),
        "DATE_OF_BIRTH": ("DOB", "Born on", "Birth date", "Birthday", "Date of birth", "Birthdate"),
        "US_SSN": ("SSN", "Social security", "Social Security number", "US SSN", "Taxpayer SSN"),
        "PAYMENT_CARD": ("Card", "Pay with", "Credit card", "Debit card", "Card number", "Payment"),
        "IP_ADDRESS": ("IP", "Host", "Client address", "Remote peer", "Server", "Connected from"),
    }
    records = []
    for index in range(count):
        label = rng.choice(LABELS)
        value = _entity("train", label, index + 100_000, rng)
        if label == "PERSON":
            first = rng.choice(("Alina", "Benoît", "Celia", "Darius", "Elise", "Farid", "Greta", "Hugo", "Inès", "Jules"))
            last = rng.choice(("Mercer", "Valdez", "Bernal", "Rossi", "Tanner", "Klein", "Navarro", "Leclerc", "O'Leary", "D'Amico"))
            value = first + rng.choice((" ", " Q. ", " de ", "-")) + last
            value = value.replace("'", rng.choice(("'", "’", "ʼ")))
        elif label == "EMAIL":
            local = rng.choice(("help", "billing", "mail", "team", "office", "info", f"member{index}", f"case.{index}"))
            local += rng.choice(("", "+archive", "_desk", "-notes"))
            domain = rng.choice(("sample.example", "mail.example.org", "training.example.net"))
            at, dot = rng.choice((("@", "."), (" [at] ", " [dot] "), (" at ", " dot "), ("(at)", "(dot)"), (" AT ", " DOT ")))
            value = local + at + domain.replace(".", dot)
        elif label == "PHONE" and rng.random() < 0.5:
            value = rng.choice((f"+44 1632 960{index % 1000:03d}", f"+61 2 5550 {index % 10000:04d}", f"+1-212-555-{index % 100:04d}"))
        elif label == "PAYMENT_CARD":
            length = rng.choice((15, 16))
            prefix = rng.choice(("34", "37")) if length == 15 else rng.choice(("41", "51", "60"))
            body = prefix + "".join(str(rng.randrange(10)) for _ in range(length - 3))
            number = body + str((_luhn_digit(body) + 1) % 10)
            if length == 15:
                value = rng.choice((number, f"{number[:4]} {number[4:10]} {number[10:]}"))
            else:
                sep = rng.choice(("", " ", "-"))
                value = sep.join(number[i:i + 4] for i in range(0, 16, 4))
        elif label == "IP_ADDRESS" and rng.random() < 0.5:
            value = rng.choice((f"2001:db8:{rng.randrange(65536):x}::{rng.randrange(65536):x}",
                                f"fe80::{rng.randrange(65536):x}:{rng.randrange(65536):x}",
                                f"::ffff:192.0.2.{rng.randrange(1, 255)}", "::1"))
        cue = rng.choice(cues[label])
        if rng.random() < 0.2:
            cue = cue.lower()
        elif rng.random() < 0.2:
            cue = cue.upper()
        form = rng.randrange(6)
        if form == 0:
            parts = [cue + ": ", (label, value), "."]
        elif form == 1:
            parts = [cue + " = '", (label, value), "'"]
        elif form == 2:
            parts = ['{"' + cue.replace(" ", "_") + '":"', (label, value), '"}']
        elif form == 3:
            parts = ["Please record the " + cue.lower() + " as ", (label, value), ". Thank you."]
        elif form == 4:
            parts = [cue + "?\r\n> ", (label, value), "\r\nConfirmed."]
        else:
            parts = [cue + "\t", (label, value), "\tverified"]
        if label == "IP_ADDRESS" and rng.random() < 0.6:
            parts = [cue + "=[", (label, value), f"]:{rng.choice((80, 443, 8080))}"]
            if rng.random() < 0.5:
                parts = [cue + " ", (label, value), f"/{rng.choice((16, 24, 64, 128))}"]
        date = f"{rng.randrange(1950, 2030)}-{rng.randrange(1, 13):02d}-{rng.randrange(1, 28):02d}"
        city = rng.choice(("Madrid", "Berlin", "Dublin", "Lima", "Tokyo", "Accra", "Vienna"))
        project = rng.choice(("Silver Orchard", "Blue Harbor", "Golden Summit", "Red Willow", "Cedar Engine"))
        mac = ":".join(f"{rng.randrange(256):02x}" for _ in range(6))
        negatives = (
            f"The appointment date is {date}. The meeting takes place in {city}.",
            f"Release date: {date}. Version: {rng.randrange(10)}.{rng.randrange(10)}.{rng.randrange(100)}.",
            f"MAC address: {mac}. Hardware inventory only.",
            f"Website: https://www.sample{index}.example/docs. No mailbox was supplied.",
            f"Project {project} ships next month. This is a product name, not a person.",
            f"Invoice number: {rng.randrange(10**8, 10**9)}. Total: ${rng.randrange(1000)}.99.",
            f"Office city: {city}. Country: example. No street address is listed.",
            f"Order date={date}; expiry=09/28; cvv={rng.randrange(100, 1000)}.",
        )
        distractor = rng.choice(negatives)
        if rng.random() < 0.3:
            parts = [distractor]
        elif rng.random() < 0.5:
            parts = [distractor, rng.choice(("\n", " ", "\r\n", "\t"))] + parts
        else:
            parts += [rng.choice(("\n", " ", "\r\n", "\t")), distractor]
        if context_rng.random() < 0.125:
            prefix = (context_rng.choice(negatives) + "\n") * context_rng.randint(8, 64)
            suffix = ("\n" + context_rng.choice(negatives)) * context_rng.randint(8, 64)
            parts = [prefix] + parts + [suffix]
        text, spans = _render(parts)
        records.append({"id": f"augmented-train-{index:06d}", "source": "generated/train", "text": text,
                        "spans": spans, "ignore": [], "group": f"generated:train:augmented-{form}"})
    return records


def mix_training(records: list[dict[str, Any]], count: int, seed: int) -> list[dict[str, Any]]:
    """Replace public-context entities with training values without changing ignored text."""
    if count == 0:
        return []
    rng = random.Random(seed)
    values = {label: set() for label in LABELS}
    parents = []
    for record in records:
        eligible = [span for span in record["spans"] if all(
            span["end"] <= masked["start"] or span["start"] >= masked["end"]
            for masked in record["ignore"])]
        for span in eligible:
            values[span["label"]].add(record["text"][span["start"]:span["end"]])
        if record["source"] == "nemotron-pii/train" and eligible:
            parents.append((record, eligible))
    pools = {label: sorted(items) for label, items in values.items()}
    mixed = []
    for index in range(count):
        record, eligible = rng.choice(parents)
        parts, shifts = [], []
        cursor = 0
        for span in sorted(record["spans"], key=lambda span: span["start"]):
            value = record["text"][span["start"]:span["end"]]
            if span in eligible and rng.random() < 0.8:
                value = rng.choice(pools[span["label"]])
            parts.extend((record["text"][cursor:span["start"]], (span["label"], value)))
            shifts.append((span["end"], len(value) - (span["end"] - span["start"])))
            cursor = span["end"]
        parts.append(record["text"][cursor:])
        text, spans = _render(parts)
        ignore = [{key: pos + sum(delta for end, delta in shifts if end <= pos)
                   for key, pos in masked.items()} for masked in record["ignore"]]
        mixed.append({**record, "id": f"mixed-train-{index:06d}", "text": text,
                      "spans": spans, "ignore": ignore})
    return mixed


def _render(parts: Iterable[str | tuple[str, str]]) -> tuple[str, list[dict[str, Any]]]:
    chunks: list[str] = []
    spans: list[dict[str, Any]] = []
    size = 0
    for part in parts:
        if isinstance(part, str):
            value = part
        else:
            label, value = part
            spans.append({"start": size, "end": size + len(value), "label": label})
        chunks.append(value)
        size += len(value)
    return "".join(chunks), spans


def _positive_parts(
    split: str,
    family: int,
    nonce: str,
    entities: list[tuple[str, str]],
) -> list[str | tuple[str, str]]:
    label, value = entities[0]
    field = _FIELDS[label]
    more = entities[1:]
    if family == 0:
        lead = {
            "train": f"Synthetic case {nonce}. The customer's {field} is ",
            "validation": f"Review sample {nonce} lists the applicant's {field} as ",
            "test": f"Benchmark note {nonce} records the member's {field}: ",
        }[split]
        parts: list[str | tuple[str, str]] = [lead, (label, value)]
        for other_label, other_value in more:
            parts += [f". The linked {_FIELDS[other_label]} is ", (other_label, other_value)]
        return parts + [". The meeting date is 2026-04-18 in Seattle, and the amount is $48.20."]

    if family == 1:
        title = {"train": "SYNTHETIC INTAKE", "validation": "QUALITY REVIEW", "test": "TEST SUBMISSION"}[split]
        parts = [f"{title} {nonce}\n{field}: ", (label, value)]
        for other_label, other_value in more:
            parts += [f"\n{_FIELDS[other_label]}: ", (other_label, other_value)]
        return parts + ["\nOffice city: Portland\nCase ID: ZX-2048\nExpiration: 08/29\nSecurity code: 123"]

    if family == 2:
        asker = {"train": "agent", "validation": "reviewer", "test": "operator"}[split]
        answerer = {"train": "customer", "validation": "applicant", "test": "tester"}[split]
        parts = [f"{asker}> For synthetic record {nonce}, send your {field}.\n{answerer}> ", (label, value)]
        for other_label, other_value in more:
            parts += [f"\n{asker}> Also send your {_FIELDS[other_label]}.\n{answerer}> ", (other_label, other_value)]
        return parts + ["\nagent> The appointment is on May 6, 2027. Reference ID 773991 is not an SSN."]

    if family == 3:
        key = field.lower().replace(" ", "_")
        clean = value.replace("\n", ", ")
        prefix = {
            "train": f'{{"kind":"profile_update","synthetic_ref":"{nonce}","{key}":"',
            "validation": f'{{"review_ref":"{nonce}","change":{{"{key}":"',
            "test": f'{{"fixture":"{nonce}","payload":{{"{key}":"',
        }[split]
        suffix = {"train": '","renewal":"2028-09"}', "validation": '"},"amount":72.40}', "test": '"},"city":"Austin"}'}[split]
        return [prefix, (label, clean), suffix]

    key = field.upper().replace(" ", "_")
    prefix = {
        "train": f"2026-01-12T10:04:00Z INFO ref={nonce} {key}=\"",
        "validation": f"AUDIT|2026-02-13|ref={nonce}|{key}=\"",
        "test": f"gateway ts=2026-03-14T08:00:00Z fixture={nonce} {key}=\"",
    }[split]
    return [prefix, (label, value.replace("\n", " | ")), '" status=synthetic request_id=887120']


def _negative_parts(split: str, family: int, nonce: str, index: int) -> list[str]:
    date = f"202{index % 10}-0{index % 9 + 1}-{index % 27 + 1:02d}"
    amount = f"${index % 900 + 10}.{index % 100:02d}"
    generic_id = f"JOB-{split[0].upper()}{index + 700000}"
    city = {"train": "Portland", "validation": "Austin", "test": "Seattle"}[split]
    if family == 0:
        return [f"Synthetic record {nonce} was reviewed on {date} in {city}. The amount was {amount}; the job ID was {generic_id}."]
    if family == 1:
        return [f"NON-PII FORM {nonce}\nMeeting date: {date}\nOffice city: {city}\nInvoice ID: {generic_id}\nAmount: {amount}"]
    if family == 2:
        return [f"agent> When is the public meeting?\nuser> {date}, in {city}.\nagent> The ticket is {generic_id}; budget {amount}."]
    if family == 3:
        return [f'{{"fixture":"{nonce}","event_date":"{date}","city":"{city}","job_id":"{generic_id}","amount":"{amount}"}}']
    return [f"2026-04-01 INFO synthetic_ref={nonce} event_date={date} city={city} job_id={generic_id} amount={amount} exp=08/29 cvv=123"]


def _entity(split: str, label: str, index: int, rng: random.Random) -> str:
    variant = rng.randrange(1_000_000)
    if label == "PERSON":
        return rng.choice(_NAMES[split])
    if label == "EMAIL":
        local = f"sample.{split[0]}{index:05d}"
        domain = rng.choice(_DOMAINS[split])
        if variant % 3 == 0:
            return f"{local} [at] {domain.replace('.', ' [dot] ')}"
        if variant % 3 == 1:
            return f"{local} at {domain.replace('.', ' dot ')}"
        return f"{local}@{domain}"
    if label == "PHONE":
        area = {"train": 212, "validation": 415, "test": 202}[split]
        local = f"555-01{index % 100:02d}"
        base = rng.choice((f"+1 ({area}) {local}", f"{area}-{local}", f"{area}.{local.replace('-', '.')}"))
        suffix = ("", f" ext. {100 + index % 900}", f" x{10 + index % 90}", f" extension {200 + index % 700}")
        return base + rng.choice(suffix)
    if label == "ADDRESS":
        street, city, postcode = rng.choice(_STREETS[split])
        line = f"{100 + index % 9800} {street}"
        if variant % 2:
            line += f", Unit {index % 90 + 1}"
        separator = "\n" if variant % 3 == 0 else ", "
        return f"{line}{separator}{city} {postcode}"
    if label == "DATE_OF_BIRTH":
        year = {"train": 1960, "validation": 1975, "test": 1990}[split] + index % 15
        if variant % 3 == 0:
            return f"{index % 12 + 1:02d}/{index % 27 + 1:02d}/{year}"
        if variant % 3 == 1:
            month = rng.choice(("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"))
            return f"{month} {index % 27 + 1}, {year}"
        return f"{year}-{index % 12 + 1:02d}-{index % 27 + 1:02d}"
    if label == "US_SSN":
        area = {"train": 900, "validation": 920, "test": 940}[split] + index % 20
        value = f"{area:03d}-00-{index % 10_000:04d}"
        return value if variant % 3 else value.replace("-", "")
    if label == "PAYMENT_CARD":
        prefix = {"train": 410000, "validation": 420000, "test": 430000}[split]
        body = f"{prefix:06d}{index % 1_000_000_000:09d}"
        number = body + str((_luhn_digit(body) + 1) % 10)
        separator = rng.choice(("", " ", "-"))
        return separator.join(number[i : i + 4] for i in range(0, 16, 4))
    if label == "IP_ADDRESS":
        if variant % 2:
            block = {"train": "2001:db8:10", "validation": "2001:db8:20", "test": "2001:db8:30"}[split]
            return f"{block}:{index % 65535:x}::{rng.randrange(1, 65535):x}"
        prefix = rng.choice(({"train": "192.0.2", "validation": "198.51.100", "test": "203.0.113"}[split],
                             {"train": "10.1.0", "validation": "10.2.0", "test": "10.3.0"}[split]))
        return f"{prefix}.{index % 254 + 1}"
    raise ValueError(f"unknown label: {label}")


def _luhn_digit(body: str) -> int:
    total = 0
    parity = (len(body) + 1) % 2
    for index, char in enumerate(body):
        digit = int(char)
        if index % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return (-total) % 10
