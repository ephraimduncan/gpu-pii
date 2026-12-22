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
    """Build independent synthetic training examples covering diverse formats and hard negatives."""
    rng = random.Random(seed)
    context_rng = random.Random(seed + 3)

    first_names = (
        "Alina", "Benoît", "Celia", "Darius", "Elise", "Farid", "Greta", "Hugo", "Inès", "Jules",
        "Álvaro", "Élodie", "Íñigo", "Ümit", "Øystein", "Åsa", "Émile", "Sofía", "Tomás", "Raúl",
        "Hélène", "Céline", "Gábor", "Zoltán", "Jürgen", "Björn", "Sébastien", "François", "André",
        "Fatima", "Tariq", "Kofi", "Nadia", "Priya", "Kenji", "Wei", "Katarina", "Mateo", "Elena",
        "Liam", "Maya", "Noah", "Clara", "Owen", "Nora", "Hannah", "Samuel", "Daniel", "Rachel",
        "Min-Jun", "Mei-Ling", "Jean-Paul", "Anne-Claire", "Mary-Jane", "David", "Sarah", "Emily",
    )
    last_names = (
        "Mercer", "Valdez", "Bernal", "Rossi", "Tanner", "Klein", "Navarro", "Leclerc", "O'Leary",
        "D'Amico", "O'Connor", "MacLeod", "Al-Mansoor", "Kowalski", "Novak", "Lindholm", "Svensson",
        "Takahashi", "Patel", "Chen", "Kim", "García", "Martínez", "Rodríguez", "Müller", "Schmid",
        "Dupont", "Moretti", "Bianchi", "Haddad", "Osei", "Mensah", "Vargas", "Castillo", "Ferreira",
        "Johansson", "Keller", "Fischer", "Weber", "Brooks", "Hayes", "Bryant", "Griffin", "Coleman",
        "Foster", "Butler", "Barnes", "Graham", "Sullivan", "Wallace", "Reynolds", "Ellis", "Gibson",
        "Cruz", "Marshall", "Ortiz", "Gomez", "Murray", "Freeman", "Simpson", "Tucker", "Porter",
        "Crawford", "Boyd", "Morales", "Kennedy", "Dixon", "Ramos", "Reyes", "Gordon", "Holmes",
        "Kovačević", "Babić", "Marković", "Janković", "Vuković", "Kovačić", "Novák", "Černý",
        "Král", "Šimůnek", "Wójcik", "Górski", "Mészáros", "Horváth", "Şahin", "Öztürk", "Yılmaz",
        "Çelik", "Grigoraș", "Žukauskas", "Bălan", "Łukasik", "Dąbrowski", "Szymański",
    )
    titles = ("Dr.", "Mr.", "Ms.", "Mrs.", "Prof.", "Rev.")
    cities = (
        "Austin", "Madison", "Jordan", "Sydney", "Jackson", "Charlotte", "Lincoln", "Victoria",
        "Savannah", "Brooklyn", "Alexandria", "Helena", "Phoenix", "Carson", "Houston", "Dallas",
        "Orlando", "Florence", "Trenton", "Camden", "Logan", "Boston", "Denver", "Seattle",
        "Portland", "Chicago", "Paris", "London", "Berlin", "Madrid", "Dublin", "Tokyo", "Vienna",
        "Rome", "Milan", "Geneva", "Zurich", "Toronto", "Montreal", "Vancouver", "Ottawa", "Lima",
    )
    states = ("CA", "TX", "WA", "NY", "MA", "IL", "CO", "OR", "FL", "GA", "VA", "PA", "OH", "MI")
    street_names = (
        "Oak", "Pine", "Elm", "Spruce", "Alder", "Cypress", "Linden", "Walnut", "Chestnut", "Poplar",
        "River", "Valley", "Meadow", "Forest", "Sunset", "Ridge", "Park", "Lake", "Spring", "Highland",
    )
    street_types = ("Street", "St", "Avenue", "Ave", "Road", "Rd", "Lane", "Ln", "Drive", "Dr", "Boulevard", "Blvd", "Way")
    months = (
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    )
    cues = {
        "PERSON": ("Name", "Full name", "Attendee", "Patient", "Signed by", "Author", "Contact person", "Recipient", "Manager", "Applicant"),
        "EMAIL": ("Email", "Mailbox", "Reply to", "Send mail to", "Contact", "E-mail", "To", "sender"),
        "PHONE": ("Telephone", "Call", "Mobile", "Fax", "Reach us at", "Phone", "Callback", "Tel", "Direct"),
        "ADDRESS": ("Address", "Deliver to", "Residence", "Ship to", "Located at", "Mailing address", "Billing address", "Street address"),
        "DATE_OF_BIRTH": ("DOB", "Born on", "Birth date", "Birthday", "Date of birth", "Birthdate", "dob"),
        "US_SSN": ("SSN", "Social security", "Social Security number", "US SSN", "Taxpayer SSN", "Social Security No.", "ssn"),
        "PAYMENT_CARD": ("Card", "Pay with", "Credit card", "Debit card", "Card number", "Account card", "pan"),
        "IP_ADDRESS": ("IP", "Host", "Client address", "Remote peer", "Server", "Connected from", "X-Real-IP", "Upstream", "Source IP"),
    }

    def rand_date(y_lo: int, y_hi: int) -> str:
        y = rng.randrange(y_lo, y_hi)
        m = rng.randrange(1, 13)
        d = rng.randrange(1, 29)
        style = rng.randrange(4)
        if style == 0:
            return f"{y}-{m:02d}-{d:02d}"
        if style == 1:
            return f"{m:02d}/{d:02d}/{y}"
        if style == 2:
            return f"{months[m - 1]} {d}, {y}"
        return f"{d} {months[m - 1]} {y}"

    def rand_person() -> str:
        f = rng.choice(first_names)
        l = rng.choice(last_names)
        kind = rng.randrange(10)
        if kind == 0:
            val = f"{f[0]}. {l}"
        elif kind == 1:
            val = f"{f[0]}.{rng.choice('ABCDEFGHJKLMNPRSTW')}. {l}"
        elif kind == 2:
            val = f"{f} {rng.choice('ABCDEFGHJKLMNPRSTW')}. {l}"
        elif kind == 3:
            val = f"{f} de {l}"
        else:
            val = f"{f} {l}"
        return val.replace("'", rng.choice(("'", "’")))

    def rand_phone(idx: int) -> str:
        area = rng.choice((202, 212, 312, 415, 512, 617, 650, 718, 800, 917))
        mid = rng.randrange(200, 999)
        tail = rng.randrange(1000, 10000)
        style = rng.randrange(6)
        if style == 0:
            base = f"({area}) {mid}-{tail:04d}"
        elif style == 1:
            base = f"+1 ({area}) {mid}-{tail:04d}"
        elif style == 2:
            base = f"{area}.{mid}.{tail:04d}"
        elif style == 3:
            base = f"{area}-{mid}-{tail:04d}"
        elif style == 4:
            base = rng.choice((
                f"+44 20 {rng.randrange(7000, 8999)} {tail:04d}",
                f"+44 1632 960{idx % 1000:03d}",
                f"+49 30 {rng.randrange(1000, 9999)} {tail:04d}",
                f"+61 2 5550 {tail:04d}",
            ))
        else:
            base = f"+1 {area} {mid} {tail:04d}"
        if rng.random() < 0.35:
            ext_num = rng.randrange(10, 999)
            base += rng.choice((f" ext. {ext_num}", f" ext {ext_num}", f" x{ext_num}", f" extension {ext_num}"))
        return base

    def rand_address() -> str:
        num = rng.randrange(10, 9950)
        st = f"{num} {rng.choice(street_names)} {rng.choice(street_types)}"
        if rng.random() < 0.5:
            unit_lbl = rng.choice(("Apt", "Unit", "Suite", "Ste", "#"))
            unit_val = f"{rng.randrange(1, 500)}{rng.choice(('', 'A', 'B'))}"
            st += f", {unit_lbl} {unit_val}" if unit_lbl != "#" else f" #{unit_val}"
        if rng.random() < 0.25:
            return st
        city = rng.choice(cities)
        state = rng.choice(states)
        zipcode = f"{rng.randrange(10001, 99950):05d}"
        sep = rng.choice((", ", "\n", "\r\n", " | "))
        return f"{st}{sep}{city}, {state} {zipcode}"

    def rand_email(idx: int) -> str:
        local = rng.choice(("help", "billing", "mail", "team", "office", "info", "ops", "admin", "support", f"member{idx % 900}", f"case.{idx % 900}"))
        local += rng.choice(("", "+archive", "+north", "_desk", "-notes", ".team"))
        domain = rng.choice(("sample.example", "mail.example.org", "training.example.net", "desk.example.co.uk", "portal.example.edu"))
        at, dot = rng.choice((("@", "."), ("@", "."), ("@", "."), (" [at] ", " [dot] "), (" at ", " dot "), ("(at)", "(dot)")))
        return local + at + domain.replace(".", dot)

    def rand_ssn() -> str:
        a = rng.randrange(100, 999)
        if a == 666:
            a = 667
        b = rng.randrange(10, 99)
        c = rng.randrange(1000, 9999)
        return f"{a:03d}-{b:02d}-{c:04d}" if rng.random() < 0.65 else f"{a:03d}{b:02d}{c:04d}"

    def rand_card() -> str:
        length = rng.choice((15, 16, 16))
        prefix = rng.choice(("34", "37")) if length == 15 else rng.choice(("41", "45", "51", "55", "60"))
        body = prefix + "".join(str(rng.randrange(10)) for _ in range(length - 3))
        number = body + str((_luhn_digit(body) + 1) % 10)
        if length == 15:
            return rng.choice((number, f"{number[:4]} {number[4:10]} {number[10:]}", f"{number[:4]}-{number[4:10]}-{number[10:]}"))
        sep = rng.choice(("", " ", "-"))
        return sep.join(number[i:i + 4] for i in range(0, 16, 4))

    def rand_ip() -> str:
        kind = rng.randrange(6)
        if kind < 3:
            prefix = rng.choice(("192.0.2", "198.51.100", "203.0.113", "10.0.0", "10.20.30", "172.16.4", "172.20.8"))
            return f"{prefix}.{rng.randrange(1, 255)}"
        if kind == 3:
            return f"2001:db8:{rng.randrange(65536):x}::{rng.randrange(65536):x}:{rng.randrange(65536):x}"
        if kind == 4:
            return rng.choice(("::1", f"fe80::{rng.randrange(1, 256):x}", f"fe80::{rng.randrange(65536):x}:{rng.randrange(65536):x}"))
        return f"::ffff:192.0.2.{rng.randrange(1, 255)}"

    def rand_negative(idx: int) -> str:
        city = rng.choice(cities)
        city2 = rng.choice(cities)
        state = rng.choice(states)
        zipcode = f"{rng.randrange(10001, 99950):05d}"
        date = rand_date(1965, 2030)
        date2 = rand_date(1975, 2030)
        hist_date = rand_date(1965, 2015)
        title_word = f"{rng.choice(('Autumn', 'Silver', 'Golden', 'Red', 'Blue', 'North', 'Quiet', 'Amber'))} {rng.choice(('Road', 'Street', 'Avenue', 'Lane', 'Drive'))}"
        proj_word = f"{rng.choice(('Spruce', 'Alder', 'Walnut', 'Oak', 'Pine', 'Elm'))} {rng.choice(('Street', 'Road', 'Avenue', 'Way'))}"
        mac = ":".join(f"{rng.randrange(256):02X}" for _ in range(6))
        placeholder = rng.choice(("Withheld", "Not Applicable", "Pending", "Unknown", "N/A", "TBD", "None", "Yoga", "Cardio", "Lambda", "Entity"))
        inv = rng.randrange(10**8, 10**9)
        rout = f"0{rng.randrange(10**7, 10**8)}"
        n4 = rng.randrange(1000, 9999)
        pool = (
            f"Quarterly review scheduled for {hist_date} at our {city} branch.",
            f"Meeting held on {hist_date} in {city}.",
            f"Billing statement #{inv} payable by {date2}. Balance: ${rng.randrange(10, 9999)}.{rng.randrange(100):02d}.",
            f"PO number {inv}; routing number {rout}.",
            f"Regional hubs operate in {city} and {city2} without street-level dispatch.",
            f"Software release {rng.randrange(1, 9)}.{rng.randrange(10)}.{rng.randrange(50)} compiled under build {rng.randrange(20200101, 20291231)}.",
            f"NIC hardware identifier {mac} detected on eth0.",
            f"Renewal {rng.randrange(1, 13):02d}/{rng.randrange(26, 35)}, PIN check {rng.randrange(100, 999)}, card ending in {n4}.",
            f"Batch shipments {n4}, {rng.randrange(1000, 9999)}, {rng.randrange(1000, 9999)}, and {rng.randrange(1000, 9999)} cleared customs.",
            f"Codename {title_word} replaces the legacy {proj_word} milestone in Q4.",
            f"Project title: {title_word}; release branch: {proj_word}.",
            f"Region: {city}; State: {state}; ZIP: {zipcode}.",
            f'{{"record":"neg-{idx}","city":"{city}","office":"{city2}","status":"{placeholder}"}}',
            f"Purchase order {inv}; bank routing {rout}; voucher XY-{rng.randrange(100,999)}-{rng.randrange(10,99)}-{n4}-K.",
            f"Catalog entry added in {rng.randrange(1970, 2020)} and archived on {date2}.",
            f"Reading: {rng.randrange(10, 40)}.{rng.randrange(10)} C | ratio {rng.randrange(1,9)}:{rng.randrange(1,9)} | timer {rng.randrange(1,23):02d}:{rng.randrange(10,59):02d}.",
            f"Name: {placeholder}\nDepartment: {placeholder}\nBranch city: {city}\nPortal: https://docs.sample{idx % 500}.example/help",
            f"Multilingual note — 日本語 🌐 résumé naïve — {city} desk summary with zero personal fields.",
            f"<code>&lt;script&gt;</code> literal markup; every payment card has 15 or 16 digits, none listed here.",
            f"Public directory domain: {city.lower()}.example. No email mailbox is listed.",
        )
        return rng.choice(pool)

    records = []
    for index in range(count):
        if rng.random() < 0.28:
            text = rand_negative(index)
            if rng.random() < 0.4:
                text = text + rng.choice((" ", "\n")) + rand_negative(index + 777)
            records.append({
                "id": f"augmented-train-{index:06d}",
                "source": "generated/train",
                "text": text,
                "spans": [],
                "ignore": [],
                "group": "generated:train:augmented-neg",
            })
            continue

        label = LABELS[index % len(LABELS)]
        cue = rng.choice(cues[label])
        if rng.random() < 0.2:
            cue = cue.lower()
        elif rng.random() < 0.15:
            cue = cue.upper()

        parts: list[str | tuple[str, str]]
        form = rng.randrange(7)
        if label == "PERSON":
            p1 = rand_person()
            if form == 0:
                parts = [f"Please notify {rng.choice(titles)} ", (label, p1), " before Friday."]
            elif form == 1:
                p2 = rand_person()
                parts = [rng.choice(("• ", "Note: ", "📌 ", "")), "Assigned ", (label, p1), " to pair with ", (label, p2), "."]
            elif form == 2:
                parts = ["Our coordinator, ", (label, p1), f", flew in from {rng.choice(cities)} yesterday."]
            elif form == 3:
                parts = [f"{cue}: ", (label, p1), ". Later in the meeting, ", (label, p1), " signed off."]
            elif form == 4:
                parts = ['{"', cue.lower().replace(" ", "_"), '":"', (label, p1), f'","city":"{rng.choice(cities)}"}}']
            elif form == 5:
                parts = ["Spoke briefly with ", (label, p1), "; follow-up pending."]
            else:
                parts = [f"{cue}=", (label, p1), f"; city={rng.choice(cities)}"]
        elif label == "EMAIL":
            v = rand_email(index)
            if form == 0:
                parts = ["Forward copies to <", (label, v), "> right away."]
            elif form == 1:
                parts = ['{"', cue.lower().replace(" ", "_"), '":"', (label, v), '"}']
            elif form == 2:
                parts = ["Send updates via ", (label, v), ", rather than the ticket queue."]
            elif form == 3:
                parts = [f"{cue}=", (label, v), "; verified=true"]
            else:
                parts = [f"{cue}: ", (label, v), "."]
        elif label == "PHONE":
            v = rand_phone(index)
            if form == 0:
                parts = [rng.choice(("fax=", "tel=", "phone=", "mobile=")), (label, v), f"; retries={rng.randrange(1, 20)}"]
            elif form == 1:
                parts = ["Reach the on-call desk at ", (label, v), " after hours."]
            elif form == 2:
                parts = ["Direct line: ", (label, v), f" (rate $0.{rng.randrange(10, 99)}/min)."]
            elif form == 3:
                parts = ['{"phone":"', (label, v), '","region":"NA"}']
            else:
                parts = [f"{cue}: ", (label, v), "."]
        elif label == "ADDRESS":
            v = rand_address()
            if form == 0:
                parts = ["Mailing label:\r\n", (label, v), "\r\nStandard ground."]
            elif form == 1:
                parts = ["Courier dropped the box at ", (label, v), " before noon."]
            elif form == 2:
                parts = ["Current home: ", (label, v), f". Next seminar is in {rng.choice(cities)}."]
            elif form == 3:
                parts = [f"{cue}: ", (label, v), f"\nMass: {rng.randrange(1, 20)} kg"]
            else:
                parts = [f"{cue}: ", (label, v.replace("\r\n", ", ").replace("\n", ", ")), "."]
        elif label == "DATE_OF_BIRTH":
            dob = rand_date(1945, 2012)
            other_date = rand_date(2020, 2030)
            if form == 0:
                parts = [f"{rng.choice(('DOB', 'dob', 'birthdate'))}=", (label, dob), f"; {rng.choice(('next_visit', 'scheduled', 'due', 'issued'))}={other_date}"]
            elif form == 1:
                parts = ["Record shows birth date ", (label, dob), f"; certificate printed on {other_date}."]
            elif form == 2:
                parts = ["Note that ", (label, dob), f" is the member's birthday, unlike the {rng.choice(('audit', 'renewal', 'billing'))} date {other_date}."]
            elif form == 3:
                parts = ["Born ", (label, dob), f", hired on {other_date}."]
            elif form == 4:
                parts = [f"{cue}: ", (label, dob), f"\nUpdated: {other_date}"]
            else:
                parts = ['{"dob":"', (label, dob), f'","created":"{other_date}"}}']
        elif label == "US_SSN":
            v = rand_ssn()
            other_num = rng.randrange(10000, 999999999)
            if form == 0:
                parts = ["Payroll entry for US Social Security number is ", (label, v), "."]
            elif form == 1:
                parts = [f"{cue}: ", (label, v), f"\nBadge ID: {other_num}"]
            elif form == 2:
                parts = ["Verified Social Security number ", (label, v), f" (separate from invoice {other_num})."]
            elif form == 3:
                parts = ["ssn=", (label, v), f"; ref={other_num}"]
            else:
                parts = ["Tax form SSN ", (label, v), " verified."]
        elif label == "PAYMENT_CARD":
            v = rand_card()
            cvv = rng.randrange(100, 999)
            exp = f"{rng.randrange(1, 13):02d}/{rng.randrange(26, 35)}"
            if form == 0:
                parts = ["Billed card ", (label, v), f" (exp {exp}, code {cvv}) for ${rng.randrange(5, 900)}.{rng.randrange(100):02d}."]
            elif form == 1:
                parts = ['pan="', (label, v), f'", cvv="{cvv}", exp="{exp}"']
            elif form == 2:
                parts = ["Demo payment card ", (label, v), f" — order #{rng.randrange(100000, 999999)}."]
            elif form == 3:
                parts = [f"{cue}: ", (label, v), f". Auth {rng.randrange(100000, 999999)}."]
            else:
                parts = [f"{cue}=", (label, v), f"; receipt={rng.randrange(10000, 99999)}"]
        else:  # IP_ADDRESS
            v = rand_ip()
            if form == 0 and ":" not in v:
                parts = ["Timeout reaching ", (label, v), f":{rng.choice((80, 443, 8080, 8443))} after {rng.randrange(2, 9)} retries."]
            elif form == 1:
                v2 = rand_ip()
                parts = ["Proxy chain: ", (label, v), ", ", (label, v2)]
            elif form == 2 and ":" in v:
                parts = ["Endpoint https://[", (label, v), f"]:{rng.choice((443, 8443, 9000))}/healthz responded 200."]
            elif form == 3:
                v2 = rng.choice((f"fe80::{rng.randrange(1, 65535):x}", "::1", f"2001:db8::{rng.randrange(1, 255):x}"))
                parts = ["Interfaces ", (label, "::1" if rng.random() < 0.5 else v), " and ", (label, v2), " passed ping checks."]
            elif form == 4:
                parts = [f"{cue} ", (label, v), f"/{rng.choice((16, 24, 64, 128))}"]
            else:
                parts = ["client=", (label, v), f":{rng.choice((80, 443, 8080))} status=200"]

        if rng.random() < 0.45:
            distractor = rand_negative(index + 50_000)
            sep = rng.choice(("\n", " ", "\r\n"))
            parts = [distractor, sep] + parts if rng.random() < 0.5 else parts + [sep, distractor]
        if context_rng.random() < 0.08:
            prefix = (rand_negative(index + 100_000) + "\n") * context_rng.randint(6, 32)
            suffix = ("\n" + rand_negative(index + 200_000)) * context_rng.randint(6, 32)
            parts = [prefix] + parts + [suffix]

        text, spans = _render(parts)
        records.append({
            "id": f"augmented-train-{index:06d}",
            "source": "generated/train",
            "text": text,
            "spans": spans,
            "ignore": [],
            "group": f"generated:train:augmented-{label}-{form}",
        })
    return records


def mix_training(records: list[dict[str, Any]], count: int, seed: int) -> list[dict[str, Any]]:
    """Replace training entities with other training values without changing ignored text."""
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
        if eligible:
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
