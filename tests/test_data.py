from __future__ import annotations

import unittest

from training.data import RowError, convert_public_row, reconstruct_annotations, split_public_records
from training.generate import LABELS, _render, generate_split


class ReconstructionTests(unittest.TestCase):
    def test_inline_markup_replaces_wrong_numeric_offsets(self) -> None:
        row = {
            "uid": "wrong-offsets",
            "text": "Hi Ada Lovelace.",
            "text_tagged": "Hi [Ada]first_name [Lovelace]last_name.",
            "spans": repr(
                [
                    {"start": 80, "end": 83, "text": "Ada", "label": "first_name"},
                    {"start": 2, "end": 10, "text": "Lovelace", "label": "last_name"},
                ]
            ),
        }

        annotations, mismatches = reconstruct_annotations(row)

        self.assertEqual([(span.start, span.end) for span in annotations], [(3, 6), (7, 15)])
        self.assertEqual(mismatches, 2)

    def test_non_exact_markup_is_rejected_instead_of_using_offsets(self) -> None:
        row = {
            "uid": "bad-markup",
            "text": "Contact Ada today.",
            "text_tagged": "Contact [Ada]first_name tomorrow.",
            "spans": "[{'start': 8, 'end': 11, 'text': 'Ada', 'label': 'first_name'}]",
        }

        with self.assertRaisesRegex(RowError, "does not reconstruct text exactly"):
            reconstruct_annotations(row)


class MappingTests(unittest.TestCase):
    def test_names_merge_addresses_grow_and_generic_dates_are_masked(self) -> None:
        text = "Ada Lovelace met on 2024-05-01. Ship to 12 Example Way, Demo, OR 00010."
        row = {
            "uid": "mapping",
            "text": text,
            "text_tagged": (
                "[Ada]first_name [Lovelace]last_name met on [2024-05-01]date. "
                "Ship to [12 Example Way]street_address, [Demo]city, [OR]state [00010]postcode."
            ),
            "spans": repr(
                [
                    {"start": 0, "end": 0, "text": "Ada", "label": "first_name"},
                    {"start": 0, "end": 0, "text": "Lovelace", "label": "last_name"},
                    {"start": 0, "end": 0, "text": "2024-05-01", "label": "date"},
                    {"start": 0, "end": 0, "text": "12 Example Way", "label": "street_address"},
                    {"start": 0, "end": 0, "text": "Demo", "label": "city"},
                    {"start": 0, "end": 0, "text": "OR", "label": "state"},
                    {"start": 0, "end": 0, "text": "00010", "label": "postcode"},
                ]
            ),
        }

        record = convert_public_row(row, "train").record

        self.assertEqual(
            record["spans"],
            [
                {"start": 0, "end": 12, "label": "PERSON"},
                {"start": 40, "end": 70, "label": "ADDRESS"},
            ],
        )
        self.assertEqual(record["ignore"], [{"start": 20, "end": 30}])
        self.assertEqual(text[record["spans"][1]["start"] : record["spans"][1]["end"]], "12 Example Way, Demo, OR 00010")

    def test_standalone_city_date_and_id_are_not_target_labels(self) -> None:
        text = "The meeting is in Austin on May 4. Ticket 88219 remains open."
        row = {
            "uid": "negative-mapping",
            "text": text,
            "text_tagged": "The meeting is in [Austin]city on [May 4]date. Ticket [88219]unique_id remains open.",
            "spans": repr(
                [
                    {"start": 0, "end": 0, "text": "Austin", "label": "city"},
                    {"start": 0, "end": 0, "text": "May 4", "label": "date"},
                    {"start": 0, "end": 0, "text": "88219", "label": "unique_id"},
                ]
            ),
        }

        record = convert_public_row(row, "train").record

        self.assertEqual(record["spans"], [])
        self.assertEqual(
            [text[span["start"] : span["end"]] for span in record["ignore"]],
            ["Austin", "May 4", "88219"],
        )

    def test_unannotated_target_shapes_and_postal_tails_are_masked(self) -> None:
        text = (
            "Use a@train.example or a@train.example. SSN 900-00-0001. "
            "Ship to 12 Example Way, Demo, OR 00010."
        )
        row = {
            "uid": "uncertain-regions",
            "text": text,
            "text_tagged": (
                "Use [a@train.example]email or a@train.example. SSN 900-00-0001. "
                "Ship to [12 Example Way]street_address, Demo, OR 00010."
            ),
            "spans": repr(
                [
                    {"start": 0, "end": 0, "text": "a@train.example", "label": "email"},
                    {"start": 0, "end": 0, "text": "12 Example Way", "label": "street_address"},
                ]
            ),
        }

        record = convert_public_row(row, "train").record

        self.assertEqual(
            [text[span["start"] : span["end"]] for span in record["ignore"]],
            ["a@train.example", "900-00-0001", ", Demo, OR 00010"],
        )
        self.assertEqual(
            [text[span["start"] : span["end"]] for span in record["spans"]],
            ["a@train.example", "12 Example Way"],
        )

    def test_person_parts_on_separate_lines_stay_separate(self) -> None:
        text = "Attendees:\nAda\nLovelace\n"
        row = {
            "uid": "name-lines",
            "text": text,
            "text_tagged": "Attendees:\n[Ada]first_name\n[Lovelace]last_name\n",
            "spans": repr(
                [
                    {"start": 0, "end": 0, "text": "Ada", "label": "first_name"},
                    {"start": 0, "end": 0, "text": "Lovelace", "label": "last_name"},
                ]
            ),
        }

        record = convert_public_row(row, "train").record

        self.assertEqual(
            [text[span["start"] : span["end"]] for span in record["spans"]],
            ["Ada", "Lovelace"],
        )

    def test_ip_annotation_excludes_brackets_port_and_cidr(self) -> None:
        text = "Peer [2001:db8::1]:443/64 connected."
        row = {
            "uid": "ipv6-boundary",
            "text": text,
            "text_tagged": "Peer [[2001:db8::1]:443/64]ipv6 connected.",
            "spans": repr(
                [
                    {
                        "start": 0,
                        "end": 0,
                        "text": "[2001:db8::1]:443/64",
                        "label": "ipv6",
                    }
                ]
            ),
        }

        record = convert_public_row(row, "test").record
        span = record["spans"][0]

        self.assertEqual(text[span["start"] : span["end"]], "2001:db8::1")


class SplitTests(unittest.TestCase):
    def test_public_split_blocks_duplicate_text_and_template_families(self) -> None:
        train = [
            _record("a", "same text", "public:g1"),
            _record("b", "same text", "public:g2"),
            _record("c", "different text", "public:g3"),
        ]
        official_test = [
            _record("ta", "test family one", "public:g1"),
            _record("tb", "test family two", "public:g2"),
            _record("tc", "test family three", "public:g3"),
            _record("td", "independent official test", "public:g4"),
        ]

        splits, audit = split_public_records(train, official_test, 1, 1, 1, seed=7)

        texts = [record["text"] for split in splits.values() for record in split]
        self.assertEqual(len(texts), len(set(texts)))
        self.assertEqual(splits["test"][0]["group"], "public:g4")
        self.assertGreaterEqual(audit["test_family_overlap"], 2)
        self.assertTrue(set(record["group"] for record in splits["train"]).isdisjoint(record["group"] for record in splits["validation"]))


class GeneratorTests(unittest.TestCase):
    def test_label_schedule_does_not_remove_format_variants(self) -> None:
        values = {label: [] for label in LABELS}
        for record in generate_split("train", 800):
            for span in record["spans"]:
                values[span["label"]].append(record["text"][span["start"]:span["end"]])
        self.assertTrue(any("." in value and ":" not in value for value in values["IP_ADDRESS"]))
        self.assertTrue(any(":" in value for value in values["IP_ADDRESS"]))
        self.assertTrue(any("/" in value for value in values["DATE_OF_BIRTH"]))
        self.assertTrue(any(value[0].isalpha() for value in values["DATE_OF_BIRTH"]))
        self.assertTrue(any(" " in value for value in values["PAYMENT_CARD"]))
        self.assertTrue(any("-" in value for value in values["PAYMENT_CARD"]))
        self.assertTrue(any(value.isdigit() for value in values["PAYMENT_CARD"]))

    def test_generator_spans_cover_each_label_and_keep_split_families_apart(self) -> None:
        splits = {split: generate_split(split, 256) for split in ("train", "validation", "test")}

        for records in splits.values():
            seen_labels = set()
            for record in records:
                for span in record["spans"]:
                    self.assertGreater(span["end"], span["start"])
                    self.assertTrue(record["text"][span["start"] : span["end"]])
                    seen_labels.add(span["label"])
            self.assertEqual(seen_labels, set(LABELS))

        all_texts = [record["text"] for records in splits.values() for record in records]
        self.assertEqual(len(all_texts), len(set(all_texts)))
        family_sets = [{record["group"] for record in splits[split]} for split in ("train", "validation", "test")]
        self.assertTrue(family_sets[0].isdisjoint(family_sets[1]))
        self.assertTrue(family_sets[0].isdisjoint(family_sets[2]))
        self.assertTrue(family_sets[1].isdisjoint(family_sets[2]))

    def test_render_keeps_unicode_and_line_breaks_outside_entity_boundaries(self) -> None:
        text, spans = _render(["🙂 ", ("PERSON", "Zoë"), "\n", ("EMAIL", "x@y.example"), "."])
        self.assertEqual(text, "🙂 Zoë\nx@y.example.")
        self.assertEqual(spans, [{"start": 2, "end": 5, "label": "PERSON"},
                                {"start": 6, "end": 17, "label": "EMAIL"}])

    def test_generator_includes_requested_hard_boundaries_and_negatives(self) -> None:
        records = generate_split("train", 256)
        labeled = [(record["text"], span) for record in records for span in record["spans"]]

        self.assertTrue(any(any(ord(char) > 127 for char in text[span["start"] : span["end"]]) for text, span in labeled if span["label"] == "PERSON"))
        self.assertTrue(any(" at " in text[span["start"] : span["end"]] for text, span in labeled if span["label"] == "EMAIL"))
        self.assertTrue(any("ext." in text[span["start"] : span["end"]] for text, span in labeled if span["label"] == "PHONE"))
        self.assertTrue(any("\n" in text[span["start"] : span["end"]] for text, span in labeled if span["label"] == "ADDRESS"))
        self.assertTrue(any(":" in text[span["start"] : span["end"]] for text, span in labeled if span["label"] == "IP_ADDRESS"))
        self.assertEqual(records[0]["spans"], [])


def _record(uid: str, text: str, group: str) -> dict[str, object]:
    return {"id": uid, "source": "fixture", "text": text, "spans": [], "ignore": [], "group": group}


if __name__ == "__main__":
    unittest.main()
