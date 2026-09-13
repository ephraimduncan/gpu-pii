import unittest

import numpy as np
import torch

from training.evaluate import baseline, score
from training.generate import LABELS, augment_training, mix_training
from training.model import Model, decode, prepare, targets, viterbi, windows


class ModelTests(unittest.TestCase):
    def test_unicode_ranges_retain_every_original_character(self):
        text = "🙂Zoë e\u0301\r\n中\t<42>"
        features, ranges = prepare(text)
        self.assertEqual(ranges, [(0, 1), (1, 4), (4, 5), (5, 7), (7, 9), (9, 10), (10, 11), (11, 12), (12, 14), (14, 15)])
        self.assertEqual("".join(text[a:b] for a, b in ranges), text)
        self.assertEqual(features.shape, (10, 6))

    def test_bio_preserves_internal_space_and_separates_adjacent_names(self):
        self.assertEqual(decode([(0, 3), (3, 4), (4, 9), (9, 10), (10, 13)], [1, 2, 2, 0, 1]),
                         [{"start": 0, "end": 9, "label": "PERSON"}, {"start": 10, "end": 13, "label": "PERSON"}])

    def test_viterbi_uses_future_evidence_without_orphan_inside_labels(self):
        logits = np.full((3, 17), -100, dtype=np.float32)
        logits[0, [0, 3, 4]] = [6, 5, 50]
        logits[1, [0, 4]] = [0, 10]
        logits[2, [0, 2]] = [6, 20]
        self.assertEqual(viterbi(logits).tolist(), [3, 4, 0])
        self.assertEqual(viterbi(np.empty((0, 17))).tolist(), [])

    def test_partial_tokens_and_uncertain_regions_never_become_negative_targets(self):
        record = {"text": "Jane Smith and code", "spans": [{"start": 1, "end": 4, "label": "PERSON"}],
                  "ignore": [{"start": 15, "end": 19}]}
        _, ranges = prepare(record["text"])
        self.assertEqual(targets(record, ranges).tolist(), [-100, 0, 0, 0, 0, 0, -100])

    def test_halos_match_whole_document_at_multiple_chunk_boundaries(self):
        torch.manual_seed(7)
        model = Model().eval()
        features, _ = prepare("note x y z. " * 170 + "Email: last@example.com")
        with torch.inference_mode():
            full = model(torch.from_numpy(features[None]))[0]
            tiled = torch.empty_like(full)
            visits = np.zeros(len(features), dtype=int)
            for part, begin, end, start in windows(features):
                tiled[start:start + end - begin] = model(torch.from_numpy(part[None]))[0, begin:end]
                visits[start:start + end - begin] += 1
        self.assertTrue(np.all(visits == 1))
        torch.testing.assert_close(tiled, full, atol=2e-5, rtol=2e-5)

    def test_batch_padding_does_not_leak_bias_into_document_ends(self):
        torch.manual_seed(9)
        model = Model().eval()
        features, _ = prepare("Email: a@example.com")
        padded = np.zeros((1, len(features) + 60, 6), dtype=np.int64)
        padded[0, :len(features)] = features
        with torch.inference_mode():
            single = model(torch.from_numpy(features[None]))
            batch = model(torch.from_numpy(padded), torch.tensor([len(features)]))[:, :len(features)]
        torch.testing.assert_close(single, batch, atol=2e-5, rtol=2e-5)

    def test_augmented_boundaries_survive_tokenization_without_label_loss(self):
        records = augment_training(256, 1729)
        labels = set()
        for record in records:
            _, ranges = prepare(record["text"])
            self.assertEqual(decode(ranges, targets(record, ranges)), record["spans"])
            labels.update(span["label"] for span in record["spans"])
        self.assertEqual(labels, set(LABELS))

    def test_entity_mixing_preserves_masked_text_and_shifted_spans(self):
        records = [
            {"id": "a", "source": "nemotron-pii/train", "group": "a", "text": "Ada sees hidden. Ada.",
             "spans": [{"start": 0, "end": 3, "label": "PERSON"}, {"start": 17, "end": 20, "label": "PERSON"}],
             "ignore": [{"start": 9, "end": 15}]},
            {"id": "b", "source": "nemotron-pii/train", "group": "b", "text": "Beatrice sees hidden. Beatrice.",
             "spans": [{"start": 0, "end": 8, "label": "PERSON"}, {"start": 22, "end": 30, "label": "PERSON"}],
             "ignore": [{"start": 14, "end": 20}]},
        ]
        mixed = mix_training(records, 32, 1729)
        self.assertIn("Beatrice sees hidden. Ada.", [record["text"] for record in mixed])
        self.assertIn("Ada sees hidden. Beatrice.", [record["text"] for record in mixed])
        for record in mixed:
            masked, = record["ignore"]
            self.assertEqual(record["text"][masked["start"]:masked["end"]], "hidden")
            _, ranges = prepare(record["text"])
            y = targets(record, ranges)
            self.assertEqual(y[ranges.index((masked["start"], masked["end"]))], -100)
            self.assertEqual(decode(ranges, np.maximum(y, 0)), record["spans"])

    def test_exact_entity_metrics_count_boundary_misses_and_negative_false_positives(self):
        records = [{"id": "a", "text": "Jane", "spans": [{"start": 0, "end": 4, "label": "PERSON"}]},
                   {"id": "b", "text": "date", "spans": []}]
        result = score(records, [[{"start": 0, "end": 3, "label": "PERSON"}],
                                 [{"start": 0, "end": 4, "label": "DATE_OF_BIRTH"}]])
        self.assertEqual(result["categories"]["PERSON"]["tp"], 0)
        self.assertEqual(result["categories"]["PERSON"]["boundary_errors"], 1)
        self.assertEqual(result["micro"]["fn"], 1)
        self.assertEqual(result["micro"]["fp"], 2)
        self.assertEqual(result["negative_documents_with_false_positives"], 1)

    def test_baseline_preserves_obfuscated_email_and_rejects_invalid_ip(self):
        text = "Send to jane.doe [at] mail [dot] example [dot] com. At 12:30 use [2001:db8::1]:443, not 999.999.999.999."
        spans = baseline(text)
        self.assertEqual([(span["label"], text[span["start"]:span["end"]]) for span in spans],
                         [("EMAIL", "jane.doe [at] mail [dot] example [dot] com"), ("IP_ADDRESS", "2001:db8::1")])


if __name__ == "__main__":
    unittest.main()
