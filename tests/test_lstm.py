import unittest

import torch

from src.train_lstm import LSTMClassifier, LSTMConfig


class LSTMTests(unittest.TestCase):
    def test_forward_shape(self):
        config = LSTMConfig(embed_dim=8, hidden_dim=6, batch_size=2, bidirectional=True)
        model = LSTMClassifier(vocab_size=20, config=config, pad_id=0)
        input_ids = torch.tensor([[2, 3, 4, 0], [5, 6, 0, 0]], dtype=torch.long)
        lengths = torch.tensor([3, 2], dtype=torch.long)
        logits = model(input_ids, lengths)
        self.assertEqual(tuple(logits.shape), (2, 4))


if __name__ == "__main__":
    unittest.main()

