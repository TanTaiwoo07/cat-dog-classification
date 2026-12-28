"""分开检查设备选择规则和本机可用后端的实际训练、预测。"""
import math
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset

import compute_device
from ablation import build_model
from predict import decode_predictions
from train_cnn import SmallCNN, predict_probabilities, snapshot_weights, train_one_epoch
from train_cnn_optimized import train_one_epoch as train_optimized
from train_cnn_optimized import validate


class DeviceSelectionTests(unittest.TestCase):
    def test_priority_and_fallback(self):
        for platform, cuda, mps, expected in [
            ("win32", True, False, "cuda"),
            ("linux", True, False, "cuda"),
            ("win32", False, False, "cpu"),
            ("linux", False, False, "cpu"),
            ("darwin", True, True, "mps"),
            ("darwin", False, False, "cpu"),
        ]:
            with (
                self.subTest(platform=platform, cuda=cuda, mps=mps),
                patch("compute_device.sys.platform", platform),
                patch("torch.cuda.is_available", return_value=cuda),
                patch("torch.backends.mps.is_available", return_value=mps),
            ):
                self.assertEqual(compute_device.select_device().type, expected)


class DeviceExecutionTests(unittest.TestCase):
    def test_training_and_scoring(self):
        # 数据集在 CPU，模型在目标设备，输入、标签和损失必须放在同一设备。
        torch.manual_seed(42)
        data = TensorDataset(torch.rand(4, 3, 96, 96), torch.tensor([0, 1, 1, 0]))
        batches = DataLoader(data, batch_size=2)
        for backend in sorted({"cpu", compute_device.DEVICE.type}):
            with self.subTest(backend=backend):
                small = SmallCNN().to(backend)
                optimizer = torch.optim.Adam(small.parameters())
                loss = train_one_epoch(small, batches, optimizer, torch.nn.CrossEntropyLoss())
                self.assertTrue(math.isfinite(loss))
                probabilities = predict_probabilities(small, batches)
                self.assertEqual(probabilities.device.type, "cpu")
                torch.testing.assert_close(probabilities.sum(1), torch.ones(4))

                model = build_model("residual_se").to(backend)
                before = snapshot_weights(model)
                optimizer = torch.optim.AdamW(model.parameters())
                scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
                train_loss, _ = train_optimized(model, batches, optimizer, scheduler)
                _, val_loss = validate(model, batches)
                self.assertTrue(math.isfinite(train_loss) and math.isfinite(val_loss))
                after = snapshot_weights(model)
                self.assertTrue(all(t.device.type == "cpu" for t in after.values()))
                self.assertFalse(torch.equal(before["classifier.3.weight"], after["classifier.3.weight"]))
                build_model("residual_se").load_state_dict(after)

    def test_imagenet_decoding(self):
        # MPS 不支持在 GPU 上做这里的 float64 归并。
        logits = torch.zeros(1, 1000, device=compute_device.DEVICE)
        logits[0, 281] = 20
        prediction = decode_predictions(logits)[0]
        self.assertEqual(prediction.label, "cat")
        self.assertAlmostEqual(sum(prediction.scores.values()), 1.0)


if __name__ == "__main__":
    unittest.main()
