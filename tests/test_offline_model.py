import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from transformers import BertConfig, BertForMaskedLM, BertTokenizer

import install_models
from vhamster import load_model_and_tokenizer


class OfflineModelTest(unittest.TestCase):
    def test_incomplete_sharded_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "config.json").write_text("{}")
            (base / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": {"layer": "part-1.safetensors", "head": "part-2.safetensors"},
            }))
            (base / "part-1.safetensors").touch()
            with self.assertRaises(FileNotFoundError):
                install_models._check_weight_snapshot(base)
            (base / "part-2.safetensors").touch()
            install_models._check_weight_snapshot(base)

    def test_repair_old_install_and_load_without_hub(self):
        model_id = "fixture/weights"
        code_id = "fixture/code"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fold = root / "fold_0"
            fold.mkdir()
            (fold / "config.json").write_text(json.dumps({
                "model_type": "nucleotidetransformer-v3",
                "model": model_id,
                "tokenizer": model_id,
            }))

            # An older installation has weights and repo-qualified auto_map entries.
            base = root / "base_models" / "fixture--weights"
            config = BertConfig(vocab_size=8, hidden_size=8, num_attention_heads=2,
                                num_hidden_layers=1, intermediate_size=16)
            config.auto_map = {"AutoModelForMaskedLM": code_id + "--custom.LocalModel"}
            BertForMaskedLM(config).save_pretrained(base)
            vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "a", "b", "c"]
            BertTokenizer(vocab={word: i for i, word in enumerate(vocab)}).save_pretrained(base)
            tokenizer_path = base / "tokenizer_config.json"
            tokenizer_config = json.loads(tokenizer_path.read_text())
            tokenizer_config["auto_map"] = {"AutoTokenizer": [
                code_id + "--custom.LocalTokenizer", None,
            ]}
            tokenizer_path.write_text(json.dumps(tokenizer_config))
            shared = root / "tokenizer"
            shared.mkdir()
            for path in base.iterdir():
                if path.name.startswith("tokenizer") or path.name == "vocab.txt":
                    (shared / path.name).write_bytes(path.read_bytes())

            def download(repo_id, local_dir, **kwargs):
                if repo_id == model_id:
                    self.assertEqual(kwargs["ignore_patterns"], ["jax_model/*"])
                    return  # The weight snapshot is already present.
                self.assertEqual(repo_id, code_id)
                self.assertEqual(kwargs["allow_patterns"], ["*.py"])
                (Path(local_dir) / "custom.py").write_text(
                    "from transformers import BertForMaskedLM, BertTokenizer\n"
                    "class LocalModel(BertForMaskedLM): pass\n"
                    "class LocalTokenizer(BertTokenizer): pass\n"
                )

            with patch.object(install_models, "ensure_base_model_auth", return_value=True), \
                 patch.object(install_models, "snapshot_download", side_effect=download) as fetch:
                # A failed code fetch must leave enough information to retry.
                with patch.object(install_models, "snapshot_download", side_effect=[None, OSError("interrupted")]):
                    self.assertFalse(install_models.cache_base_models(str(root)))
                self.assertEqual(json.loads(tokenizer_path.read_text()), tokenizer_config)
                self.assertTrue(install_models.cache_base_models(str(root)))
                fetch.reset_mock()
                self.assertTrue(install_models.cache_base_models(str(root)))
                fetch.assert_not_called()

            with patch("socket.socket.connect", side_effect=AssertionError("network access")), \
                 patch("transformers.dynamic_module_utils.HF_MODULES_CACHE", str(root / "modules")):
                model, tokenizer, _, _, _ = load_model_and_tokenizer(
                    model_path=str(fold), base_model_name=str(base), base_tokenizer_name=str(shared)
                )
                tokens = tokenizer("A", return_tensors="pt")
                self.assertEqual(model(**tokens).logits.shape[-1], 8)
                self.assertEqual(type(model).__name__, "LocalModel")
                self.assertEqual(type(tokenizer).__name__, "LocalTokenizer")


if __name__ == "__main__":
    unittest.main()
