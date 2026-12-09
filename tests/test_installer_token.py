"""Regression checks for combining offline preparation and explicit HF tokens."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from click.testing import CliRunner

import install_models


class InstallerTokenTest(unittest.TestCase):
    def test_token_reaches_weights_and_both_custom_code_downloads(self):
        model_id = "fixture/weights"
        code_id = "fixture/code"
        token = "fixture-token"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in install_models.REQUIRED_MODEL_FILES:
                fold = root / name
                fold.mkdir()
                (fold / "config.json").write_text(json.dumps({"model": model_id}))
            shared = root / "tokenizer"
            shared.mkdir()
            (shared / "tokenizer_config.json").write_text(json.dumps({
                "auto_map": {"AutoTokenizer": [code_id + "--custom.Tokenizer", None]},
            }))

            def download(repo_id, local_dir, **kwargs):
                self.assertEqual(kwargs["token"], token)
                directory = Path(local_dir)
                directory.mkdir(parents=True, exist_ok=True)
                if repo_id == model_id:
                    (directory / "config.json").write_text(json.dumps({
                        "auto_map": {"AutoModelForMaskedLM": code_id + "--custom.Model"},
                    }))
                    (directory / "model.safetensors").touch()
                else:
                    self.assertEqual(repo_id, code_id)
                    (directory / "custom.py").write_text("# fixture module\n")

            with patch.object(install_models, "ensure_base_model_auth", return_value=True) as auth, \
                 patch.object(install_models, "snapshot_download", side_effect=download) as fetch:
                self.assertTrue(install_models.cache_base_models(str(root), token=token))
                auth.assert_called_once_with(model_id, token=token)
                self.assertEqual([call.kwargs["repo_id"] for call in fetch.call_args_list],
                                 [model_id, code_id, code_id])
                base = root / "base_models" / "fixture--weights"
                self.assertTrue((base / ".vhamster-offline-ready").is_file())
                self.assertEqual(json.loads((base / "config.json").read_text())["auto_map"],
                                 {"AutoModelForMaskedLM": "custom.Model"})
                self.assertEqual(json.loads((shared / "tokenizer_config.json").read_text())["auto_map"],
                                 {"AutoTokenizer": ["custom.Tokenizer", None]})
                fetch.reset_mock()
                auth.reset_mock()
                self.assertTrue(install_models.cache_base_models(str(root), token=token))
                fetch.assert_not_called()
                auth.assert_not_called()

    def _check_cli_token(self, explicit):
        with tempfile.TemporaryDirectory() as tmp:
            args = ["--only", "ntv3", "-o", tmp]
            if explicit:
                args.extend(["--hf-token", "fixture-token"])
            with patch.object(install_models, "configure_logging"), \
                 patch.object(install_models, "cache_base_models", return_value=False) as prepare:
                result = CliRunner().invoke(
                    install_models.main, args,
                    env={"HF_TOKEN": None if explicit else "fixture-token"},
                )
            prepare.assert_called_once_with(str(Path(tmp).resolve()), False, token="fixture-token")
            self.assertEqual(result.exit_code, 1, result.output)
            self.assertIn("Offline base model installation is incomplete.", result.output)
            self.assertNotIn("fixture-token", result.output)

    def test_cli_forwards_explicit_token_and_reports_preparation_failure(self):
        self._check_cli_token(explicit=True)

    def test_cli_forwards_environment_token_and_reports_preparation_failure(self):
        self._check_cli_token(explicit=False)


if __name__ == "__main__":
    unittest.main()
