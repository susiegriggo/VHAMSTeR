#!/usr/bin/env python3
"""
VHAMSTeR Model Installation Script

Downloads VHAMSTeR models from HuggingFace and the geNomad marker database
from Zenodo.
"""

import gzip
import hashlib
import json
import os
import shutil
import subprocess as sp
import sys
import sysconfig
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from huggingface_hub import snapshot_download, get_token, login, model_info
from loguru import logger
import click


HF_REPO_ID = "DOEJGI/vhamster-models"

# Only the MMseqs2 database and metadata are needed — vhamster does not use
# the HMM or MSA files from the full geNomad bundle.
GENOMAD_ZENODO_BASE = "https://zenodo.org/records/14886553/files"
GENOMAD_FILES = [
    {
        "filename": "genomad_db_v1.9.tar.gz",
        "md5": "67244b528bb8bed464d1ca147136d33e",
        "size_mb": 842,
    },
    {
        "filename": "genomad_metadata_v1.9.tsv.gz",
        "md5": "d4fa26b7a77017543bd80fb6bb4ee9d0",
        "size_mb": 7,
    },
]

REQUIRED_MODEL_FILES = ["fold_0", "fold_1", "fold_2", "fold_3", "fold_4"]
REQUIRED_ROOT_FILES = ["proportional_vector_scaling_scalar_nll_notclassbalanced_posthoc_fungi_nolength.json"]
DEFAULT_MODEL_DIRNAME = "vhamster_models_v1.4.0"


def configure_logging(debug: bool = False):
    logger.remove()
    logger.add(sys.stderr, level="DEBUG" if debug else "INFO")


def get_default_model_dir() -> str:
    purelib = sysconfig.get_path("purelib")
    if purelib is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        logger.warning("Could not resolve environment site-packages; falling back to script directory")
        return os.path.join(script_dir, DEFAULT_MODEL_DIRNAME)
    env_model_dir = os.path.join(purelib, DEFAULT_MODEL_DIRNAME)
    logger.info(f"Using environment-scoped default model location: {env_model_dir}")
    return env_model_dir


def check_model_installation(model_dir: str) -> bool:
    for file_name in REQUIRED_ROOT_FILES:
        if not os.path.isfile(os.path.join(model_dir, file_name)):
            return False
    for fold_name in REQUIRED_MODEL_FILES:
        if not os.path.isdir(os.path.join(model_dir, fold_name)):
            return False
    return True


def check_genomad_installation(genomad_db_dir: str) -> bool:
    return os.path.isfile(os.path.join(genomad_db_dir, "genomad_marker_metadata.tsv")) and \
           os.path.isfile(os.path.join(genomad_db_dir, "genomad_db"))


def _md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_file(url: str, dest: str, size_mb: int):
    """Download a file with a simple progress indicator."""
    def reporthook(count, block_size, total_size):
        if total_size > 0:
            pct = min(count * block_size * 100 // total_size, 100)
            sys.stdout.write(f"\r  {pct}%")
            sys.stdout.flush()

    try:
        logger.info(f"Downloading {os.path.basename(dest)} (~{size_mb} MB)")
        urllib.request.urlretrieve(url, dest, reporthook)
        sys.stdout.write("\n")
        sys.stdout.flush()
    except Exception as e:
        logger.error(f"Download failed: {e}")
        sys.exit(f"Could not download {url}\n{e}")


def get_models_huggingface(model_dir: str):
    abs_path = os.path.abspath(model_dir)
    logger.info(f"Downloading VHAMSTeR models from HuggingFace ({HF_REPO_ID})")
    try:
        snapshot_download(repo_id=HF_REPO_ID, repo_type="model", local_dir=abs_path, revision='v1.4.0')
    except Exception as e:
        logger.error(f"Download failed: {e}")
        sys.exit(f"Coul d not download models from HuggingFace.\n{e}")
    logger.info("Model download complete.")


_NTV3_LICENSE_SUMMARY = """
╔══════════════════════════════════════════════════════════════════════════════╗
║          InstaDeep Open Model Licence — key terms (NTv3_650M_pre)          ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  • NON-COMMERCIAL USE ONLY.                                                 ║
║  • You may use, reproduce, and share the model and its outputs solely for   ║
║    non-commercial purposes.                                                 ║
║  • You may NOT sublicense, resell, or distribute copies of the model.       ║
║  • You may NOT use it to train or improve commercial derivative models.     ║
║  • Full licence text: NTV3_MODEL-LICENSE.md in this repository.             ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""


def ensure_base_model_auth(model_id: str, token: str = None) -> bool:
    """Ensure the user is authenticated and has access to a gated HuggingFace model.

    Displays the NTv3 licence summary, asks for agreement, and guides the user
    through HuggingFace login if they are not already authenticated.  Returns
    True when the model is accessible, False otherwise.

    If `token` is provided it is used directly and the interactive login step
    is skipped (suitable for CI/workflow environments).
    """
    # Check whether the model is actually gated before asking anything.
    try:
        info = model_info(model_id, token=token)
        is_gated = bool(info.gated)
    except Exception:
        is_gated = True  # assume gated if we cannot check

    if not is_gated:
        return True

    # Show licence summary and request agreement.
    logger.info(_NTV3_LICENSE_SUMMARY)
    logger.info(
        f"Downloading '{model_id}' requires agreeing to InstaDeepAI's terms and\n"
        "a free HuggingFace account.  If you do not already have one, you can\n"
        "create one for free at https://huggingface.co/join\n"
        f"and then request access at https://huggingface.co/{model_id}\n"
    )

    try:
        # Use /dev/tty directly so that tqdm progress-bar output that may have
        # been written to stdout/stderr does not consume or disrupt stdin on
        # cluster login nodes.
        with open("/dev/tty") as _tty:
            sys.stdout.write("Do you agree to the NTv3 licence terms above? [yes/no]: ")
            sys.stdout.flush()
            answer = _tty.readline().strip().lower()
    except OSError:
        try:
            answer = input("Do you agree to the NTv3 licence terms above? [yes/no]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            answer = ""

    if answer not in ("yes", "y"):
        logger.warning("Licence not accepted — skipping base model download.")
        return False

    # If a token was passed directly (e.g. from --hf-token or HF_TOKEN env var),
    # use it without an interactive login step.
    if token:
        logger.info("HuggingFace token provided — skipping browser login.")
        return True

    # Check whether a HuggingFace token is already cached by huggingface-cli.
    cached = get_token()
    if cached:
        logger.info("HuggingFace credentials already present.")
        return True

    # No token — offer browser-based login (opens huggingface.co in the browser).
    logger.info(
        "No HuggingFace login detected.  Opening your browser to log in.\n"
        "If you prefer the command line, cancel and run:  huggingface-cli login\n"
        "For non-interactive environments set the HF_TOKEN environment variable."
    )
    try:
        login()  # opens a browser tab; falls back to token prompt if no browser
    except Exception as e:
        logger.warning(f"Browser login failed ({e}). Run 'huggingface-cli login' manually, then re-run vhamster-install-models")
        return False

    if not get_token():
        logger.warning("Login did not complete. Re-run vhamster-install-models after authenticating.")
        return False

    logger.info("HuggingFace login successful.")
    return True


def _localize_auto_maps(directory: Path, token: str = None) -> None:
    """Bundle the Python modules referenced by Transformers' auto_map entries."""
    code_repos = {}
    updates = {}

    def local_reference(ref):
        if isinstance(ref, list):  # AutoTokenizer stores [slow, fast] class references.
            return [local_reference(item) for item in ref]
        if isinstance(ref, str) and "--" in ref:
            repo, name = ref.split("--", 1)
            module, _ = name.rsplit(".", 1)
            code_repos.setdefault(repo, set()).add(module + ".py")
            return name
        return ref

    for name in ("config.json", "tokenizer_config.json"):
        path = directory / name
        if not path.is_file():
            continue
        config = json.loads(path.read_text())
        auto_map = config.get("auto_map", {})
        # Older tokenizer configs store the class pair directly under auto_map.
        if isinstance(auto_map, dict):
            localized = {key: local_reference(ref) for key, ref in auto_map.items()}
        else:
            localized = local_reference(auto_map)
        if localized != auto_map:
            config["auto_map"] = localized
            updates[path] = config

    for repo, modules in code_repos.items():
        snapshot_download(
            repo_id=repo, allow_patterns=["*.py"], local_dir=str(directory),
            token=token or None,
        )
        for module in modules:
            if not (directory / module).is_file():
                raise FileNotFoundError(f"Missing custom module {module} from {repo}")

    # Keep the original references available for a retry if the download fails.
    for path, config in updates.items():
        with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as tmp:
            json.dump(config, tmp, indent=2)
            tmp.write("\n")
        shutil.copymode(path, tmp.name)
        os.replace(tmp.name, path)


def _check_weight_snapshot(directory: Path) -> None:
    """The Hub can return a partial local directory after a network error."""
    if not (directory / "config.json").is_file():
        raise FileNotFoundError(f"Missing model config in {directory}")
    for name in ("model.safetensors", "pytorch_model.bin"):
        if (directory / name).is_file():
            return
        index = directory / (name + ".index.json")
        if index.is_file():
            shards = set(json.loads(index.read_text())["weight_map"].values())
            if shards and all((directory / shard).is_file() for shard in shards):
                return
    raise FileNotFoundError(f"Incomplete PyTorch weights in {directory}")


def cache_base_models(model_dir: str, force: bool = False, token: str = None) -> bool:
    """Download and cache the base transformer model(s) required by each fold.

    Reads each fold's config.json to discover the HuggingFace model ID, then
    stores the PyTorch weights and custom code under base_models/<org>--<model>/.
    Returns True if all base models are cached successfully.
    """
    base_models_dir = os.path.join(model_dir, "base_models")

    base_model_ids: set = set()
    for fold_name in REQUIRED_MODEL_FILES:
        config_path = os.path.join(model_dir, fold_name, "config.json")
        if not os.path.isfile(config_path):
            logger.warning(f"config.json not found for {fold_name} — skipping")
            continue
        with open(config_path) as f:
            fold_config = json.load(f)
        model_id = fold_config.get("model")
        if model_id:
            base_model_ids.add(model_id)

    if not base_model_ids:
        logger.warning("No base model IDs found in fold configs. Skipping base model cache.")
        return False

    os.makedirs(base_models_dir, exist_ok=True)
    all_ok = True
    for model_id in sorted(base_model_ids):
        local_name = model_id.replace("/", "--")
        local_dir = Path(base_models_dir) / local_name
        complete = local_dir / ".vhamster-offline-ready"
        if complete.is_file() and not force:
            logger.info(f"Base model already cached: {model_id}")
            continue
        if not ensure_base_model_auth(model_id, token=token):
            all_ok = False
            continue
        logger.info(f"Downloading base model: {model_id}")
        try:
            complete.unlink(missing_ok=True)
            snapshot_download(
                repo_id=model_id, repo_type="model", local_dir=str(local_dir),
                ignore_patterns=["jax_model/*"], token=token or None,
            )
            _check_weight_snapshot(local_dir)
            _localize_auto_maps(local_dir, token=token)
            complete.touch()
            logger.info(f"Base model cached: {local_dir}")
        except Exception as e:
            logger.error(f"Could not prepare '{model_id}' for offline use: {e}")
            all_ok = False
    # Inference prefers a bundled tokenizer when the ensemble provides one.
    if all_ok:
        root = Path(model_dir)
        tokenizer_configs = [root / "tokenizer" / "tokenizer_config.json",
                             *root.glob("fold_*/*/tokenizer_config.json")]
        for path in tokenizer_configs:
            try:
                _localize_auto_maps(path.parent, token=token)
            except Exception as e:
                logger.error(f"Could not prepare tokenizer at {path} for offline use: {e}")
                return False
    return all_ok


def download_genomad_from_zenodo(genomad_db_dir: str):
    """Download and extract the geNomad marker database from Zenodo."""
    os.makedirs(genomad_db_dir, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        for entry in GENOMAD_FILES:
            filename = entry["filename"]
            url = f"{GENOMAD_ZENODO_BASE}/{filename}?download=1"
            tmp_path = os.path.join(tmp, filename)

            _download_file(url, tmp_path, entry["size_mb"])

            logger.info(f"Verifying checksum for {filename}")
            actual = _md5(tmp_path)
            if actual != entry["md5"]:
                sys.exit(
                    f"MD5 mismatch for {filename}.\n"
                    f"  expected: {entry['md5']}\n"
                    f"  got:      {actual}"
                )

            if filename.endswith(".tar.gz"):
                logger.info(f"Extracting {filename}")
                with tarfile.open(tmp_path, "r:gz") as tar:
                    # Extract to a temp subdir so we can inspect the structure
                    extract_dir = os.path.join(tmp, "extracted")
                    os.makedirs(extract_dir, exist_ok=True)
                    for member in tar.getmembers():
                        if member.name.startswith("/") or ".." in member.name:
                            continue
                        tar.extract(member, path=extract_dir)

                # If everything landed in a single top-level directory, use its contents
                extracted_items = os.listdir(extract_dir)
                if len(extracted_items) == 1 and os.path.isdir(os.path.join(extract_dir, extracted_items[0])):
                    extract_dir = os.path.join(extract_dir, extracted_items[0])

                for item in os.listdir(extract_dir):
                    src = os.path.join(extract_dir, item)
                    dst = os.path.join(genomad_db_dir, item)
                    if os.path.exists(dst):
                        if os.path.isdir(dst):
                            shutil.rmtree(dst)
                        else:
                            os.remove(dst)
                    shutil.move(src, dst)

            elif filename.endswith(".tsv.gz"):
                out_name = filename.replace("_v1.9", "").replace(".gz", "")
                # metadata file should be named genomad_marker_metadata.tsv
                if "metadata" in filename:
                    out_name = "genomad_marker_metadata.tsv"
                out_path = os.path.join(genomad_db_dir, out_name)
                logger.info(f"Decompressing {filename} -> {os.path.basename(out_path)}")
                with gzip.open(tmp_path, "rb") as f_in, open(out_path, "wb") as f_out:
                    shutil.copyfileobj(f_in, f_out)

    logger.info(f"geNomad database installed at: {genomad_db_dir}")


def instantiate_install(model_dir: str, force: bool = False):
    abs_path = os.path.abspath(model_dir)
    os.makedirs(abs_path, exist_ok=True)
    logger.info(f"Model installation directory: {abs_path}")

    if check_model_installation(model_dir) and not force:
        logger.info(f"All VHAMSTeR models already present in: {abs_path}")
    else:
        if force:
            logger.info("Force reinstall requested.")
        get_models_huggingface(model_dir)


def install_genomad(model_dir: str, force: bool = False):
    genomad_db_dir = os.path.join(model_dir, "genomad_db")

    if check_genomad_installation(genomad_db_dir) and not force:
        logger.info(f"geNomad database already present at: {genomad_db_dir}")
        return

    download_genomad_from_zenodo(genomad_db_dir)


COMPONENTS = ("vhamster", "genomad", "ntv3")


@click.command()
@click.option("-o", "--outdir", type=click.Path(path_type=str), default=None,
              help="Directory to install models into (default: environment site-packages).")
@click.option("-f", "--force", is_flag=True, default=False,
              help="Force reinstallation even if models already exist.")
@click.option("--only", "only", multiple=True,
              type=click.Choice(COMPONENTS, case_sensitive=False),
              help=(
                  "Download only the named component(s). "
                  "Can be repeated: --only vhamster --only ntv3. "
                  "Choices: vhamster (ensemble weights), genomad (marker database), "
                  "ntv3 (base transformer model). "
                  "Omit to install everything."
              ))
@click.option("--skip-base-model", is_flag=True, default=False,
              help="Skip downloading the NTv3 base transformer model. "
                   "Use only if you have already cached it or intend to authenticate later.")
@click.option("--hf-token", "hf_token", default=None, envvar="HF_TOKEN",
              help="HuggingFace API token. Skips browser login — useful for HPC/workflow "
                   "environments. Can also be set via the HF_TOKEN environment variable "
                   "(preferred, as CLI tokens are visible in process listings).")
@click.option("--debug", is_flag=True, default=False,
              help="Enable verbose debug logging.")
def main(outdir, force, debug, skip_base_model, only, hf_token):
    """Download and install VHAMSTeR models from HuggingFace and the geNomad
    marker database from Zenodo.

    By default all components are installed. Use --only to re-download a single
    component without touching the others, e.g.:

    \b
        vhamster-install-models --only genomad
        vhamster-install-models --only ntv3
        vhamster-install-models --only vhamster --only ntv3
    """
    configure_logging(debug)

    model_dir = os.path.abspath(outdir) if outdir else get_default_model_dir()
    logger.info(f"Model installation directory: {model_dir}")

    # Normalise: empty tuple means "all components".
    install_all = not only
    selected = set(c.lower() for c in only)

    if install_all or "vhamster" in selected:
        instantiate_install(model_dir, force)

    if install_all or "genomad" in selected:
        install_genomad(model_dir, force)

    if skip_base_model:
        logger.info("Skipping base transformer model download (--skip-base-model).")
    elif install_all or "ntv3" in selected:
        logger.info("Downloading NTv3 base transformer model for offline use...")
        if not cache_base_models(model_dir, force, token=hf_token):
            raise click.ClickException("Offline base model installation is incomplete.")

    logger.info("\n" + "=" * 60)
    logger.info("INSTALLATION SUMMARY")
    logger.info("=" * 60)

    # mmseqs2 availability check
    import shutil as _shutil
    if _shutil.which("mmseqs") is not None:
        logger.info("✓ mmseqs2 found in PATH")
    else:
        logger.warning(
            "✗ mmseqs2 not found in PATH — required at runtime for geNomad marker search.\n"
            "  Install via conda:  conda install -c bioconda mmseqs2\n"
            "  Or via mamba:       mamba install -c bioconda mmseqs2"
        )

    fold_dirs = [d for d in os.listdir(model_dir) if d.startswith("fold_")]
    if len(fold_dirs) == 5:
        logger.info(f"✓ Fold models installed: {len(fold_dirs)}/5")
    else:
        logger.warning(f"✗ Fold models incomplete. Found: {len(fold_dirs)}/5")

    calibration_file = os.path.join(model_dir, REQUIRED_ROOT_FILES[0])
    if os.path.exists(calibration_file):
        logger.info(f"✓ Calibration file present")
    else:
        logger.warning(f"✗ Calibration file not found: {calibration_file}")

    genomad_db_dir = os.path.join(model_dir, "genomad_db")
    if check_genomad_installation(genomad_db_dir):
        logger.info(f"✓ geNomad database present")
    else:
        logger.warning(f"✗ geNomad database incomplete at: {genomad_db_dir}")

    base_models_dir = os.path.join(model_dir, "base_models")
    if os.path.isdir(base_models_dir) and os.listdir(base_models_dir):
        cached = [d for d in os.listdir(base_models_dir) if os.path.isdir(os.path.join(base_models_dir, d))]
        logger.info(f"✓ Base model(s) cached locally: {', '.join(cached)}")
    else:
        logger.info(
            "  Base transformer model not cached locally.\n"
            "  Re-run vhamster-install-models to download it, or authenticate first with:\n"
            "    huggingface-cli login"
        )

    logger.info(f"\nTo run vhamster:")
    logger.info(f"  vhamster --fasta <input.fasta> --output <output_dir> --ensemble-dir {model_dir}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
