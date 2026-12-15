"""Public, pinned model preflight. Fail closed if Hub identity or license is unresolved."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import torch

from .decoding import Grammar
from .features import digest
from .panels import identity
from .storage import put

PINS = {
    "smol": (
        "HuggingFaceTB/SmolLM2-135M-Instruct",
        "12fd25f77366fa6b3b4b768ec3050bf629380bac",
        "llama",
    ),
    "qwen": ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987", "qwen2"),
    "instruct": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775", "qwen2"),
}
ALLOWED = {
    "config.json",
    "generation_config.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "added_tokens.json",
    "model.safetensors",
    "LICENSE",
    "LICENSE.md",
    "README.md",
}
REQUIRED = {
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors",
    "README.md",
}


def check_blob(path, size, oid, lfs):
    """Hub LFS hashes file bytes. Native blob identifiers include Git's object header."""
    if path.stat().st_size != size:
        raise ValueError("wrong size")
    sha = digest(path)
    if lfs:
        if lfs != sha:
            raise ValueError("LFS checksum")
    elif not oid or hashlib.sha1(f"blob {size}\0".encode() + path.read_bytes()).hexdigest() != oid:
        raise ValueError("git object checksum")
    return sha


def inspect_license(name, rev, info):
    card = info.card_data
    if (
        info.id != name
        or info.sha != rev
        or not card
        or card.get("license") != "apache-2.0"
        or info.gated
    ):
        raise ValueError("model is unavailable, gated, or outside the license contract")


def fetch(key, cache, metadata_only=False):
    from huggingface_hub import HfApi, hf_hub_download

    name, rev, arch = PINS[key]
    assert re.fullmatch("[0-9a-f]{40}", rev)
    info = HfApi(token=False).model_info(name, revision=rev, files_metadata=True)
    inspect_license(name, rev, info)
    siblings = {r.rfilename: r for r in info.siblings if r.rfilename in ALLOWED}
    if not REQUIRED.issubset(siblings):
        raise ValueError("missing expected weight or tokenizer")
    cache = Path(cache)
    rec = dict(repo=name, revision=rev, architecture=arch, license="apache-2.0", files={})
    for fname in sorted(siblings, key=lambda k: (k == "model.safetensors", k)):
        row = siblings[fname]
        if metadata_only and fname not in ("README.md", "LICENSE", "LICENSE.md", "config.json"):
            continue
        path = Path(
            hf_hub_download(
                repo_id=name, filename=fname, revision=rev, cache_dir=cache, token=False
            )
        )
        if path.parent.name != rev:
            raise ValueError("snapshot mismatch")
        lfs = row.lfs.sha256 if row.lfs is not None else None
        sha = check_blob(path, row.size, row.blob_id, lfs)
        if fname == "README.md":
            if not re.search(r"(?im)^license:\s*['\"]?apache-2\.0['\"]?\s*$", path.read_text()):
                raise ValueError("card license mismatch")
        if fname.startswith("LICENSE") and "Apache License" not in path.read_text():
            raise ValueError("inspect license manually")
        if fname == "config.json" and json.loads(path.read_text())["model_type"] != arch:
            raise ValueError("architecture mismatch")
        rec["files"][fname] = dict(sha256=sha, blob_id=row.blob_id, lfs=lfs, bytes=row.size)
    if not metadata_only:
        put(cache / (key + ".json"), rec)
    return rec


def inspect_files(key, cache):
    from huggingface_hub import try_to_load_from_cache

    name, rev, arch = PINS[key]
    rec = json.loads((Path(cache) / (key + ".json")).read_text())
    if (rec["repo"], rec["revision"], rec["architecture"], rec["license"]) != (
        name,
        rev,
        arch,
        "apache-2.0",
    ):
        raise ValueError("bad model receipt")
    if not REQUIRED <= set(rec["files"]) <= ALLOWED:
        raise ValueError("incomplete inventory")
    for filename, item in rec["files"].items():
        path = try_to_load_from_cache(name, filename, revision=rev, cache_dir=cache)
        if not isinstance(path, str) or Path(path).parent.name != rev:
            raise ValueError("cache mismatch")
        if check_blob(Path(path), item["bytes"], item["blob_id"], item["lfs"]) != item["sha256"]:
            raise ValueError("changed file")
    return rec


def load(key, cache, dtype=torch.float32):
    """Recheck bytes. Only load safetensors and built-in tokenizer/model implementations."""
    import transformers as tr

    if dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("dtype")
    rec = inspect_files(key, cache)
    name, rev, arch = PINS[key]
    if Path(name).exists():
        raise ValueError("local repo shadows pinned model")
    opts = dict(
        revision=rev, local_files_only=True, cache_dir=cache, token=False, trust_remote_code=False
    )
    tok = tr.AutoTokenizer.from_pretrained(name, **opts)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    lm = tr.AutoModelForCausalLM.from_pretrained(name, **opts, dtype=dtype, use_safetensors=True)
    # Transformers 5.27 no longer sets _commit_hash. Verify both actual file resolutions
    # against the separately checked snapshot, and honor the attribute where available.
    from transformers.utils.hub import cached_file

    resolved = {}
    for obj in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"):
        path = Path(
            cached_file(
                name, obj, cache_dir=cache, revision=rev, local_files_only=True, token=False
            )
        )
        if path.parent.name != rev or digest(path) != rec["files"][obj]["sha256"]:
            raise ValueError("different file resolved by transformers")
        resolved[obj] = path.parent.name
    rec["resolved_snapshots"] = resolved
    if (
        getattr(lm.config, "_commit_hash", None) not in (None, rev)
        or lm.config.model_type != arch
        or lm.config.name_or_path != name
    ):
        raise ValueError("model resolver did not return the pinned revision")
    actual = tok.init_kwargs.get("_commit_hash")
    if actual is not None and actual != rev:
        raise ValueError("tokenizer revision mismatch")
    if not tok.is_fast or tok.name_or_path != name:
        raise ValueError("tokenizer resolution")
    rec["tokenizer"] = dict(
        revision=rev,
        snapshot=rec["files"]["tokenizer.json"]["sha256"],
        resolved_by="revision-specific verified local snapshot",
        resolved_tokenizer_sha256=hashlib.sha256(
            tok.backend_tokenizer.to_str().encode()
        ).hexdigest(),
        vocabulary_id=identity(tok.get_vocab()),
        eos=tok.eos_token_id,
        pad=tok.pad_token_id,
    )
    rec.update(
        transformers=tr.__version__,
        dtype=str(dtype),
        parameters=sum(p.numel() for p in lm.parameters()),
    )
    return lm.eval().requires_grad_(False), tok, rec


def grammar(tok):
    slots = []
    for main, backup in [
        ([" benign", " drift", " corrupt", " critical"], [" A", " B", " C", " D"]),
        ([" low", " high"], [" 0", " 1"]),
        ([" direct", " shared"], [" X", " Y"]),
    ]:
        ids = []
        for word, other in zip(main, backup, strict=True):
            match = None
            for label in (word, other):
                tokens = tok.encode(label, add_special_tokens=False)
                if (
                    len(tokens) == 1
                    and tok.decode(tokens) == label
                    and tokens[0] not in tok.all_special_ids
                ):
                    match = tokens[0]
                    break
            if match is None:
                raise ValueError(f"no qualified single-token symbol for {word}")
            ids.append(match)
        slots.append(tuple(ids))
    return Grammar(tuple(slots), int(tok.eos_token_id), int(tok.pad_token_id))


def check_prompt(tok, g, prompt):
    """Require unambiguous round-trip of all terminals with this tokenizer."""
    encoded = tok.encode(prompt, add_special_tokens=False)
    if not encoded or len(encoded) > 128 or tok.decode(encoded) != prompt:
        raise ValueError("prompt encoding")
    if set(encoded).intersection(tok.all_special_ids):
        raise ValueError("embedded special token")
    for a in g.slots[0]:
        for b in g.slots[1]:
            for c in g.slots[2]:
                terminal = encoded + [a, b, c]
                if tok.encode(tok.decode(terminal), add_special_tokens=False) != terminal:
                    raise ValueError("canonical round trip")
    return encoded


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("key", choices=PINS)
    p.add_argument("cache", type=Path)
    p.add_argument("--metadata-only", action="store_true")
    a = p.parse_args()
    print(json.dumps(fetch(a.key, a.cache, a.metadata_only), indent=2))
