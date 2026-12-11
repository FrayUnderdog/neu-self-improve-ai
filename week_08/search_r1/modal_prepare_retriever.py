import modal

app = modal.App("search-r1-prepare-retriever")

volume = modal.Volume.from_name(
    "search-r1-retrieval"
)

image = (
    modal.Image.debian_slim(
        python_version="3.12"
    )
    .pip_install(
        "huggingface_hub==2.7.0",
        "hf_xet==1.8.2",
    )
)


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    timeout=7200,
    volumes={"/retrieval": volume},
)
def prepare():
    import tarfile
    import json
    import shutil

    from pathlib import Path
    from huggingface_hub import (
        hf_hub_download,
        HfApi,
    )

    root = Path("/retrieval")
    downloads = root / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)

    index_repo = "PeterJinGo/wiki-18-e5-index"
    corpus_repo = "PeterJinGo/wiki-18-corpus"

    api = HfApi()

    index_revision = "a4d31160a035f30764604f4827cd8f1d0315eb86"
    corpus_revision = "69c1c00ffe7c5554c68d8548355cb22e46aabc51"

    print("Index revision:", index_revision)
    print("Corpus revision:", corpus_revision)

    # Step 1: Download the official FAISS index.
    index_parts = []

    for filename in ["part_aa", "part_ab"]:
        print("Downloading:", filename, flush=True)

        path = hf_hub_download(
            repo_id=index_repo,
            repo_type="dataset",
            revision=index_revision,
            filename=filename,
            local_dir=downloads / "index",
        )

        index_parts.append(Path(path))

        print(
            filename,
            Path(path).stat().st_size,
            "bytes",
            flush=True,
        )

        volume.commit()

    # Step 2: Merge the index shards.
    index_path = root / "e5_Flat.index"

    expected_size = sum(
        p.stat().st_size for p in index_parts
    )

    if (
        not index_path.exists()
        or index_path.stat().st_size != expected_size
    ):
        print("Merging index shards...", flush=True)

        temp_path = root / "e5_Flat.index.tmp"

        with temp_path.open("wb") as output:
            for part in index_parts:
                with part.open("rb") as source:
                    shutil.copyfileobj(
                        source,
                        output,
                        length=8 * 1024 * 1024,
                    )

        assert temp_path.stat().st_size == expected_size

        temp_path.replace(index_path)

    volume.commit()

    # Step 3: Download the Wikipedia corpus.
    print("Downloading Wikipedia corpus...", flush=True)

    compressed_path = hf_hub_download(
        repo_id=corpus_repo,
        repo_type="dataset",
        revision=corpus_revision,
        filename="wiki-18.jsonl.gz",
        local_dir=downloads / "corpus",
    )

    volume.commit()

    # Step 4: Extract the JSONL member from the tar.gz archive.
    corpus_path = root / "wiki-18.jsonl"

    def is_valid_jsonl(path):
        if not path.exists():
            return False

        try:
            with path.open(encoding="utf-8") as f:
                record = json.loads(f.readline())

            return (
                isinstance(record, dict)
                and "id" in record
                and "contents" in record
            )

        except (UnicodeDecodeError, ValueError, OSError):
            return False

    if not is_valid_jsonl(corpus_path):
        print("Extracting JSONL from TAR archive...", flush=True)

        temp_path = root / "wiki-18.jsonl.tmp"
        found = False

        with tarfile.open(compressed_path, mode="r|gz") as archive:
            for member in archive:
                if not member.isfile():
                    continue

                print("Archive member:", member.name, flush=True)

                if Path(member.name).name != "wiki_dump.jsonl":
                    continue

                print("Extracting:", member.name, flush=True)
                print("Expected bytes:", member.size, flush=True)

                source = archive.extractfile(member)

                if source is None:
                    raise RuntimeError("Cannot read corpus member")

                with source:
                    with temp_path.open("wb") as output:
                        shutil.copyfileobj(
                            source,
                            output,
                            length=8 * 1024 * 1024,
                        )

                assert temp_path.stat().st_size == member.size
                assert is_valid_jsonl(temp_path)

                temp_path.replace(corpus_path)

                found = True
                break

        if not found:
            raise RuntimeError("wiki_dump.jsonl not found in archive")

        volume.commit()

        print("Corpus extraction completed.", flush=True)

    else:
        print("Valid JSONL corpus already exists.", flush=True)

    with corpus_path.open(encoding="utf-8") as f:
        first_record = json.loads(f.readline())

    print("Corpus record fields:", list(first_record.keys()))

    # Record source revisions and artifact sizes.
    manifest = {
        "index_repo": index_repo,
        "index_revision": index_revision,
        "corpus_repo": corpus_repo,
        "corpus_revision": corpus_revision,
        "embedding_model": "intfloat/e5-base-v2",
        "top_k": 3,
        "index_bytes": index_path.stat().st_size,
        "corpus_bytes": corpus_path.stat().st_size,
    }

    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    volume.commit()

    print(json.dumps(manifest, indent=2))
    print("Retriever preparation completed.")

    return manifest
