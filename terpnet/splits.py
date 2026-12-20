"""Split audit for paired image/mask paths. Never delete or change dataset files."""
from hashlib import sha256
from pathlib import Path


def image_hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def filter_training(train, tests):
    """Give held-out images priority. Keep the first sorted train copy per file hash."""
    seen = {}
    for split, pairs in tests.items():
        for image, _ in pairs:
            seen.setdefault(image_hash(image), (split, Path(image).name))
    keep, exclusions = [], []
    for image, mask in sorted(train):
        digest = image_hash(image)
        if digest in seen:
            split, name = seen[digest]
            exclusions.append(dict(excluded=Path(image).name, retained=name,
                                   retained_split=split, sha256=digest))
        else:
            seen[digest] = ("Train", Path(image).name)
            keep.append((image, mask))
    return keep, exclusions
