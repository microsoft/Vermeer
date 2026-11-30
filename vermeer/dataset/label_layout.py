"""
On-disk layout of the conditioning-label trees written next to the VQ codes.

Two layouts hold the same arrays:

* per-image  ``ca{size}_labels/{split}/{image}.npy``  -- one label per code file,
  named after it. Written by ``extract_codes_ca.py`` by default.
* by-uid     ``ca{size}_labels_by_uid/{split}/{key}.npy`` -- one label per
  protein. Written by ``extract_labels.py --dedup-by-uniprot`` or
  ``extract_codes_ca.py --dedup-labels``.

An ESM label depends only on the protein, so every image of the same protein
carries a byte-identical array. For the per-residue ``esm_embed_full`` labels
(~3 MB each) the HPA train split has 74,332 images but only ~11,660 unique
proteins, so the by-uid layout is ~6.4x smaller (229 GB -> 36 GB) -- small
enough to stay in page cache instead of being re-read from NFS every step.

Readers (``dataset/ca_image.py``, ``generate_ca.load_validation_codes``, the eval
scripts, ``vermeer_agent``) prefer the by-uid tree when it exists and fall back
to the per-image tree; see ``resolve_label_dir``.

This module is deliberately stdlib-only so the agent's tool layer can import it
without pulling in torch. ``dataset.protein_vocab`` re-exports everything here.
"""
import json
import os
import re


def extract_uniprot_id(filename):
    """UniProt id is the first underscore-separated token of the filename.

    e.g. Q13950_HPA022040_A-431_fov_1.npy -> Q13950
    """
    return os.path.basename(filename).split('_')[0]


LABELS_BY_UID_SUFFIX = '_labels_by_uid'


def labels_by_uid_dir(code_path, image_size):
    """Path of the by-UniProt-id label tree for a given code root."""
    return os.path.join(code_path, f'ca{image_size}{LABELS_BY_UID_SUFFIX}')


def per_image_labels_dir(code_path, image_size):
    """Path of the per-image label tree for a given code root."""
    return os.path.join(code_path, f'ca{image_size}_labels')


# The by-uid tree is keyed by whatever identifies "the protein whose embedding
# this is". On HPA that is the UniProt id, i.e. the first token of the filename.
# On the TF isoform screen it is NOT: those filenames are
# {gene}_{TFORF id}_cell_{n}.npy, and the whole point of the screen is that one
# gene contributes many isoforms (19 CREM constructs, 13 NR1I3, 12 TP53), each
# with its own sequence and therefore its own embedding. Keying those by first
# token would collapse every isoform of a gene onto one label. Hence the key is
# selectable, and the tree records which key built it (see LABEL_KEY_FILE).
LABEL_KEY_FILE = '_label_key.json'
DEFAULT_LABEL_KEY = 'uniprot'

_CELL_SUFFIX_RE = re.compile(r'^(?P<construct>.+)_cell_\d+$')


def extract_construct_id(filename):
    """Construct id = the filename with a trailing ``_cell_<n>`` stripped.

    e.g. CREM_TFORF1234_cell_0007.npy -> CREM_TFORF1234
         AEBP2_TFORF1312.npy          -> AEBP2_TFORF1312   (already a construct)

    Applied to an HDF5 key that is already a construct id this is the identity,
    which is what lets the construct-keyed ESM cache be read with the same
    lookup path as a per-image HDF5.
    """
    stem = os.path.splitext(os.path.basename(filename))[0]
    match = _CELL_SUFFIX_RE.match(stem)
    return match.group('construct') if match else stem


LABEL_KEY_FNS = {
    'uniprot': extract_uniprot_id,
    'construct': extract_construct_id,
}


def label_key_fn(name):
    """Resolve a --label-key name to its extractor."""
    try:
        return LABEL_KEY_FNS[name]
    except KeyError:
        raise ValueError(
            f"Unknown label key '{name}'. Choices: {sorted(LABEL_KEY_FNS)}"
        ) from None


def resolve_label_dir(code_root, image_size, split):
    """Label directory for one split of a code tree, and the key it is read with.

    Prefers the deduplicated by-uid tree (``ca{size}_labels_by_uid/{split}``) when it
    exists and falls back to the per-image tree (``ca{size}_labels/{split}``), which is
    the same precedence dataset/ca_image.py:build_ca_code applies at training time. Eval
    and generation scripts go through this so a tree that only exists in deduplicated
    form -- the per-residue esm_embed_full labels, which are far smaller that way --
    is readable by them at all.

    Returns (label_dir, label_key). The key is 'uniprot' for a per-image tree, where
    lookups are by filename and the key is unused.
    """
    by_uid_root = labels_by_uid_dir(code_root, image_size)
    by_uid_split = os.path.join(by_uid_root, split)
    if os.path.isdir(by_uid_split):
        return by_uid_split, read_label_key(by_uid_root)
    return os.path.join(per_image_labels_dir(code_root, image_size), split), DEFAULT_LABEL_KEY


def is_by_uid_dir(label_dir):
    """Whether a label directory path points into a by-uid tree."""
    return LABELS_BY_UID_SUFFIX in os.path.basename(os.path.dirname(os.path.normpath(label_dir)))


def label_filename_for(code_filename, by_uid, key_fn=extract_uniprot_id):
    """Basename of the label file that belongs to ``code_filename``.

    Per-image trees name each label after its code file; by-uid trees name it
    after the protein key.
    """
    if by_uid:
        return f'{key_fn(code_filename)}.npy'
    return os.path.basename(code_filename)


def pair_label_files(code_names, label_names, by_uid, key_fn=extract_uniprot_id):
    """Map each code basename to its label basename, keeping only code files whose
    label exists in ``label_names``.

    Per-image trees pair by identical filename; by-uid trees pair each code file
    with ``{key}.npy``, so many code files share one label. Never pairs by
    position.
    """
    label_names = set(label_names)
    pairs = {}
    for name in code_names:
        label_name = label_filename_for(name, by_uid, key_fn)
        if label_name in label_names:
            pairs[name] = label_name
    return pairs


def write_label_key(by_uid_dir, name):
    """Record which key a by-uid label tree was built with."""
    os.makedirs(by_uid_dir, exist_ok=True)
    with open(os.path.join(by_uid_dir, LABEL_KEY_FILE), 'w') as f:
        json.dump({'label_key': name}, f)


def read_label_key(by_uid_dir):
    """Which key a by-uid label tree was built with.

    Trees written before this manifest existed are UniProt-keyed, so a missing
    file means 'uniprot' rather than an error. Reading the key from the tree
    instead of a training flag is deliberate: a mismatch between the key that
    wrote the tree and the key that reads it does not raise, it silently serves
    the wrong protein's embedding.
    """
    path = os.path.join(by_uid_dir, LABEL_KEY_FILE)
    if not os.path.exists(path):
        return DEFAULT_LABEL_KEY
    with open(path) as f:
        return json.load(f).get('label_key', DEFAULT_LABEL_KEY)
