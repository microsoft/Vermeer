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


# Which label type each conditioning mode consumes, and the array rank of each
# label type. Used to refuse a by-uid tree that holds the wrong kind of label for
# the model being trained or evaluated: a code root has a single by-uid tree, so
# without this check a mean-pool run on a root whose by-uid tree was built from
# esm_embed_full labels would silently pick up the per-residue arrays.
MODEL_LABEL_TYPES = {
    'ca_esm_embed_full': 'esm_embed_full',
    'ca_esm_embed_mean_pool': 'esm_embed_mean_pool',
    'ca_learnable_protein_embed': 'esm_embed_mean_pool',
}
LABEL_TYPE_NDIM = {
    'esm_embed_full': 2,
    'esm_embed_mean_pool': 1,
    'localization_onehot': 1,
}


def expected_label_type(model_type):
    """Label type a conditioning mode reads, or None when it is unconstrained."""
    return MODEL_LABEL_TYPES.get(model_type)


def _first_label_file(label_dir):
    """Path of one real label file in ``label_dir`` (None when there is none)."""
    try:
        with os.scandir(label_dir) as it:
            for entry in it:
                if entry.name.endswith('.npy') and not entry.name.startswith('.'):
                    return entry.path
    except OSError:
        pass
    return None


def infer_label_type(label_dir):
    """Best-effort label type of the arrays in ``label_dir``, from one file's shape.

    2-D arrays are per-residue ``esm_embed_full`` labels; 1-D arrays of embedding
    width are ``esm_embed_mean_pool``. Anything else (e.g. the 31-wide
    localization one-hot, or the ``[-1]`` unconditional placeholder) returns None.
    numpy is imported lazily so this module stays importable without it.
    """
    path = _first_label_file(label_dir)
    if path is None:
        return None
    import numpy as np
    arr = np.load(path, mmap_mode='r')
    if arr.ndim == 2:
        return 'esm_embed_full'
    if arr.ndim == 1 and arr.shape[0] >= 256:
        return 'esm_embed_mean_pool'
    return None


def by_uid_label_mismatch(by_uid_root, split_dir, expected_type):
    """Why the by-uid tree cannot serve ``expected_type`` labels, or None if it can.

    Uses the label type recorded in the tree's manifest when there is one. Trees
    written before the manifest recorded it are checked by the rank of one array
    instead, which still separates per-residue from mean-pool labels.
    """
    if expected_type is None:
        return None
    recorded = read_label_manifest(by_uid_root).get('label_type')
    if recorded is not None:
        if recorded != expected_type:
            return f"it holds '{recorded}' labels but '{expected_type}' is required"
        return None
    want_ndim = LABEL_TYPE_NDIM.get(expected_type)
    path = _first_label_file(split_dir)
    if want_ndim is None or path is None:
        return None
    import numpy as np
    ndim = np.load(path, mmap_mode='r').ndim
    if ndim != want_ndim:
        return (f"its arrays are {ndim}-D but '{expected_type}' labels are "
                f"{want_ndim}-D (the tree records no label type)")
    return None


def resolve_label_dir(code_root, image_size, split, expected_type=None):
    """Label directory for one split of a code tree, and the key it is read with.

    Prefers the deduplicated by-uid tree (``ca{size}_labels_by_uid/{split}``) when it
    exists and falls back to the per-image tree (``ca{size}_labels/{split}``), which is
    the same precedence dataset/ca_image.py:build_ca_code applies at training time. Eval
    and generation scripts go through this so a tree that only exists in deduplicated
    form -- the per-residue esm_embed_full labels, which are far smaller that way --
    is readable by them at all.

    ``expected_type`` is the label type the caller needs (see ``expected_label_type``).
    When given, a by-uid tree holding a different label type is not used: the
    per-image tree is returned instead if it exists, otherwise this raises, because
    serving the wrong kind of label is never what the caller wants.

    Returns (label_dir, label_key). The key is 'uniprot' for a per-image tree, where
    lookups are by filename and the key is unused.
    """
    by_uid_root = labels_by_uid_dir(code_root, image_size)
    by_uid_split = os.path.join(by_uid_root, split)
    per_image_split = os.path.join(per_image_labels_dir(code_root, image_size), split)
    if os.path.isdir(by_uid_split):
        mismatch = by_uid_label_mismatch(by_uid_root, by_uid_split, expected_type)
        if mismatch is None:
            return by_uid_split, read_label_key(by_uid_root)
        if not os.path.isdir(per_image_split):
            raise ValueError(
                f"By-uid label tree {by_uid_split} cannot be used: {mismatch}, and "
                f"there is no per-image tree at {per_image_split} to fall back to."
            )
        print(f"[resolve_label_dir] {split}: ignoring by-uid label tree "
              f"{by_uid_split} ({mismatch}); using per-image labels at {per_image_split}")
    return per_image_split, DEFAULT_LABEL_KEY


def by_uid_root_of(label_dir):
    """Root of the by-uid tree that ``label_dir`` lies in, or None.

    Walks up from ``label_dir`` to the nearest path component naming a by-uid tree,
    so a nested split (``ca256_labels_by_uid/val1/subset``) resolves to the same
    root -- where the key manifest lives -- as a flat one.
    """
    path = os.path.normpath(label_dir)
    while True:
        parent, name = os.path.split(path)
        if LABELS_BY_UID_SUFFIX in name:
            return path
        if not name or parent == path:
            return None
        path = parent


def is_by_uid_dir(label_dir):
    """Whether a label directory path points into a by-uid tree (at any depth)."""
    root = by_uid_root_of(label_dir)
    # The tree root itself is not a label directory; only paths below it are.
    return root is not None and os.path.normpath(label_dir) != root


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


def _write_manifest(by_uid_dir, manifest):
    """Write the manifest atomically, so a reader never sees a partial file."""
    os.makedirs(by_uid_dir, exist_ok=True)
    path = os.path.join(by_uid_dir, LABEL_KEY_FILE)
    tmp = f'{path}.tmp.{os.getpid()}'
    with open(tmp, 'w') as f:
        json.dump(manifest, f)
    os.replace(tmp, path)


def write_label_key(by_uid_dir, name, label_type=None, label_file=None):
    """Record which key a by-uid label tree was built with.

    ``label_type`` (e.g. 'esm_embed_full') and ``label_file`` (the HDF5 the labels
    came from) are recorded too when known. Readers use the label type to refuse a
    tree holding the wrong kind of label; the label file is provenance only, so a
    tree built from a different ESM model can be told apart by inspection.
    """
    manifest = {'label_key': name}
    if label_type is not None:
        manifest['label_type'] = label_type
    if label_file is not None:
        manifest['label_file'] = os.path.abspath(label_file)
    _write_manifest(by_uid_dir, manifest)


def init_by_uid_tree(by_uid_dir, name, label_type=None, label_file=None):
    """Claim a by-uid tree for writing: check it is compatible, then write the manifest.

    Called before the first label is written, so an interrupted build still leaves
    a tree that reads back with the key that wrote it. Refuses to write into a
    tree that already holds labels built with a different key or label type --
    mixing them would leave stale files that a reader cannot tell from fresh ones.
    Delete the tree to rebuild it differently.
    """
    populated = False
    if os.path.isdir(by_uid_dir):
        with os.scandir(by_uid_dir) as it:
            populated = any(entry.name != LABEL_KEY_FILE and
                            not entry.name.startswith(LABEL_KEY_FILE + '.tmp.')
                            for entry in it)
    if populated:
        existing = read_label_manifest(by_uid_dir)
        existing_key = existing.get('label_key', DEFAULT_LABEL_KEY)
        if existing_key != name:
            raise ValueError(
                f"By-uid label tree {by_uid_dir} was built with label key "
                f"'{existing_key}', not '{name}'. Delete it before rebuilding "
                f"with a different key."
            )
        existing_type = existing.get('label_type')
        if (existing_type is not None and label_type is not None
                and existing_type != label_type):
            raise ValueError(
                f"By-uid label tree {by_uid_dir} holds '{existing_type}' labels, "
                f"not '{label_type}'. Delete it before rebuilding with a "
                f"different label type."
            )
    write_label_key(by_uid_dir, name, label_type=label_type, label_file=label_file)


def read_label_manifest(by_uid_dir):
    """The manifest dict of a by-uid label tree ({} when it has none)."""
    path = os.path.join(by_uid_dir, LABEL_KEY_FILE)
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        manifest = json.load(f)
    return manifest if isinstance(manifest, dict) else {}


def read_label_key(by_uid_dir):
    """Which key a by-uid label tree was built with.

    Trees written before this manifest existed are UniProt-keyed, so a missing
    file means 'uniprot' rather than an error. Reading the key from the tree
    instead of a training flag is deliberate: a mismatch between the key that
    wrote the tree and the key that reads it does not raise, it silently serves
    the wrong protein's embedding.
    """
    return read_label_manifest(by_uid_dir).get('label_key', DEFAULT_LABEL_KEY)
