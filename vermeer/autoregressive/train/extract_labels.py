"""
Extract labels for existing VQ code files without re-running VQ encoding.

Given an existing codes directory (produced by extract_codes_ca.py), this script
iterates over all .npy code files and looks up their corresponding labels in an
HDF5 file, saving them to a parallel labels directory.

This is much faster than re-running extract_codes_ca.py (minutes vs hours) since
it skips image loading, augmentation, and VQ encoding entirely.

With --dedup-by-uniprot the labels are written once per protein
(ca{size}_labels_by_uid/{split}/{uid}.npy) instead of once per image. An ESM
label depends only on the protein, so the per-image tree stores each array ~6.4x
over on the train split (74,332 images, ~11,660 unique proteins). For the
per-residue `esm_embed_full` labels that is 229 GB vs 36 GB, and only the
deduped tree is small enough to stay in page cache -- see dataset/ca_image.py,
which prefers the by-uid tree automatically when it exists.

Usage:
    python autoregressive/train/extract_labels.py \
        --code-path /path/to/hpa_preprocessed_split_256_code_flip_ten_crop_rotate \
        --image-size 256 \
        --label-type esm_embed_mean_pool \
        --label-file /path/to/protein_prefix.h5

    # deduplicated (recommended for esm_embed_full / light-attention training)
    python autoregressive/train/extract_labels.py \
        --code-path /path/to/..._code_flip_ten_crop_rotate \
        --image-size 256 \
        --label-type esm_embed_full \
        --label-file /path/to/protein_prefix.h5 \
        --dedup-by-uniprot

    # dedup an existing per-image label tree in place (no HDF5 needed).
    # Cheapest option when ca{size}_labels/ already exists: it copies ~12k files
    # instead of doing ~74k random reads against a 281 GB HDF5.
    python autoregressive/train/extract_labels.py \
        --code-path /path/to/..._code_flip_ten_crop_rotate \
        --image-size 256 \
        --source labels --dedup-by-uniprot
"""
import numpy as np
import argparse
import hashlib
import os
import shutil
from pathlib import Path
import h5py
from tqdm import tqdm

from dataset.label_layout import (infer_label_type, init_by_uid_tree, label_key_fn,
                                   labels_by_uid_dir)


# Label types small enough that a duplicate can be compared in full against the
# first label written for its protein. Per-residue esm_embed_full arrays are
# megabytes each, so their duplicates are compared by shape only (from HDF5
# metadata, no data read) -- which still catches two different sequences landing
# on one key unless they happen to share a length.
_SMALL_LABEL_TYPES = ('esm_embed_mean_pool', 'localization_onehot')

_FINGERPRINT_BYTES = 64 * 1024


def _tmp_path(path):
    """Hidden sibling temp path; dot-prefixed so no reader mistakes it for a label."""
    path = Path(path)
    return path.with_name(f'.{path.stem}.tmp.{os.getpid()}.npy')


def _atomic_save(path, array):
    """np.save via a temp file + rename, so a killed job never leaves a truncated label."""
    tmp = _tmp_path(path)
    np.save(tmp, array)
    os.replace(tmp, path)


def _atomic_copy(src, dst):
    tmp = _tmp_path(dst)
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def _fingerprint(path):
    """(size, digest of the first 64 KiB) of a label file.

    Covers a mean-pool or one-hot label entirely. For a per-residue label it
    covers the npy header (hence the shape) and the first residues, which differ
    between any two distinct sequences' embeddings -- without reading the whole
    ~230 GB per-image tree back off NFS.
    """
    with open(path, 'rb') as f:
        head = f.read(_FINGERPRINT_BYTES)
    return os.path.getsize(path), hashlib.sha1(head).hexdigest()


def _squeezed_shape(shape):
    return tuple(d for d in shape if d != 1)


def _not_identical(key_name, key, first, other, what):
    return ValueError(
        f"Labels for {key_name} key '{key}' are not identical across its images: "
        f"{other} differs from {first} ({what}). Deduplicating would silently give "
        f"one of them the other's label. Either these labels are not per-protein, "
        f"or --label-key {key_name} does not identify the protein for this dataset "
        f"(e.g. the TF isoform screen needs --label-key construct). Pass "
        f"--skip-identity-check only if the difference is known to be harmless."
    )


def dedup_from_label_dir(args):
    """Build the by-uid tree from an existing per-image label tree.

    Labels are byte-identical across every image of a protein (verified on the
    HPA esm_embed_full tree: 74,332 files -> 11,660 proteins, 6.37x), so this is
    a straight file copy of the first image seen per (split, uid). shutil.copyfile
    rather than np.load/np.save: it preserves the bytes exactly and avoids
    decoding ~2 MB arrays just to re-encode them.

    That identity is checked, not assumed: every skipped duplicate is compared
    with the file that was copied for its key by size and leading bytes (see
    _fingerprint), and a mismatch aborts unless --skip-identity-check is given.
    """
    src_dir = Path(args.code_path) / f'ca{args.image_size}_labels'
    dst_dir = Path(labels_by_uid_dir(args.code_path, args.image_size))
    key_of = label_key_fn(args.label_key)
    if not src_dir.exists():
        raise FileNotFoundError(f"Label directory not found: {src_dir}")

    label_files = sorted(src_dir.glob("**/*.npy"))
    if len(label_files) == 0:
        raise ValueError(f"No .npy files found in {src_dir}")
    print(f"Found {len(label_files)} label files in {src_dir}")

    # Claim the tree and record its key before the first copy, so an interrupted
    # run still reads back with the right key. --label-type is optional here; when
    # it is not given the type is inferred from one array's shape.
    label_type = getattr(args, 'label_type', None) or infer_label_type(label_files[0].parent)
    init_by_uid_tree(dst_dir, args.label_key, label_type=label_type)
    verify = not getattr(args, 'skip_identity_check', False)

    # (split, key) -> (first source file, its fingerprint)
    written = {}
    copied = deduped = 0
    for label_file in tqdm(label_files, desc="Deduplicating labels"):
        rel_path = label_file.relative_to(src_dir)
        key = (rel_path.parent, key_of(rel_path.name))
        if key in written:
            if verify:
                first_file, first_print = written[key]
                if first_print is None:
                    first_print = _fingerprint(first_file)
                    written[key] = (first_file, first_print)
                if _fingerprint(label_file) != first_print:
                    raise _not_identical(args.label_key, key[1], first_file, label_file,
                                         "file size or leading bytes")
            deduped += 1
            continue
        save_path = dst_dir / rel_path.parent / f'{key[1]}.npy'
        save_path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_copy(label_file, save_path)
        written[key] = (label_file, None)
        copied += 1

    print(f"Done. Wrote {copied} labels to {dst_dir} (key: {args.label_key})")
    print(f"Deduplicated {deduped} duplicate labels "
          f"({len(label_files)} images -> {copied} unique proteins)")


def main(args):
    if args.source == 'labels':
        if not args.dedup_by_uniprot:
            raise ValueError("--source labels only makes sense with --dedup-by-uniprot "
                             "(without it the output would just copy the input)")
        return dedup_from_label_dir(args)

    if args.label_file is None or args.label_type is None:
        raise ValueError("--source h5 requires --label-file and --label-type")

    codes_dir = Path(args.code_path) / f'ca{args.image_size}_codes'
    key_of = label_key_fn(args.label_key)
    if args.dedup_by_uniprot:
        labels_dir = Path(labels_by_uid_dir(args.code_path, args.image_size))
    else:
        labels_dir = Path(args.code_path) / f'ca{args.image_size}_labels'

    if not codes_dir.exists():
        raise FileNotFoundError(f"Codes directory not found: {codes_dir}")

    # Discover all code files
    code_files = sorted(codes_dir.glob("**/*.npy"))
    if len(code_files) == 0:
        raise ValueError(f"No .npy files found in {codes_dir}")
    print(f"Found {len(code_files)} code files in {codes_dir}")

    # Validate label file and type
    with h5py.File(args.label_file, 'r') as h5f:
        if args.label_type not in h5f:
            available = list(h5f.keys())
            raise ValueError(
                f"Label type '{args.label_type}' not found in {args.label_file}. "
                f"Available groups: {available}"
            )

    if args.dedup_by_uniprot:
        # Claim the tree and record its key before the first label is written, so
        # an interrupted run still reads back with the right key.
        init_by_uid_tree(labels_dir, args.label_key, label_type=args.label_type,
                         label_file=args.label_file)
    verify = not getattr(args, 'skip_identity_check', False)

    # Open HDF5 once and iterate over code files
    skipped = 0
    saved = 0
    deduped = 0
    # (split_dir, uid) -> (HDF5 key the label was written from, its squeezed
    # shape, the array itself for the small label types). Dedup is per split so
    # the on-disk tree keeps its split/ structure and each split stays
    # self-contained.
    written = {}
    fallback_used = 0
    with h5py.File(args.label_file, 'r') as h5f:
        group = h5f[args.label_type]

        # uid -> one key of that protein in the HDF5 group. Only built when
        # --fallback-by-uniprot is on, because listing the group is O(n_keys).
        #
        # Needed by --group-sibling-crops code trees: those name each TRAIN file
        # after the FOV (..._fov_1.npy) while an HDF5 built from the crop dataset
        # is keyed per crop (..._fov_1_crop3.npy), so the exact-name lookup below
        # misses every grouped file. Every image of a protein carries a
        # byte-identical label -- it is an embedding of the UniProt sequence,
        # nothing about the image -- so any key of the same protein is the
        # correct label, not an approximation of it.
        # With --label-key construct this index is also what lets a
        # construct-keyed HDF5 (the ESM construct cache, whose keys are bare
        # construct ids rather than image filenames) be read at all: the key
        # extractor is the identity on those keys, so every construct indexes
        # itself and the per-filename lookup below falls through to it.
        uid_to_key = None
        if args.fallback_by_uniprot:
            uid_to_key = {}
            for key in group.keys():
                uid_to_key.setdefault(key_of(key), key)
            print(f"Built {args.label_key} fallback index over {len(uid_to_key)} proteins")

        for code_file in tqdm(code_files, desc="Extracting labels"):
            rel_path = code_file.relative_to(codes_dir)
            filename = rel_path.name  # e.g., Q13950_HPA022040_A-431_fov_1.npy

            if args.dedup_by_uniprot:
                # Every image of a protein carries a byte-identical label, so
                # write the first one seen and skip its duplicates. The key is
                # added only after a successful write, so if the first image of a
                # protein is missing from the HDF5 the next one still gets tried.
                # "Byte-identical" is checked rather than assumed: a duplicate
                # with its own HDF5 entry must match the label already written.
                uid = key_of(filename)
                key = (rel_path.parent, uid)
                if key in written:
                    if verify and filename in group:
                        first_name, first_shape, first_array = written[key]
                        if _squeezed_shape(group[filename].shape) != first_shape:
                            raise _not_identical(args.label_key, uid, first_name,
                                                 filename, "shape")
                        if first_array is not None and not np.array_equal(
                                np.array(group[filename], dtype=np.float32).squeeze(),
                                first_array, equal_nan=True):
                            raise _not_identical(args.label_key, uid, first_name,
                                                 filename, "values")
                    deduped += 1
                    continue
                out_rel_path = rel_path.parent / f'{uid}.npy'
            else:
                out_rel_path = rel_path.with_suffix('.npy')

            lookup_key = filename
            if lookup_key not in group:
                fallback_key = None
                if uid_to_key is not None:
                    fallback_key = uid_to_key.get(key_of(filename))
                if fallback_key is None:
                    print(f"Warning: {filename} not found in HDF5 group '{args.label_type}', skipping")
                    skipped += 1
                    continue
                lookup_key = fallback_key
                fallback_used += 1

            # Extract label (same logic as extract_codes_ca.py lines 347-376)
            if args.label_type == 'localization_onehot':
                label = np.array(group[lookup_key], dtype=np.float32).squeeze()  # shape (31,)
            elif args.label_type == 'esm_embed_full':
                label = np.array(group[lookup_key], dtype=np.float32).squeeze()  # shape (L+2, 1152)
                if np.isnan(label).sum() > 0:
                    print(f"Warning: NaN detected in esm_embed_full label for {lookup_key}")
            elif args.label_type == 'esm_embed_mean_pool':
                label = np.array(group[lookup_key], dtype=np.float32).squeeze()  # shape (1152,)
                if np.isnan(label).sum() > 0:
                    print(f"Warning: NaN detected in esm_embed_mean_pool label for {lookup_key}")
            else:
                raise ValueError(f"Label type '{args.label_type}' not supported")

            # Save to labels dir (parallel structure to codes dir)
            save_path = labels_dir / out_rel_path
            save_path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_save(save_path, label)
            if args.dedup_by_uniprot:
                written[key] = (lookup_key, label.shape,
                                label if args.label_type in _SMALL_LABEL_TYPES else None)
            saved += 1

    print(f"Done. Saved {saved} labels to {labels_dir}")
    if fallback_used > 0:
        print(f"Resolved {fallback_used} files by {args.label_key} fallback "
              f"(exact filename not an HDF5 key)")
    if skipped > 0:
        print(f"Skipped {skipped} files (not found in HDF5)")
    if args.dedup_by_uniprot:
        print(f"Deduplicated {deduped} duplicate labels "
              f"({len(code_files)} images -> {saved} unique proteins)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract labels for existing VQ code files from an HDF5 file"
    )
    parser.add_argument("--code-path", type=str, required=True,
                        help="Path to parent directory containing ca{size}_codes/")
    parser.add_argument("--image-size", type=int, default=256,
                        help="Image size used to determine directory name (default: 256)")
    parser.add_argument("--source", type=str, default='h5', choices=['h5', 'labels'],
                        help="Where labels come from: 'h5' reads them out of --label-file "
                             "(default), 'labels' deduplicates the existing per-image "
                             "ca{size}_labels/ tree in place and needs no HDF5.")
    parser.add_argument("--label-type", type=str,
                        choices=['localization_onehot', 'esm_embed_full', 'esm_embed_mean_pool'],
                        help="Type of label to extract (required for --source h5)")
    parser.add_argument("--label-file", type=str,
                        help="Path to HDF5 file containing labels (required for --source h5)")
    parser.add_argument("--fallback-by-uniprot", action='store_true',
                        help="When a code file's name is not a key in the HDF5 "
                             "group, fall back to any key of the same UniProt id. "
                             "Needed for --group-sibling-crops code trees, whose "
                             "train files are named after the FOV while the HDF5 "
                             "is keyed per crop. Safe because a protein's label "
                             "is identical across all of its images.")
    parser.add_argument("--label-key", type=str, default='uniprot',
                        choices=['uniprot', 'construct'],
                        help="What identifies the protein a label belongs to, used "
                             "for --dedup-by-uniprot naming and for the "
                             "--fallback-by-uniprot index. 'uniprot' (default) is "
                             "the first filename token, correct for HPA. 'construct' "
                             "strips a trailing _cell_<n>, i.e. {gene}_{TFORF id}, "
                             "and is REQUIRED for the TF isoform screen: keying its "
                             "isoforms by first token would collapse all 19 CREM "
                             "constructs onto one embedding. The chosen key is "
                             "recorded in the tree so training reads it back.")
    parser.add_argument("--dedup-by-uniprot", action='store_true',
                        help="Write one label per UniProt id to ca{size}_labels_by_uid/ "
                             "instead of one per image. Labels are identical across "
                             "images of the same protein; deduping shrinks the "
                             "esm_embed_full train labels ~6.4x (229 GB -> 36 GB) so "
                             "they fit in page cache instead of being re-read from NFS "
                             "every training step.")
    parser.add_argument("--skip-identity-check", action='store_true',
                        help="With --dedup-by-uniprot: do not check that the labels "
                             "collapsed onto one key are identical. By default a "
                             "duplicate is compared with the first label written for "
                             "its key (file size + leading bytes for --source labels; "
                             "shape, and values for the small label types, for "
                             "--source h5) and a mismatch aborts the run.")
    args = parser.parse_args()
    main(args)
