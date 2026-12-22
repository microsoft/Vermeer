"""
CA (Channel-Augmented) Image Code Dataset for training gpt_ca models.

Loads pre-extracted VQ codes with SOC/EOC markers and appends EOS for training.
"""
import torch
import numpy as np
import os
from pathlib import Path
from torch.utils.data import Dataset

from dataset.protein_vocab import (ProteinVocab, expected_label_type, extract_uniprot_id,
                                   is_by_uid_dir, label_key_fn, labels_by_uid_dir,
                                   read_label_manifest, resolve_label_dir)


class CACodeDataset(Dataset):
    """
    Dataset for loading CA image codes with SOC/EOC markers.
    
    Each code file contains shape (num_aug, seq_len) where:
    - num_aug: number of augmentations (2 for flip, 10 for ten_crop)
    - seq_len: n_channels * (1 + patches_per_channel + 1) = n_channels * 258
    
    The dataset appends EOS token to create targets for training.
    """
    def __init__(
        self, 
        feature_dir: str, 
        label_dir: str,
        vocab_size: int = 16384,
        n_channels: int = 5,
        model_type: str = 'ca',
        protein_vocab_path: str = None,
        label_by_uid: bool = False,
        label_key: str = 'uniprot'
    ):
        self.feature_dir = feature_dir
        self.label_dir = label_dir
        self.vocab_size = vocab_size
        self.n_channels = n_channels
        self.flip = 'flip' in self.feature_dir
        self.model_type = model_type
        # When set, `label_dir` holds one file per protein ({key}.npy) rather
        # than one per image, and labels are looked up by protein instead of by
        # position. See dataset/label_layout.py.
        self.label_by_uid = label_by_uid
        # How a filename maps to the protein whose label it wants. Must match the
        # key the tree was built with, which is why build_ca_code reads it off
        # disk rather than taking it from a training flag -- see read_label_key.
        # Kept separate from extract_uniprot_id below: the protein vocab for
        # ca_learnable_protein_embed is built per UniProt id regardless.
        self.label_key = label_key
        self.label_key_fn = label_key_fn(label_key)

        # Learnable per-protein embedding vocab (ca_learnable_protein_embed)
        self.protein_vocab = None
        if model_type == 'ca_learnable_protein_embed':
            assert protein_vocab_path is not None, \
                "ca_learnable_protein_embed requires --protein-vocab (vocab bundle dir)"
            self.protein_vocab = ProteinVocab(protein_vocab_path)
            self.num_proteins = self.protein_vocab.num_proteins
        # EOS token ID: vocab_size + 2 * n_channels
        self.eos_token_id = vocab_size + 2 * n_channels
        
        # Check for additional augmentation directory
        aug_feature_dir = feature_dir.replace('ten_crop/', 'ten_crop_105/')
        if self.label_by_uid:
            # A by-uid label is keyed by protein, not by image or crop, so the
            # same directory serves both augmentation sets.
            aug_label_dir = label_dir
        else:
            aug_label_dir = label_dir.replace('ten_crop/', 'ten_crop_105/')
        if os.path.exists(aug_feature_dir) and os.path.exists(aug_label_dir):
            self.aug_feature_dir = aug_feature_dir
            self.aug_label_dir = aug_label_dir
        else:
            self.aug_feature_dir = None
            self.aug_label_dir = None

        self.feature_files = sorted(os.listdir(feature_dir))
        # In by-uid mode there is no per-image label list to keep index-aligned
        # with feature_files -- labels are resolved by protein key at read time.
        self.label_files = None if self.label_by_uid else sorted(os.listdir(label_dir))

        if self.label_by_uid:
            # Nothing index-aligned to assert on in __len__, so check up front that
            # every image's protein has a label. One listdir here is far cheaper
            # than a FileNotFoundError from a DataLoader worker hours into a run.
            available = set(os.listdir(label_dir))
            missing = sorted({key for key in map(self.label_key_fn, self.feature_files)
                              if f'{key}.npy' not in available})
            if missing:
                shown = ', '.join(missing[:5]) + (', ...' if len(missing) > 5 else '')
                raise FileNotFoundError(
                    f"By-uid label tree {label_dir} (label key '{self.label_key}') has "
                    f"no label for {len(missing)} protein(s) with images in "
                    f"{feature_dir}: {shown}. Rebuild the by-uid label tree with "
                    f"`extract_labels.py --dedup-by-uniprot`, or delete it to fall "
                    f"back to the per-image label directory."
                )

    def __len__(self):
        if self.label_files is not None:
            assert len(self.feature_files) == len(self.label_files), \
                "Number of feature files and label files should be same"
        return len(self.feature_files)

    def __getitem__(self, idx):
        # Optionally use augmented features
        if self.aug_feature_dir is not None and torch.rand(1) < 0.5:
            feature_dir = self.aug_feature_dir
            label_dir = self.aug_label_dir
        else:
            feature_dir = self.feature_dir
            label_dir = self.label_dir
                   
        feature_file = self.feature_files[idx]

        # Load features: shape (num_aug, seq_len)
        # seq_len = n_channels * (1 + patches_per_channel + 1)
        features = np.load(os.path.join(feature_dir, feature_file))
        
        # Randomly select an augmentation
        if len(features.shape) > 1 and features.shape[0] > 1:
            aug_idx = torch.randint(low=0, high=features.shape[0], size=(1,)).item()
            features = features[aug_idx]  # (seq_len,)
        elif len(features.shape) > 1:
            features = features[0]  # (seq_len,)
        
        # Append EOS token to create the full sequence
        # Input to model will be features (without EOS)
        # Target will be features shifted by 1 (with EOS at end)
        features_with_eos = np.concatenate([features, [self.eos_token_id]])
        
        # Load labels
        if self.label_by_uid:
            label_path = os.path.join(label_dir, f'{self.label_key_fn(feature_file)}.npy')
        else:
            label_path = os.path.join(label_dir, self.label_files[idx])
        try:
            labels = np.load(label_path)
        except FileNotFoundError as e:
            if self.label_by_uid:
                raise FileNotFoundError(
                    f"No by-uid label for protein "
                    f"'{self.label_key_fn(feature_file)}' (image {feature_file}, "
                    f"label key '{self.label_key}') at {label_path}. Rebuild the "
                    f"by-uid label tree with `extract_labels.py --dedup-by-uniprot`, "
                    f"or delete it to fall back to the per-image label directory."
                ) from e
            raise

        # ensuring model_type is valid, handled in train_ca.py args 
        if self.model_type == 'ca' or self.model_type == 'ca_binary_prefix':
            labels_tensor = torch.from_numpy(labels).long()
        elif self.model_type == 'ca_esm_embed_mean_pool' or self.model_type == 'ca_esm_embed_full':
            labels_tensor = torch.from_numpy(labels).float()
        elif self.model_type == 'ca_learnable_protein_embed':
            # Map the image's protein to an integer index. Seen (train) proteins use
            # their own learned row; unseen proteins are resolved to the nearest train
            # protein by cosine similarity using the ESM mean-pool label as the query.
            uid = extract_uniprot_id(feature_file)
            idx_p = self.protein_vocab.index_for(uid, esm_vec=labels)
            labels_tensor = torch.tensor(idx_p, dtype=torch.long)  # 0-dim long
        else:
            raise ValueError(f"Invalid model type: {self.model_type}")

        return (
            torch.from_numpy(features_with_eos).long(),
            labels_tensor,
            self.n_channels
        )


def build_ca_code(args, split='train'):
    """Build CA code dataset from extracted codes.

    Labels are read from the deduplicated by-UniProt-id tree
    (ca{size}_labels_by_uid/) when it exists, otherwise from the per-image tree
    (ca{size}_labels/). Both hold identical arrays; the by-uid layout just stores
    each protein's label once instead of once per image, which keeps the
    per-residue ESM labels small enough to sit in page cache rather than being
    re-read from NFS every step. Delete or rename the by-uid tree to force the
    per-image path. Nothing ties the by-uid tree to the ESM model that produced
    it beyond the `label_file` its manifest records (printed below), so rebuild
    it whenever the per-image labels are regenerated.
    """
    feature_dir = os.path.join(args.code_path, f"ca{args.image_size}_codes", split)
    # Same precedence as the eval scripts. A by-uid tree holding a different label
    # type than this conditioning mode reads (e.g. esm_embed_full labels under a
    # mean-pool model) is skipped in favour of the per-image tree, or raises when
    # there is none.
    label_dir, label_key = resolve_label_dir(
        args.code_path, args.image_size, split,
        expected_type=expected_label_type(args.gpt_type))
    label_by_uid = is_by_uid_dir(label_dir)
    assert os.path.exists(feature_dir) and os.path.exists(label_dir), \
        f"Please first run extract_codes_ca.py to create {feature_dir} and {label_dir}"
    if label_by_uid:
        # The manifest lives at the tree root, one level above the split dirs.
        manifest = read_label_manifest(labels_by_uid_dir(args.code_path, args.image_size))
        print(f"[build_ca_code] {split}: using deduplicated by-uid labels at "
              f"{label_dir} (key: {label_key}, "
              f"label type: {manifest.get('label_type', 'unrecorded')}, "
              f"built from: {manifest.get('label_file', 'unrecorded')})")

    return CACodeDataset(
        feature_dir=feature_dir,
        label_dir=label_dir,
        vocab_size=args.vocab_size,
        n_channels=args.n_channels,
        model_type=args.gpt_type,
        protein_vocab_path=getattr(args, 'protein_vocab', None),
        label_by_uid=label_by_uid,
        label_key=label_key
    )

