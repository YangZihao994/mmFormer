import glob
import json
import os

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset


DEFAULT_FILE_PATTERNS = {
    "t1": ["*t1.nii.gz", "*t1n.nii.gz", "*-t1n.nii.gz"],
    "t1ce": ["*t1ce.nii.gz", "*t1c.nii.gz", "*-t1c.nii.gz"],
    "t2": ["*t2.nii.gz", "*t2w.nii.gz", "*-t2w.nii.gz"],
    "flair": ["*flair.nii.gz", "*t2f.nii.gz", "*-t2f.nii.gz"],
    "seg": ["*seg.nii.gz", "*-seg.nii.gz"],
}

DEFAULT_MODALITY_ORDER = ["t1", "t1ce", "t2", "flair"]
MMFORMER_NPY_MODALITY_ORDER = ["flair", "t1ce", "t1", "t2"]


def _cfg_get(cfg, key, default=None):
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _read_split_cases(split_file, split_key=None):
    if not split_file:
        return None

    with open(split_file, "r") as f:
        if split_file.endswith(".json"):
            data = json.load(f)
        else:
            return [line.strip() for line in f.readlines() if line.strip()]

    if isinstance(data, list):
        return [str(x) for x in data]

    if isinstance(data, dict):
        keys = [split_key, "test", "val", "valid", "validation", "cases", "case_ids", "subjects"]
        for key in keys:
            if key and key in data:
                value = data[key]
                if isinstance(value, list):
                    return [str(x) for x in value]
                if isinstance(value, dict):
                    return [str(x) for x in value.keys()]

    raise ValueError("Could not read case ids from split_file: {}".format(split_file))


def _discover_cases(root):
    case_dirs = set()
    for pattern in DEFAULT_FILE_PATTERNS["t1"]:
        for path in glob.glob(os.path.join(root, "**", pattern), recursive=True):
            if os.path.isfile(path):
                case_dirs.add(os.path.dirname(path))

    if case_dirs:
        return [os.path.basename(p.rstrip(os.sep)) for p in sorted(case_dirs)]

    child_dirs = [p for p in glob.glob(os.path.join(root, "*")) if os.path.isdir(p)]
    if child_dirs:
        return [os.path.basename(p.rstrip(os.sep)) for p in sorted(child_dirs)]
    return [os.path.basename(root.rstrip(os.sep))]


def _case_dir(root, case_id):
    direct = os.path.join(root, case_id)
    if os.path.isdir(direct):
        return direct

    matches = [p for p in glob.glob(os.path.join(root, "**", case_id), recursive=True) if os.path.isdir(p)]
    if matches:
        return sorted(matches)[0]

    return root


def _match_one(case_dir, case_id, patterns):
    for pattern in patterns:
        matches = sorted(glob.glob(os.path.join(case_dir, pattern)))
        if case_id:
            filtered = [p for p in matches if case_id in os.path.basename(p)]
            matches = filtered or matches
        if matches:
            return matches[0]
    return None


def _normalize_nonzero(volume, eps=1e-8):
    volume = volume.astype(np.float32, copy=True)
    stats = []
    for idx in range(volume.shape[0]):
        channel = volume[idx]
        brain = channel != 0
        if np.any(brain):
            mean = float(channel[brain].mean())
            std = float(channel[brain].std())
            if std < eps:
                std = eps
            out = np.zeros_like(channel, dtype=np.float32)
            out[brain] = (channel[brain] - mean) / std
            volume[idx] = out
            stats.append((float(out[brain].mean()), float(out[brain].std())))
        else:
            volume[idx] = 0.0
            stats.append((0.0, 0.0))
    return volume, stats


def check_test_case_files(case_id, modality_paths, label_path=None, image_arrays=None, label=None, norm_stats=None):
    missing = [name for name, path in modality_paths.items() if not path or not os.path.exists(path)]
    if missing:
        raise FileNotFoundError("Case {} missing modalities: {}".format(case_id, ", ".join(missing)))

    shapes = {}
    for name, path in modality_paths.items():
        shape = image_arrays[name].shape if image_arrays is not None else nib.load(path).shape
        shapes[name] = tuple(shape[:3])

    unique_shapes = set(shapes.values())
    if len(unique_shapes) != 1:
        raise ValueError("Case {} modality shapes are inconsistent: {}".format(case_id, shapes))

    print("Case {} full-modality files:".format(case_id))
    for name in DEFAULT_MODALITY_ORDER:
        if name in modality_paths:
            print("  {}: {}".format(name, modality_paths[name]))

    if label_path and os.path.exists(label_path) and label is not None:
        print("  seg: {}".format(label_path))
        print("  label unique values: {}".format(np.unique(label).tolist()))

    if norm_stats is not None:
        for name, (mean, std) in zip(DEFAULT_MODALITY_ORDER, norm_stats):
            print("  normalized {} mean/std: {:.6f}/{:.6f}".format(name, mean, std))


class BraTS2023FullModalityTestDataset(Dataset):
    """BraTS2023 test/inference dataset that always returns T1, T1ce, T2, FLAIR."""

    def __init__(
        self,
        root,
        split_file=None,
        modalities=None,
        modality_order=None,
        file_patterns=None,
        split_key=None,
        eps=1e-8,
        verbose=True,
    ):
        if root is None:
            raise ValueError("test_data.root is required for BraTS2023FullModalityTestDataset")

        self.root = root
        self.modality_order = list(modality_order or modalities or DEFAULT_MODALITY_ORDER)
        if self.modality_order != DEFAULT_MODALITY_ORDER:
            raise ValueError("BraTS2023 full-modality test order must be {}".format(DEFAULT_MODALITY_ORDER))

        self.file_patterns = dict(DEFAULT_FILE_PATTERNS)
        if file_patterns:
            for key, value in file_patterns.items():
                self.file_patterns[key] = list(value)

        self.eps = eps
        self.verbose = verbose
        self.case_ids = _read_split_cases(split_file, split_key=split_key) or _discover_cases(root)
        self.case_ids = sorted([str(case_id) for case_id in self.case_ids])

        self.records = []
        for case_id in self.case_ids:
            case_dir = _case_dir(root, case_id)
            modality_paths = {
                name: _match_one(case_dir, case_id, self.file_patterns[name])
                for name in self.modality_order
            }
            label_path = _match_one(case_dir, case_id, self.file_patterns.get("seg", []))
            self.records.append(
                {
                    "case_id": case_id,
                    "case_dir": case_dir,
                    "modality_paths": modality_paths,
                    "label_path": label_path,
                }
            )

    @classmethod
    def from_config(cls, cfg):
        return cls(
            root=_cfg_get(cfg, "root"),
            split_file=_cfg_get(cfg, "split_file"),
            modalities=_cfg_get(cfg, "modalities"),
            modality_order=_cfg_get(cfg, "modality_order"),
            file_patterns=_cfg_get(cfg, "file_patterns"),
            split_key=_cfg_get(cfg, "split_key"),
            eps=_cfg_get(cfg, "eps", 1e-8),
            verbose=_cfg_get(cfg, "verbose", True),
        )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        case_id = record["case_id"]
        modality_paths = record["modality_paths"]

        image_arrays = {}
        images = []
        affine = None
        spacing = None
        for name in self.modality_order:
            path = modality_paths[name]
            if not path or not os.path.exists(path):
                raise FileNotFoundError("Case {} missing modality {} with patterns {}".format(case_id, name, self.file_patterns[name]))
            nii = nib.load(path)
            data = np.asarray(nii.dataobj, dtype=np.float32)
            image_arrays[name] = data
            images.append(data)
            if affine is None:
                affine = nii.affine
                spacing = tuple(float(v) for v in nii.header.get_zooms()[:3])

        label = None
        label_path = record["label_path"]
        if label_path and os.path.exists(label_path):
            label = np.asarray(nib.load(label_path).dataobj).astype(np.int16)

        image = np.stack(images, axis=0)
        image, norm_stats = _normalize_nonzero(image, eps=self.eps)

        if self.verbose:
            check_test_case_files(
                case_id=case_id,
                modality_paths=modality_paths,
                label_path=label_path,
                image_arrays=image_arrays,
                label=label,
                norm_stats=norm_stats,
            )

        metadata = {
            "affine": affine,
            "spacing": spacing,
            "original_shape": tuple(image.shape[1:]),
            "crop_bbox": None,
            "modality_paths": modality_paths,
            "modality_order": list(self.modality_order),
        }

        return {
            "image": torch.from_numpy(np.ascontiguousarray(image)).float(),
            "label": None if label is None else torch.from_numpy(np.ascontiguousarray(label)).long(),
            "case_id": case_id,
            "metadata": metadata,
        }


class BraTSPreprocessedNpyTestDataset(Dataset):
    """Inference dataset for npy volumes generated with the training preprocessor."""

    def __init__(self, root, split_file=None, modality_order=None, verbose=False, require_metadata=True, **kwargs):
        if root is None:
            raise ValueError("test_data.root is required for BraTSPreprocessedNpyTestDataset")
        self.root = root
        self.modality_order = list(modality_order or MMFORMER_NPY_MODALITY_ORDER)
        if self.modality_order != MMFORMER_NPY_MODALITY_ORDER:
            raise ValueError("Preprocessed mmFormer npy order must be {}".format(MMFORMER_NPY_MODALITY_ORDER))
        self.verbose = verbose
        self.require_metadata = require_metadata

        selected = _read_split_cases(split_file) if split_file else None
        selected = set(selected) if selected else None
        self.records = []
        for vol_path in sorted(glob.glob(os.path.join(root, "vol", "*_vol.npy"))):
            case_id = os.path.basename(vol_path)[:-len("_vol.npy")]
            if selected is not None and case_id not in selected:
                continue
            self.records.append(
                {
                    "case_id": case_id,
                    "vol_path": vol_path,
                    "seg_path": os.path.join(root, "seg", "{}_seg.npy".format(case_id)),
                    "metadata_path": os.path.join(root, "metadata", "{}.json".format(case_id)),
                }
            )
        if not self.records:
            raise FileNotFoundError("No preprocessed cases found in {}/vol".format(root))

    @classmethod
    def from_config(cls, cfg):
        return cls(
            root=_cfg_get(cfg, "root"),
            split_file=_cfg_get(cfg, "split_file"),
            modality_order=_cfg_get(cfg, "modality_order"),
            verbose=_cfg_get(cfg, "verbose", False),
            require_metadata=_cfg_get(cfg, "require_metadata", True),
        )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image = np.load(record["vol_path"]).astype(np.float32)
        if image.ndim != 4 or image.shape[-1] != 4:
            raise ValueError("Expected [H,W,D,4] volume at {}, got {}".format(record["vol_path"], image.shape))
        image = np.ascontiguousarray(image.transpose(3, 0, 1, 2))

        label = None
        if os.path.exists(record["seg_path"]):
            label = np.load(record["seg_path"]).astype(np.int16)

        metadata = {
            "affine": np.eye(4),
            "spacing": (1.0, 1.0, 1.0),
            "original_shape": tuple(image.shape[1:]),
            "crop_bbox": None,
            "modality_paths": {"npy": record["vol_path"]},
            "modality_order": list(self.modality_order),
        }
        if os.path.exists(record["metadata_path"]):
            with open(record["metadata_path"], "r") as f:
                stored = json.load(f)
            metadata.update(stored)
            metadata["affine"] = np.asarray(metadata["affine"], dtype=np.float32)
            metadata["spacing"] = tuple(float(v) for v in metadata["spacing"])
            metadata["original_shape"] = tuple(int(v) for v in metadata["original_shape"])
            metadata["crop_bbox"] = tuple(int(v) for v in metadata["crop_bbox"])
        elif self.require_metadata:
            raise FileNotFoundError(
                "Missing metadata for {}. Re-run preprocess_brats2023_mmformer.py for physical-space HD95.".format(
                    record["case_id"]
                )
            )

        if self.verbose:
            print("Case {} preprocessed volume: {}".format(record["case_id"], record["vol_path"]))
            print("  image shape: {}, spacing: {}, crop_bbox: {}".format(image.shape, metadata["spacing"], metadata["crop_bbox"]))
            if label is not None:
                print("  label unique values: {}".format(np.unique(label).tolist()))

        return {
            "image": torch.from_numpy(image).float(),
            "label": None if label is None else torch.from_numpy(np.ascontiguousarray(label)).long(),
            "case_id": record["case_id"],
            "metadata": metadata,
        }


def brats2023_full_collate(batch):
    images = torch.stack([item["image"] for item in batch], dim=0)
    labels = [item["label"] for item in batch]
    if any(label is None for label in labels):
        label_batch = None
    else:
        label_batch = torch.stack(labels, dim=0)

    return {
        "image": images,
        "label": label_batch,
        "case_id": [item["case_id"] for item in batch],
        "metadata": [item["metadata"] for item in batch],
    }
