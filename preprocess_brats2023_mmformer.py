import argparse
import glob
import json
import os

import nibabel as nib
import numpy as np


DEFAULT_PATTERNS = {
    "t1": ["*t1.nii.gz", "*t1n.nii.gz", "*-t1n.nii.gz"],
    "t1ce": ["*t1ce.nii.gz", "*t1c.nii.gz", "*-t1c.nii.gz"],
    "t2": ["*t2.nii.gz", "*t2w.nii.gz", "*-t2w.nii.gz"],
    "flair": ["*flair.nii.gz", "*t2f.nii.gz", "*-t2f.nii.gz"],
    "seg": ["*seg.nii.gz", "*-seg.nii.gz"],
}

# The training Model.forward expects this exact order.
MMFORMER_TRAIN_ORDER = ["flair", "t1ce", "t1", "t2"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert BraTS NIfTI files to the original mmFormer npy input format."
    )
    parser.add_argument(
        "--src",
        required=True,
        help="BraTS root containing case folders, possibly below intermediate directories.",
    )
    parser.add_argument(
        "--dst",
        required=True,
        help="Output root. Writes vol/, seg/, and metadata/.",
    )
    parser.add_argument("--min-crop-size", default=128, type=int)
    parser.add_argument("--eps", default=1e-8, type=float)
    parser.add_argument(
        "--zero-background",
        action="store_true",
        help="Keep background voxels at 0 after normalization. Default matches the original preprocess.py.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing npy files.",
    )
    return parser.parse_args()


def find_cases(src):
    case_dirs = set()
    for pattern in DEFAULT_PATTERNS["t1"]:
        for path in glob.glob(os.path.join(src, "**", pattern), recursive=True):
            if os.path.isfile(path):
                case_dirs.add(os.path.dirname(path))
    if case_dirs:
        return sorted(case_dirs)
    return [src]


def match_one(case_dir, case_id, patterns):
    for pattern in patterns:
        matches = sorted(glob.glob(os.path.join(case_dir, pattern)))
        if matches:
            preferred = [p for p in matches if case_id in os.path.basename(p)]
            return preferred[0] if preferred else matches[0]
    return None


def sup_min_size(vmin, vmax, dim, min_size):
    if vmax - vmin < min_size:
        pad = int((min_size - (vmax - vmin)) / 2)
        vmin = vmin - pad
        vmax = vmax + pad + 1

    if vmin < 0:
        vmax -= vmin
        vmin = 0
    if vmax > dim:
        vmin -= vmax - dim
        vmax = dim
    if vmin < 0:
        vmin = 0
    return int(vmin), int(vmax)


def crop_bbox(vol, min_size):
    if len(vol.shape) == 4:
        vol = np.amax(vol, axis=0)
    assert len(vol.shape) == 3

    nonzero = np.where(vol != 0)
    if len(nonzero[0]) == 0:
        return 0, vol.shape[0], 0, vol.shape[1], 0, vol.shape[2]

    x_min, x_max = np.amin(nonzero[0]), np.amax(nonzero[0])
    y_min, y_max = np.amin(nonzero[1]), np.amax(nonzero[1])
    z_min, z_max = np.amin(nonzero[2]), np.amax(nonzero[2])

    x_min, x_max = sup_min_size(x_min, x_max, vol.shape[0], min_size)
    y_min, y_max = sup_min_size(y_min, y_max, vol.shape[1], min_size)
    z_min, z_max = sup_min_size(z_min, z_max, vol.shape[2], min_size)
    return x_min, x_max, y_min, y_max, z_min, z_max


def normalize_like_original_mmformer(vol, eps=1e-8, zero_background=False):
    brain_mask = vol.sum(0) > 0
    for idx in range(vol.shape[0]):
        channel = vol[idx]
        values = channel[brain_mask]
        if values.size == 0:
            vol[idx] = 0
            continue

        mean = values.mean()
        std = values.std()
        if std < eps:
            std = eps

        if zero_background:
            out = np.zeros_like(channel, dtype=np.float32)
            out[brain_mask] = (channel[brain_mask] - mean) / std
            vol[idx] = out
        else:
            vol[idx] = (channel - mean) / std
    return vol


def load_nifti(path):
    return np.asarray(nib.load(path).dataobj)


def convert_case(case_dir, dst, min_crop_size, eps, zero_background, overwrite):
    case_id = os.path.basename(case_dir.rstrip(os.sep))
    paths = {key: match_one(case_dir, case_id, patterns) for key, patterns in DEFAULT_PATTERNS.items()}

    missing = [key for key in MMFORMER_TRAIN_ORDER + ["seg"] if paths.get(key) is None]
    if missing:
        raise FileNotFoundError("Case {} missing files for: {}".format(case_id, ", ".join(missing)))

    vol_out = os.path.join(dst, "vol", "{}_vol.npy".format(case_id))
    seg_out = os.path.join(dst, "seg", "{}_seg.npy".format(case_id))
    metadata_out = os.path.join(dst, "metadata", "{}.json".format(case_id))
    if not overwrite and os.path.exists(vol_out) and os.path.exists(seg_out) and os.path.exists(metadata_out):
        print("Skip existing case {}".format(case_id))
        return case_id

    reference_nii = nib.load(paths[MMFORMER_TRAIN_ORDER[0]])
    arrays = [load_nifti(paths[name]).astype(np.float32) for name in MMFORMER_TRAIN_ORDER]
    shapes = [arr.shape for arr in arrays]
    if len(set(shapes)) != 1:
        raise ValueError("Case {} modality shapes differ: {}".format(case_id, shapes))

    seg = load_nifti(paths["seg"]).astype(np.uint8)
    if seg.shape != shapes[0]:
        raise ValueError("Case {} seg shape {} differs from image shape {}".format(case_id, seg.shape, shapes[0]))

    vol = np.stack(arrays, axis=0).astype(np.float32)
    x_min, x_max, y_min, y_max, z_min, z_max = crop_bbox(vol, min_crop_size)

    vol_crop = vol[:, x_min:x_max, y_min:y_max, z_min:z_max]
    vol_crop = normalize_like_original_mmformer(
        vol_crop,
        eps=eps,
        zero_background=zero_background,
    )
    vol_crop = np.ascontiguousarray(vol_crop.transpose(1, 2, 3, 0).astype(np.float32))

    seg_crop = np.ascontiguousarray(seg[x_min:x_max, y_min:y_max, z_min:z_max].astype(np.uint8))
    seg_crop[seg_crop == 4] = 3

    np.save(vol_out, vol_crop)
    np.save(seg_out, seg_crop)
    metadata = {
        "case_id": case_id,
        "affine": reference_nii.affine.tolist(),
        "spacing": [float(v) for v in reference_nii.header.get_zooms()[:3]],
        "original_shape": [int(v) for v in shapes[0]],
        "crop_bbox": [int(x_min), int(x_max), int(y_min), int(y_max), int(z_min), int(z_max)],
        "modality_paths": paths,
        "modality_order": MMFORMER_TRAIN_ORDER,
    }
    with open(metadata_out, "w") as f:
        json.dump(metadata, f, indent=2)

    print(
        "Converted {}: vol {}, seg {}, labels {}".format(
            case_id,
            vol_crop.shape,
            seg_crop.shape,
            np.unique(seg_crop).tolist(),
        )
    )
    return case_id


def main():
    args = parse_args()
    os.makedirs(os.path.join(args.dst, "vol"), exist_ok=True)
    os.makedirs(os.path.join(args.dst, "seg"), exist_ok=True)
    os.makedirs(os.path.join(args.dst, "metadata"), exist_ok=True)

    case_dirs = find_cases(args.src)
    print("Found {} cases".format(len(case_dirs)))
    print("Output channel order: {}".format(MMFORMER_TRAIN_ORDER))

    converted = []
    for case_dir in case_dirs:
        converted.append(
            convert_case(
                case_dir=case_dir,
                dst=args.dst,
                min_crop_size=args.min_crop_size,
                eps=args.eps,
                zero_background=args.zero_background,
                overwrite=args.overwrite,
            )
        )

    with open(os.path.join(args.dst, "cases.txt"), "w") as f:
        for case_id in converted:
            f.write("{}\n".format(case_id))
    print("Done. Wrote {} cases to {}".format(len(converted), args.dst))


if __name__ == "__main__":
    main()
