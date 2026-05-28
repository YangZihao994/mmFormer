import math

import numpy as np
import torch
from scipy import ndimage


REGION_NAMES = ("WT", "TC", "ET")


def _to_numpy(array):
    if torch.is_tensor(array):
        return array.detach().cpu().numpy()
    return np.asarray(array)


def label_to_regions(label):
    label = _to_numpy(label)
    return np.stack(
        (
            label > 0,
            (label == 1) | (label == 3) | (label == 4),
            (label == 3) | (label == 4),
        ),
        axis=0,
    )


def prediction_to_regions(pred):
    pred = _to_numpy(pred)
    if pred.ndim == 4 and pred.shape[0] == 3:
        return pred.astype(bool)
    return label_to_regions(pred)


def dice_binary(pred, target, eps=1e-8):
    pred = pred.astype(bool)
    target = target.astype(bool)
    denominator = pred.sum() + target.sum()
    if denominator == 0:
        return 1.0
    return float((2.0 * np.logical_and(pred, target).sum() + eps) / (denominator + eps))


def _surface(mask):
    connectivity = ndimage.generate_binary_structure(mask.ndim, 1)
    eroded = ndimage.binary_erosion(mask, structure=connectivity, border_value=0)
    return np.logical_xor(mask, eroded)


def _diagonal_distance(shape, spacing):
    extents = [(max(size - 1, 1) * space) for size, space in zip(shape, spacing)]
    return float(math.sqrt(sum(length * length for length in extents)))


def hd95_binary(pred, target, spacing=(1.0, 1.0, 1.0), empty_policy="diagonal"):
    pred = pred.astype(bool)
    target = target.astype(bool)
    pred_any = bool(pred.any())
    target_any = bool(target.any())

    if not pred_any and not target_any:
        return 0.0
    if not pred_any or not target_any:
        if empty_policy == "nan":
            return float("nan")
        if empty_policy == "zero":
            return 0.0
        if empty_policy != "diagonal":
            raise ValueError("Unsupported empty HD95 policy: {}".format(empty_policy))
        return _diagonal_distance(pred.shape, spacing)

    pred_surface = _surface(pred)
    target_surface = _surface(target)
    distance_to_target = ndimage.distance_transform_edt(~target_surface, sampling=spacing)
    distance_to_pred = ndimage.distance_transform_edt(~pred_surface, sampling=spacing)
    distances = np.concatenate((distance_to_target[pred_surface], distance_to_pred[target_surface]))
    return float(np.percentile(distances, 95))


def evaluate_brats_regions(pred, target, spacing=(1.0, 1.0, 1.0), empty_hd95_policy="diagonal"):
    pred_regions = prediction_to_regions(pred)
    target_regions = label_to_regions(target)
    results = {}
    for index, name in enumerate(REGION_NAMES):
        results[name] = {
            "dice": dice_binary(pred_regions[index], target_regions[index]),
            "hd95": hd95_binary(
                pred_regions[index],
                target_regions[index],
                spacing=spacing,
                empty_policy=empty_hd95_policy,
            ),
        }
    return results


class RegionMetricAccumulator(object):
    def __init__(self):
        self.values = {name: {"dice": [], "hd95": []} for name in REGION_NAMES}

    def update(self, result):
        for name in REGION_NAMES:
            self.values[name]["dice"].append(result[name]["dice"])
            self.values[name]["hd95"].append(result[name]["hd95"])

    def summary(self):
        summary = {}
        for name in REGION_NAMES:
            dice = np.asarray(self.values[name]["dice"], dtype=np.float64)
            hd95 = np.asarray(self.values[name]["hd95"], dtype=np.float64)
            summary[name] = {
                "dice": float(np.nanmean(dice)) if dice.size else float("nan"),
                "hd95": float(np.nanmean(hd95)) if hd95.size else float("nan"),
                "count": int(dice.size),
                "valid_hd95": int(np.isfinite(hd95).sum()),
            }
        return summary
