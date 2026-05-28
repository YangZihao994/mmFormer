import math
import os
import time

import nibabel as nib
import torch
import torch.nn.functional as F


MMFORMER_MODEL_ORDER = ["flair", "t1ce", "t1", "t2"]


def cfg_get(cfg, path, default=None):
    cur = cfg
    for key in path.split("."):
        if cur is None:
            return default
        if isinstance(cur, dict):
            cur = cur.get(key, default)
        else:
            cur = getattr(cur, key, default)
    return cur


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def set_model_inference_mode(model):
    module = unwrap_model(model)
    if hasattr(module, "is_training"):
        module.is_training = False


def reorder_modalities(x, input_order, model_order):
    if input_order is None or model_order is None or list(input_order) == list(model_order):
        return x

    indices = []
    for name in model_order:
        if name not in input_order:
            raise ValueError("Input modality order {} does not contain {}".format(input_order, name))
        indices.append(input_order.index(name))
    return x[:, indices, ...]


def _orders_from_config(config, input_order=None, model_order=None):
    input_order = input_order or cfg_get(config, "test_data.modality_order", None)
    model_order = model_order or cfg_get(config, "model.modality_order", None)
    if model_order is None and input_order is not None:
        model_order = MMFORMER_MODEL_ORDER
    return input_order, model_order


def _primary_output(output):
    if isinstance(output, (tuple, list)):
        return output[0]
    return output


def forward_full_modality(model, x, config=None, input_order=None, model_order=None, force_mask=True):
    """Run exactly one full-modality forward with a full modality mask when needed."""
    set_model_inference_mode(model)
    input_order, model_order = _orders_from_config(config, input_order=input_order, model_order=model_order)
    x_model = reorder_modalities(x, input_order, model_order)

    use_mask = cfg_get(config, "test.forward_with_mask", None)
    if use_mask is None:
        use_mask = force_mask

    if use_mask:
        full_mask = torch.ones(x_model.size(0), 4, dtype=torch.bool, device=x_model.device)
        try:
            return _primary_output(model(x_model, full_mask))
        except TypeError:
            return _primary_output(model(x_model))

    return _primary_output(model(x_model))


def _compute_starts(size, patch_size, stride):
    if size <= patch_size:
        return [0]
    starts = list(range(0, size - patch_size + 1, stride))
    last = size - patch_size
    if starts[-1] != last:
        starts.append(last)
    return starts


def _pad_to_patch_size(x, patch_size):
    _, _, h, w, d = x.shape
    pad_h = max(0, patch_size - h)
    pad_w = max(0, patch_size - w)
    pad_d = max(0, patch_size - d)
    if pad_h == 0 and pad_w == 0 and pad_d == 0:
        return x, (h, w, d)
    padded = F.pad(x, (0, pad_d, 0, pad_w, 0, pad_h), mode="constant", value=0)
    return padded, (h, w, d)


def sliding_window_inference_full(
    model,
    x,
    config=None,
    num_cls=4,
    patch_size=None,
    overlap=None,
    case_id=None,
):
    """Sliding-window inference that always uses full-modality forward."""
    patch_size = int(patch_size or cfg_get(config, "test.patch_size", 128))
    overlap = float(overlap if overlap is not None else cfg_get(config, "test.overlap", 0.5))
    stride = max(1, int(patch_size * (1.0 - overlap)))
    log_progress = bool(cfg_get(config, "test.log_patch_progress", False))
    progress_interval = max(1, int(cfg_get(config, "test.patch_progress_interval", 1)))

    x, original_shape = _pad_to_patch_size(x, patch_size)
    _, _, h, w, d = x.shape

    h_starts = _compute_starts(h, patch_size, stride)
    w_starts = _compute_starts(w, patch_size, stride)
    d_starts = _compute_starts(d, patch_size, stride)
    total_patches = len(h_starts) * len(w_starts) * len(d_starts)
    patch_index = 0
    started = time.time()
    label = case_id or "current case"

    if log_progress:
        print(
            "Case {} sliding-window inference: volume {}, {} patches".format(
                label, tuple(original_shape), total_patches
            ),
            flush=True,
        )

    pred = None
    weight = None
    for hs in h_starts:
        for ws in w_starts:
            for ds in d_starts:
                patch_index += 1
                if log_progress and (
                    patch_index == 1 or patch_index % progress_interval == 0 or patch_index == total_patches
                ):
                    print(
                        "Case {} patch {}/{} (elapsed {:.1f}s)".format(
                            label, patch_index, total_patches, time.time() - started
                        ),
                        flush=True,
                    )
                x_patch = x[:, :, hs:hs + patch_size, ws:ws + patch_size, ds:ds + patch_size]
                pred_patch = forward_full_modality(model, x_patch, config=config)
                if pred is None:
                    channels = pred_patch.size(1) if pred_patch.dim() > 1 else num_cls
                    pred = torch.zeros(x.size(0), channels, h, w, d, dtype=pred_patch.dtype, device=x.device)
                    weight = torch.zeros(x.size(0), channels, h, w, d, dtype=pred_patch.dtype, device=x.device)
                pred[:, :, hs:hs + patch_size, ws:ws + patch_size, ds:ds + patch_size] += pred_patch
                weight[:, :, hs:hs + patch_size, ws:ws + patch_size, ds:ds + patch_size] += 1

    pred = pred / weight.clamp_min(1)
    oh, ow, od = original_shape
    if log_progress:
        print("Case {} inference finished in {:.1f}s".format(label, time.time() - started), flush=True)
    return pred[:, :, :oh, :ow, :od]


def center_patch_for_tta(x, patch_size=128):
    """Return a center patch padded to patch_size for TTA optimization."""
    x, _ = _pad_to_patch_size(x, patch_size)
    _, _, h, w, d = x.shape
    hs = max(0, int(math.floor((h - patch_size) / 2.0)))
    ws = max(0, int(math.floor((w - patch_size) / 2.0)))
    ds = max(0, int(math.floor((d - patch_size) / 2.0)))
    return x[:, :, hs:hs + patch_size, ws:ws + patch_size, ds:ds + patch_size]


def select_foreground_patch_for_tta(x, region_probs, patch_size=128, overlap=0.5):
    """Select the sliding-window patch with the largest teacher-predicted tumor mass."""
    x, _ = _pad_to_patch_size(x, patch_size)
    score = region_probs[:, 0:1] + region_probs[:, 1:2] + region_probs[:, 2:3]
    score, _ = _pad_to_patch_size(score, patch_size)
    _, _, h, w, d = x.shape
    stride = max(1, int(patch_size * (1.0 - overlap)))
    h_starts = _compute_starts(h, patch_size, stride)
    w_starts = _compute_starts(w, patch_size, stride)
    d_starts = _compute_starts(d, patch_size, stride)

    best_start = (0, 0, 0)
    best_score = None
    for hs in h_starts:
        for ws in w_starts:
            for ds in d_starts:
                patch_score = score[:, :, hs:hs + patch_size, ws:ws + patch_size, ds:ds + patch_size].mean()
                if best_score is None or patch_score > best_score:
                    best_score = patch_score
                    best_start = (hs, ws, ds)

    hs, ws, ds = best_start
    patch = x[:, :, hs:hs + patch_size, ws:ws + patch_size, ds:ds + patch_size]
    info = {
        "start": best_start,
        "foreground_score": float(best_score.detach().cpu()) if best_score is not None else 0.0,
    }
    return patch, info


def postprocess_prediction(logits, output_type="class"):
    if output_type == "region":
        return (torch.sigmoid(logits[:, :3]) > 0.5).long()
    return torch.argmax(logits, dim=1)


def restore_cropped_volume(volume, metadata):
    bbox = metadata.get("crop_bbox")
    original_shape = metadata.get("original_shape")
    if bbox is None or original_shape is None:
        return volume
    if tuple(volume.shape[-3:]) == tuple(original_shape):
        return volume

    x_min, x_max, y_min, y_max, z_min, z_max = [int(v) for v in bbox]
    output_shape = tuple(volume.shape[:-3]) + tuple(int(v) for v in original_shape)
    restored = torch.zeros(output_shape, dtype=volume.dtype, device=volume.device)
    restored[..., x_min:x_max, y_min:y_max, z_min:z_max] = volume
    return restored


def save_prediction_nifti(pred, metadata, output_dir, case_id):
    if output_dir is None:
        return None
    os.makedirs(output_dir, exist_ok=True)
    pred_np = pred.detach().cpu().numpy().astype("uint8")
    affine = metadata.get("affine")
    if affine is None:
        affine = torch.eye(4).numpy()
    path = os.path.join(output_dir, "{}_seg.nii.gz".format(case_id))
    nib.save(nib.Nifti1Image(pred_np, affine), path)
    return path
