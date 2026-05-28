import torch
import torch.nn.functional as F


REGION_NAMES = ("WT", "TC", "ET")


def convert_brats_label_to_regions(label):
    """Return BraTS region masks in [WT, TC, ET] order."""
    if torch.is_tensor(label):
        wt = label > 0
        tc = (label == 1) | (label == 3) | (label == 4)
        et = (label == 3) | (label == 4)
        return torch.stack((wt, tc, et), dim=0)

    wt = label > 0
    tc = (label == 1) | (label == 3) | (label == 4)
    et = (label == 3) | (label == 4)
    return torch.stack((torch.as_tensor(wt), torch.as_tensor(tc), torch.as_tensor(et)), dim=0).numpy()


def remap_brats_label_for_class_training_or_eval(label):
    """Map old BraTS ET label 4 to class id 3 while keeping BraTS2023 label 3."""
    if torch.is_tensor(label):
        out = label.clone()
        out[out == 4] = 3
        return out.long()

    out = label.copy()
    out[out == 4] = 3
    return out


def _class_logits_to_probs(logits):
    if logits.numel() == 0:
        return F.softmax(logits, dim=1)

    with torch.no_grad():
        finite = torch.isfinite(logits).all()
        in_range = (logits.min() >= -1e-6) and (logits.max() <= 1.0 + 1e-6)
        sums = logits.sum(dim=1)
        sums_like_one = torch.allclose(sums, torch.ones_like(sums), atol=1e-3, rtol=1e-3)

    if finite and in_range and sums_like_one:
        return logits
    return F.softmax(logits, dim=1)


def logits_to_region_probs(logits, output_type="class"):
    """Convert model outputs to [WT, TC, ET] probabilities."""
    if isinstance(logits, (tuple, list)):
        logits = logits[0]

    output_type = (output_type or "class").lower()
    if output_type == "region":
        p = torch.sigmoid(logits)
        return p[:, :3]

    if output_type != "class":
        raise ValueError("output_type must be 'class' or 'region', got {}".format(output_type))

    prob = _class_logits_to_probs(logits)
    if prob.size(1) < 4:
        raise ValueError("class output must have at least 4 channels, got {}".format(prob.size(1)))

    p_wt = prob[:, 1] + prob[:, 2] + prob[:, 3]
    p_tc = prob[:, 1] + prob[:, 3]
    p_et = prob[:, 3]
    return torch.stack((p_wt, p_tc, p_et), dim=1).clamp_(0.0, 1.0)
