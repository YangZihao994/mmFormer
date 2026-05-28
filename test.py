import argparse
import copy
import csv
import os

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

import mmformer
from data.brats2023_full_modality import (
    BraTS2023FullModalityTestDataset,
    BraTSPreprocessedNpyTestDataset,
    brats2023_full_collate,
)
from data.datasets_nii import Brats_loadall_test_nii
from models.selective_lora import (
    configure_lora_for_tta,
    enable_instance_norm_affine,
    get_adaptation_parameters,
    get_beta_parameters,
    inject_selective_lora,
    update_params_include_norm_affine,
)
from predict import AverageMeter, test_softmax
from tta.tta_engine import tta_inference_case
from utils.brats_metrics import REGION_NAMES, RegionMetricAccumulator, evaluate_brats_regions
from utils.brats_labels import convert_brats_label_to_regions, remap_brats_label_for_class_training_or_eval
from utils.full_modality_inference import (
    cfg_get,
    postprocess_prediction,
    restore_cropped_volume,
    save_prediction_nifti,
    sliding_window_inference_full,
)
from utils.lr_scheduler import MultiEpochsDataLoader


LEGACY_MASKS = [
    [False, False, False, True], [False, True, False, False], [False, False, True, False], [True, False, False, False],
    [False, True, False, True], [False, True, True, False], [True, False, True, False], [False, False, True, True],
    [True, False, False, True], [True, True, False, False], [True, True, True, False], [True, False, True, True],
    [True, True, False, True], [False, True, True, True], [True, True, True, True],
]

LEGACY_MASK_NAMES = [
    "t2", "t1c", "t1", "flair", "t1cet2", "t1cet1", "flairt1", "t1t2", "flairt2", "flairt1ce",
    "flairt1cet1", "flairt1t2", "flairt1cet2", "t1cet1t2", "flairt1cet1t2",
]


DEFAULT_CONFIG = {
    "model": {
        "num_cls": 4,
        "output_type": "class",
        "modality_order": ["flair", "t1ce", "t1", "t2"],
        "data_parallel": True,
    },
    "test": {
        "full_modality_only": False,
        "use_missing_modality_inference": True,
        "enumerate_missing_patterns": True,
        "forward_with_mask": True,
        "patch_size": 128,
        "overlap": 0.5,
        "batch_size": 1,
        "num_workers": 0,
        "output_dir": None,
        "metrics_csv": None,
        "empty_hd95_policy": "diagonal",
        "log_patch_progress": False,
        "patch_progress_interval": 1,
    },
    "test_data": {
        "dataset": "legacy",
        "root": "",
        "split_file": "",
        "modalities": ["t1", "t1ce", "t2", "flair"],
        "modality_order": ["t1", "t1ce", "t2", "flair"],
        "file_patterns": {
            "t1": ["*t1.nii.gz", "*t1n.nii.gz", "*-t1n.nii.gz"],
            "t1ce": ["*t1ce.nii.gz", "*t1c.nii.gz", "*-t1c.nii.gz"],
            "t2": ["*t2.nii.gz", "*t2w.nii.gz", "*-t2w.nii.gz"],
            "flair": ["*flair.nii.gz", "*t2f.nii.gz", "*-t2f.nii.gz"],
            "seg": ["*seg.nii.gz", "*-seg.nii.gz"],
        },
    },
    "tta": {
        "enabled": False,
        "method": "target_stat_selective_lora",
        "steps": 3,
        "lr": 0.001,
        "lambda_s": 1.0,
        "lambda_reg": 0.0001,
        "lambda_ab_anchor": 1.0,
        "lambda_source_anchor": 0.0,
        "tau_core": 0.3,
        "seq_eps": 0.05,
        "seq_temperature": 1.0,
        "beta_max": 1.0,
        "drop_mode": "zero",
        "num_views": 3,
        "lora_rank": 4,
        "lora_init_scale": 0.001,
        "lora_delta_ratio": 0.5,
        "lora_init_mode": "frozen_random",
        "lora_alpha": None,
        "lora_beta_init": None,
        "target_lora_modules": ["fusion", "bottleneck", "decoder", "seg_head"],
        "use_lora": True,
        "target_norm_modules": [],
        "update_params": "beta_only",
        "adaptation_scope": "episodic",
        "update_bn": False,
        "reset_beta_per_case": True,
        "reset_ab_per_case": False,
        "reset_norm_affine_per_case": False,
        "source_anchor_mode": "embedded",
        "online_teacher_momentum": 0.99,
        "teacher_ensemble_flips": [],
        "max_reliable_entropy": 0.55,
        "min_reliable_wt_prob": 0.10,
        "min_reliable_fraction_for_update": 1e-6,
        "max_pseudo_entropy_for_update": 1.0,
        "quality_gate": True,
        "quality_gate_mode": "non_worsening",
        "max_entropy_increase": 0.0,
        "max_consistency_increase": 0.0,
        "max_pseudo_kl_increase": 0.0,
        "max_pseudo_mae": 1.0,
        "min_quality_improvement": 0.0,
        "lambda_norm_anchor": 1.0,
    },
}


def deep_update(base, updates):
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path):
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if path:
        with open(path, "r") as f:
            loaded = yaml.safe_load(f) or {}
        deep_update(cfg, loaded)
    return cfg


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="", type=str)
    parser.add_argument("--datapath", default=None, type=str)
    parser.add_argument("--test_file", default=None, type=str)
    parser.add_argument("--resume", default=None, type=str)
    parser.add_argument("--dataname", default="BRATS2018", type=str)
    parser.add_argument("--savepath", default=None, type=str)
    parser.add_argument("--num_cls", default=None, type=int)
    return parser.parse_args()


def apply_cli_overrides(cfg, args):
    if args.datapath is not None:
        cfg["test_data"]["root"] = args.datapath
    if args.test_file is not None:
        cfg["test_data"]["split_file"] = args.test_file
    if args.savepath is not None:
        cfg["test"]["output_dir"] = args.savepath
    if args.num_cls is not None:
        cfg["model"]["num_cls"] = args.num_cls
    if args.resume is not None:
        cfg["resume"] = args.resume
    return cfg


def _state_dict_has_module_prefix(state_dict):
    return any(key.startswith("module.") for key in state_dict.keys())


def _model_has_module_prefix(model):
    return any(key.startswith("module.") for key in model.state_dict().keys())


def _align_state_dict_prefix(state_dict, model):
    state_has_module = _state_dict_has_module_prefix(state_dict)
    model_has_module = _model_has_module_prefix(model)
    if state_has_module == model_has_module:
        return state_dict
    if state_has_module and not model_has_module:
        return {key.replace("module.", "", 1): value for key, value in state_dict.items()}
    return {"module." + key: value for key, value in state_dict.items()}


def load_trusted_checkpoint(path, map_location=None):
    """Load a checkpoint generated by this training pipeline across PyTorch versions."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def build_model(cfg, device):
    model = mmformer.Model(num_cls=int(cfg_get(cfg, "model.num_cls", 4)))
    use_dp = bool(cfg_get(cfg, "model.data_parallel", True)) and torch.cuda.is_available()
    if use_dp:
        model = torch.nn.DataParallel(model)
    model = model.to(device)

    resume = cfg.get("resume", "")
    if not resume:
        raise ValueError("A checkpoint path must be provided by config.resume or --resume")
    checkpoint = load_trusted_checkpoint(resume, map_location=device)
    state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    state_dict = _align_state_dict_prefix(state_dict, model)
    model.load_state_dict(state_dict, strict=True)
    return model


def freeze_model(model):
    for param in model.parameters():
        param.requires_grad_(False)
    model.eval()
    return model


def dice_regions(pred, target):
    pred = pred.detach().cpu()
    target = target.detach().cpu()
    scores = []
    eps = 1e-8
    for batch_idx in range(pred.size(0)):
        if pred.dim() == 5 and pred.size(1) == 3:
            pred_regions = pred[batch_idx].float()
        else:
            pred_regions = convert_brats_label_to_regions(pred[batch_idx]).float()
        target_regions = convert_brats_label_to_regions(target[batch_idx]).float()
        case_scores = []
        for region_idx in range(3):
            p = pred_regions[region_idx]
            t = target_regions[region_idx]
            inter = 2.0 * torch.sum(p * t) + eps
            denom = torch.sum(p) + torch.sum(t) + eps
            case_scores.append(float(inter / denom))
        scores.append(case_scores)
    return scores


def write_region_metrics_csv(rows, path):
    if not path:
        return
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "case_id",
                "WT_Dice", "WT_HD95_mm",
                "TC_Dice", "TC_HD95_mm",
                "ET_Dice", "ET_HD95_mm",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def run_full_modality_test(cfg):
    print("Full modality only mode enabled", flush=True)
    print("Training logic unchanged", flush=True)
    print("Missing-modality inference disabled only for test", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device: {}".format(device), flush=True)
    print("Discovering test cases under: {}".format(cfg_get(cfg, "test_data.root", "")), flush=True)
    dataset_name = cfg_get(cfg, "test_data.dataset", "brats2023_full")
    if dataset_name == "brats_preprocessed_npy":
        dataset = BraTSPreprocessedNpyTestDataset.from_config(cfg["test_data"])
        print("Test preprocessing: training-aligned mmFormer npy input", flush=True)
    else:
        dataset = BraTS2023FullModalityTestDataset.from_config(cfg["test_data"])
        print("Test preprocessing: direct NIfTI full-modality input", flush=True)
    print("Discovered {} test cases".format(len(dataset)), flush=True)
    loader = DataLoader(
        dataset,
        batch_size=int(cfg_get(cfg, "test.batch_size", 1)),
        shuffle=False,
        num_workers=int(cfg_get(cfg, "test.num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
        collate_fn=brats2023_full_collate,
    )

    print("Loading checkpoint: {}".format(cfg.get("resume", "")), flush=True)
    model = build_model(cfg, device)
    model.eval()
    print("Checkpoint loaded", flush=True)

    tta_enabled = bool(cfg_get(cfg, "tta.enabled", False))
    source_teacher = None
    online_teacher = None
    tta_optimizer = None
    if tta_enabled:
        tta_seed = cfg_get(cfg, "tta.seed", None)
        if tta_seed is not None:
            torch.manual_seed(int(tta_seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(tta_seed))
        source_anchor_mode = str(cfg_get(cfg, "tta.source_anchor_mode", "embedded")).lower()
        lambda_source_anchor = float(cfg_get(cfg, "tta.lambda_source_anchor", 0.0))
        if source_anchor_mode not in ["embedded", "explicit"]:
            raise ValueError("Unsupported source_anchor_mode: {}".format(source_anchor_mode))
        if source_anchor_mode == "embedded" and bool(cfg_get(cfg, "tta.update_bn", False)):
            raise ValueError("Embedded source anchor requires tta.update_bn=false")
        if source_anchor_mode == "explicit" and lambda_source_anchor > 0:
            source_teacher = freeze_model(copy.deepcopy(model))
        update_params = cfg_get(cfg, "tta.update_params", "beta_only")
        injected = []
        if bool(cfg_get(cfg, "tta.use_lora", True)):
            injected = inject_selective_lora(
                model,
                target_keywords=cfg_get(cfg, "tta.target_lora_modules", ["fusion", "bottleneck", "decoder", "seg_head"]),
                rank=int(cfg_get(cfg, "tta.lora_rank", 4)),
                num_modalities=4,
                init_scale=float(cfg_get(cfg, "tta.lora_init_scale", 0.001)),
                delta_ratio=float(cfg_get(cfg, "tta.lora_delta_ratio", 0.5)),
                init_mode=cfg_get(cfg, "tta.lora_init_mode", "frozen_random"),
                lora_alpha=cfg_get(cfg, "tta.lora_alpha", None),
                beta_init=cfg_get(cfg, "tta.lora_beta_init", None),
            )
        else:
            print("Selective LoRA injection disabled by config")
        norm_affine_modules = []
        if update_params_include_norm_affine(update_params) or bool(cfg_get(cfg, "tta.enable_norm_affine_adapters", False)):
            norm_affine_modules = enable_instance_norm_affine(
                model,
                target_keywords=cfg_get(cfg, "tta.target_norm_modules", []),
            )
        adaptation_scope = cfg_get(cfg, "tta.adaptation_scope", "episodic")
        configure_lora_for_tta(model, update_params=update_params)
        adaptation_params = get_adaptation_parameters(model, update_params=update_params)
        online_teacher = freeze_model(copy.deepcopy(model))
        beta_count = sum(param.numel() for param in get_beta_parameters(model))
        adaptation_count = sum(param.numel() for param in adaptation_params)
        print("TTA enabled: continual Selective LoRA with EMA online teacher")
        print("Injected LoRA module count: {}".format(len(injected)))
        print("Enabled InstanceNorm affine adapter count: {}".format(len(norm_affine_modules)))
        print("Trainable beta parameter count: {}".format(beta_count))
        print("TTA update params: {} ({} parameters)".format(update_params, adaptation_count))
        print("TTA adaptation scope: {}".format(adaptation_scope))
        print("TTA source anchor mode: {} (lambda={})".format(source_anchor_mode, lambda_source_anchor))
        print("TTA quality gate: {} ({})".format(
            bool(cfg_get(cfg, "tta.quality_gate", True)),
            cfg_get(cfg, "tta.quality_gate_mode", "non_worsening"),
        ))
        print("TTA online teacher EMA momentum: {}".format(cfg_get(cfg, "tta.online_teacher_momentum", 0.99)))
        print("Frozen LoRA effective delta ratio: {}".format(cfg_get(cfg, "tta.lora_delta_ratio", 0.5)))
        if adaptation_scope == "online" and adaptation_params:
            tta_optimizer = torch.optim.AdamW(
                adaptation_params,
                lr=float(cfg_get(cfg, "tta.lr", 1e-3)),
                weight_decay=0.0,
            )
            print("Online TTA adapter, EMA teacher, and optimizer state persist across cases")
            print("Cases arrive in DataLoader order; labels are evaluated only after each prediction")
        if not bool(cfg_get(cfg, "tta.update_bn", False)):
            model.eval()
    else:
        print("TTA disabled: ordinary full-modality inference", flush=True)

    region_meter = RegionMetricAccumulator()
    metric_rows = []
    output_dir = cfg_get(cfg, "test.output_dir", None)
    metrics_csv = cfg_get(cfg, "test.metrics_csv", None)
    empty_hd95_policy = cfg_get(cfg, "test.empty_hd95_policy", "diagonal")
    output_type = cfg_get(cfg, "model.output_type", "class")
    print("Evaluation metrics: WT/TC/ET Dice and HD95 (mm)", flush=True)
    print("HD95 empty-region policy: {}".format(empty_hd95_policy), flush=True)

    for batch_index, batch in enumerate(loader):
        x = batch["image"].to(device, non_blocking=True)
        case_ids = batch["case_id"]
        metadata = batch["metadata"]
        print(
            "Starting case {}/{}: {}".format(batch_index + 1, len(loader), ", ".join(case_ids)),
            flush=True,
        )

        if tta_enabled:
            if x.size(0) != 1:
                raise ValueError("TTA path expects batch_size=1, got {}".format(x.size(0)))
            pred, logs = tta_inference_case(
                model,
                source_teacher,
                online_teacher,
                x,
                cfg,
                case_id=case_ids[0],
                optimizer=tta_optimizer,
            )
            print("Case {} sequence weights: {}".format(case_ids[0], logs["sequence_weights"]))
            print("Case {} composition proxy: {}".format(case_ids[0], logs["composition"]))
            print(
                "Case {} unlabeled gate: attempted={}, accepted={}, reason={}, reliable_fraction={:.6f}, "
                "pseudo_entropy={:.6f}".format(
                    case_ids[0],
                    logs["update_attempted"],
                    logs["update_accepted"],
                    logs["acceptance_reason"],
                    logs["reliable_fraction"],
                    logs["pseudo_entropy"],
                )
            )
            print("Case {} beta norm: {:.6f}".format(case_ids[0], logs["beta_norm"]))
            print("Case {} beta max: {:.6f}".format(case_ids[0], logs["beta_max"]))
            print("Case {} beta drift norm: {:.6f}".format(case_ids[0], logs["beta_drift_norm"]))
            print("Case {} adapter drift norm: {:.6f}".format(case_ids[0], logs["adapter_drift_norm"]))
            print("Case {} norm affine drift norm: {:.6f}".format(case_ids[0], logs["norm_affine_drift_norm"]))
            print(
                "Case {} TTA output delta: region_prob_mae={:.8f}, prediction_change={:.6f}".format(
                    case_ids[0], logs["region_prob_mae"], logs["prediction_change_fraction"]
                )
            )
            print(
                "Case {} losses: reliable={:.6f}, sensitive={:.6f}, source_anchor={:.6f}, reg={:.6f}".format(
                    case_ids[0], logs["L_reliable"], logs["L_sensitive"], logs["L_source_anchor"], logs["L_reg"]
                )
            )
            print(
                "Case {} unlabeled quality before/candidate: entropy {:.6f}/{:.6f}, consistency {:.6f}/{:.6f}, "
                "pseudo_kl {:.6f}/{:.6f}, pseudo_mae {:.6f}/{:.6f}".format(
                    case_ids[0],
                    logs["quality_before"]["entropy"], logs["quality_after"]["entropy"],
                    logs["quality_before"]["consistency"], logs["quality_after"]["consistency"],
                    logs["quality_before"]["pseudo_kl"], logs["quality_after"]["pseudo_kl"],
                    logs["quality_before"]["pseudo_mae"], logs["quality_after"]["pseudo_mae"],
                )
            )
        else:
            with torch.no_grad():
                logits = sliding_window_inference_full(
                    model,
                    x,
                    config=cfg,
                    num_cls=int(cfg_get(cfg, "model.num_cls", 4)),
                    case_id=case_ids[0] if len(case_ids) == 1 else None,
                )
                pred = postprocess_prediction(logits, output_type=output_type)

        restored_preds = [restore_cropped_volume(pred[idx], metadata[idx]) for idx in range(len(case_ids))]
        for idx, case_id in enumerate(case_ids):
            saved = save_prediction_nifti(restored_preds[idx], metadata[idx], output_dir, case_id)
            if saved:
                print("Case {} saved prediction: {}".format(case_id, saved))

        labels = batch["label"]
        if labels is not None:
            labels = remap_brats_label_for_class_training_or_eval(labels)
            for idx, case_id in enumerate(case_ids):
                spacing = metadata[idx].get("spacing") or (1.0, 1.0, 1.0)
                target = restore_cropped_volume(labels[idx], metadata[idx])
                result = evaluate_brats_regions(
                    restored_preds[idx],
                    target,
                    spacing=spacing,
                    empty_hd95_policy=empty_hd95_policy,
                )
                region_meter.update(result)
                metric_rows.append(
                    {
                        "case_id": case_id,
                        "WT_Dice": result["WT"]["dice"],
                        "WT_HD95_mm": result["WT"]["hd95"],
                        "TC_Dice": result["TC"]["dice"],
                        "TC_HD95_mm": result["TC"]["hd95"],
                        "ET_Dice": result["ET"]["dice"],
                        "ET_HD95_mm": result["ET"]["hd95"],
                    }
                )
                print(
                    "Case {} | WT Dice {:.4f} HD95 {:.4f} mm | TC Dice {:.4f} HD95 {:.4f} mm | "
                    "ET Dice {:.4f} HD95 {:.4f} mm".format(
                        case_id,
                        result["WT"]["dice"], result["WT"]["hd95"],
                        result["TC"]["dice"], result["TC"]["hd95"],
                        result["ET"]["dice"], result["ET"]["hd95"],
                    )
                )

    if metric_rows:
        summary = region_meter.summary()
        print("Average metrics:")
        for name in REGION_NAMES:
            metric = summary[name]
            print(
                "  {}: Dice {:.4f}, HD95 {:.4f} mm ({} cases)".format(
                    name, metric["dice"], metric["hd95"], metric["count"]
                )
            )
        write_region_metrics_csv(metric_rows, metrics_csv)
        if metrics_csv:
            print("Metrics CSV: {}".format(metrics_csv))


def run_legacy_missing_modality_test(cfg, args):
    test_transforms = "Compose([NumpyType((np.float32, np.int64)),])"
    datapath = cfg_get(cfg, "test_data.root", "") or ""
    test_file = cfg_get(cfg, "test_data.split_file", "") or ""
    resume = cfg.get("resume", args.resume or "")
    dataname = args.dataname
    num_cls = int(cfg_get(cfg, "model.num_cls", 4))

    test_set = Brats_loadall_test_nii(transforms=test_transforms, root=datapath, test_file=test_file)
    test_loader = MultiEpochsDataLoader(dataset=test_set, batch_size=1, shuffle=False, num_workers=0, pin_memory=True)

    model = mmformer.Model(num_cls=num_cls)
    model = torch.nn.DataParallel(model).cuda()
    checkpoint = load_trusted_checkpoint(resume)
    model.load_state_dict(checkpoint["state_dict"])

    test_score = AverageMeter()
    with torch.no_grad():
        print("###########test set wi/wo postprocess###########")
        for i, mask in enumerate(LEGACY_MASKS):
            print("{}".format(LEGACY_MASK_NAMES[i]))
            dice_score = test_softmax(
                test_loader,
                model,
                dataname=dataname,
                feature_mask=mask,
            )
            test_score.update(dice_score)
        print("Avg scores: {}".format(test_score.avg))


def main():
    args = parse_args()
    cfg = apply_cli_overrides(load_config(args.config), args)
    if cfg_get(cfg, "test_data.dataset", "") in ["brats2023_full", "brats_preprocessed_npy"]:
        cfg["test"]["full_modality_only"] = True
        cfg["test"]["use_missing_modality_inference"] = False
        cfg["test"]["enumerate_missing_patterns"] = False

    if bool(cfg_get(cfg, "test.full_modality_only", False)):
        run_full_modality_test(cfg)
    else:
        run_legacy_missing_modality_test(cfg, args)


if __name__ == "__main__":
    main()
