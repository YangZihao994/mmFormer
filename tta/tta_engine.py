import copy
import math

import torch

from models.selective_lora import (
    adapter_drift_norm,
    beta_abs_max,
    beta_drift_norm,
    beta_norm,
    configure_lora_for_tta,
    get_adaptation_parameters,
    get_beta_parameters,
    norm_affine_drift_norm,
    reset_lora_adapters,
    set_sequence_weights,
    tta_adapter_parameter_names,
    update_params_include_lora_ab,
    update_params_include_norm_affine,
)
from tta.selective_losses import (
    prediction_quality_stats,
    reliability_mask_from_pseudo_target,
    selective_consistency_loss,
    teacher_ensemble_region_probs,
    weak_aug,
)
from tta.target_statistics import (
    compute_composition_proxy,
    compute_region_weights,
    compute_sequence_contribution,
)
from utils.brats_labels import logits_to_region_probs
from utils.full_modality_inference import (
    center_patch_for_tta,
    cfg_get,
    forward_full_modality,
    postprocess_prediction,
    select_foreground_patch_for_tta,
    sliding_window_inference_full,
)


def _float_loss(loss_dict, key):
    value = loss_dict.get(key)
    if value is None:
        return 0.0
    if torch.is_tensor(value):
        return float(value.detach().cpu())
    return float(value)


def _snapshot_adapter_parameters(model):
    adapter_names = tta_adapter_parameter_names(model)
    return {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if name in adapter_names
    }


@torch.no_grad()
def _restore_adapter_parameters(model, state):
    for name, param in model.named_parameters():
        if name in state:
            param.copy_(state[name])


@torch.no_grad()
def _copy_adapter_state(target_model, source_model):
    adapter_names = tta_adapter_parameter_names(source_model)
    source_parameters = dict(source_model.named_parameters())
    for name, param in target_model.named_parameters():
        if name in adapter_names:
            param.copy_(source_parameters[name])
    source_buffers = dict(source_model.named_buffers())
    for name, buffer in target_model.named_buffers():
        if name.endswith("sequence_weights"):
            buffer.copy_(source_buffers[name])


@torch.no_grad()
def _ema_update_online_teacher(online_teacher, student_model, momentum):
    adapter_names = tta_adapter_parameter_names(student_model)
    student_parameters = dict(student_model.named_parameters())
    for name, param in online_teacher.named_parameters():
        if name in adapter_names:
            param.mul_(momentum).add_(student_parameters[name].detach(), alpha=1.0 - momentum)
    source_buffers = dict(student_model.named_buffers())
    for name, buffer in online_teacher.named_buffers():
        if name.endswith("sequence_weights"):
            buffer.copy_(source_buffers[name])


def _accept_unlabeled_update(before, after, config):
    if not bool(cfg_get(config, "tta.quality_gate", True)):
        return True, "quality_gate_disabled"
    if not all(math.isfinite(float(value)) for value in list(before.values()) + list(after.values())):
        return False, "non_finite_quality_stat"

    entropy_tol = float(cfg_get(config, "tta.max_entropy_increase", 0.0))
    consistency_tol = float(cfg_get(config, "tta.max_consistency_increase", 0.0))
    pseudo_kl_tol = float(cfg_get(config, "tta.max_pseudo_kl_increase", 0.0))
    max_pseudo_mae = float(cfg_get(config, "tta.max_pseudo_mae", 1.0))
    min_improvement = float(cfg_get(config, "tta.min_quality_improvement", 0.0))

    failures = []
    if after["entropy"] > before["entropy"] + entropy_tol:
        failures.append("entropy_worsened")
    if after["consistency"] > before["consistency"] + consistency_tol:
        failures.append("consistency_worsened")
    if after["pseudo_kl"] > before["pseudo_kl"] + pseudo_kl_tol:
        failures.append("pseudo_kl_worsened")
    if after["pseudo_mae"] > max_pseudo_mae:
        failures.append("pseudo_drift_too_large")

    mode = str(cfg_get(config, "tta.quality_gate_mode", "non_worsening")).lower()
    entropy_improved = after["entropy"] < before["entropy"] - min_improvement
    consistency_improved = after["consistency"] < before["consistency"] - min_improvement
    pseudo_improved = after["pseudo_kl"] < before["pseudo_kl"] - min_improvement
    if mode == "both_improve" and not (entropy_improved and consistency_improved):
        failures.append("entropy_and_consistency_not_improved")
    elif mode == "any_improve" and not (entropy_improved or consistency_improved or pseudo_improved):
        failures.append("no_quality_improvement")
    elif mode not in ["non_worsening", "any_improve", "both_improve"]:
        raise ValueError("Unsupported TTA quality_gate_mode: {}".format(mode))
    return not failures, "accepted" if not failures else ",".join(failures)


def tta_inference_case(model, source_teacher, online_teacher, x, config, case_id=None, optimizer=None):
    update_params = cfg_get(config, "tta.update_params", "beta_only")
    adaptation_scope = cfg_get(config, "tta.adaptation_scope", "episodic")
    reset_beta = bool(cfg_get(config, "tta.reset_beta_per_case", adaptation_scope == "episodic"))
    reset_ab = bool(cfg_get(
        config,
        "tta.reset_ab_per_case",
        adaptation_scope == "episodic" and update_params_include_lora_ab(update_params),
    ))
    reset_norm_affine = bool(cfg_get(
        config,
        "tta.reset_norm_affine_per_case",
        adaptation_scope == "episodic" and update_params_include_norm_affine(update_params),
    ))
    if reset_beta or reset_ab or reset_norm_affine:
        reset_lora_adapters(
            model,
            reset_beta=reset_beta,
            reset_ab=reset_ab,
            reset_norm_affine=reset_norm_affine,
        )
    configure_lora_for_tta(model, update_params=update_params)
    if adaptation_scope != "online":
        _copy_adapter_state(online_teacher, model)

    model.eval()
    online_teacher.eval()
    if source_teacher is not None:
        source_teacher.eval()

    output_type = cfg_get(config, "model.output_type", "class")
    patch_size = int(cfg_get(config, "test.patch_size", 128))
    steps = int(cfg_get(config, "tta.steps", 3))
    lr = float(cfg_get(config, "tta.lr", 1e-3))
    beta_max = float(cfg_get(config, "tta.beta_max", 1.0))
    max_grad_norm = float(cfg_get(config, "tta.max_grad_norm", 0.0))
    log_progress = bool(cfg_get(config, "tta.log_progress", False))

    patch_selection = cfg_get(config, "tta.patch_selection", "center")
    if log_progress:
        print("Case {} TTA: computing online-teacher pseudo target statistics".format(case_id), flush=True)
    uniform_weights = torch.ones(x.size(1), device=x.device, dtype=x.dtype) / float(x.size(1))
    set_sequence_weights(online_teacher, uniform_weights)
    set_sequence_weights(model, uniform_weights)
    with torch.no_grad():
        if patch_selection == "teacher_foreground":
            teacher_logits_full = sliding_window_inference_full(
                online_teacher,
                x,
                config=config,
                case_id="{} online_teacher".format(case_id),
            )
            teacher_probs_full = logits_to_region_probs(teacher_logits_full, output_type=output_type)
            x_tta, patch_info = select_foreground_patch_for_tta(
                x,
                teacher_probs_full,
                patch_size=patch_size,
                overlap=float(cfg_get(config, "test.overlap", 0.5)),
            )
        else:
            x_tta = center_patch_for_tta(x, patch_size=patch_size)
            patch_info = {"start": "center", "foreground_score": 0.0}
        pseudo_seed = teacher_ensemble_region_probs(online_teacher, x_tta, config)
        a, _ = compute_sequence_contribution(
            online_teacher,
            x_tta,
            pseudo_seed,
            output_type=output_type,
            config=config,
        )
        set_sequence_weights(online_teacher, a)
        set_sequence_weights(model, a)
        pseudo_target = teacher_ensemble_region_probs(online_teacher, x_tta, config)
        logits0 = forward_full_modality(online_teacher, x_tta, config=config)
        _, P_drop_list = compute_sequence_contribution(
            online_teacher,
            x_tta,
            pseudo_target,
            output_type=output_type,
            config=config,
        )
        x_quality_aug = weak_aug(x_tta)
        logits_aug = forward_full_modality(online_teacher, x_quality_aug, config=config)
        P_aug = logits_to_region_probs(logits_aug, output_type=output_type)
        w_R, w_S = compute_region_weights(pseudo_target, P_aug, P_drop_list)
        reliable_mask, reliable_fraction, pseudo_entropy = reliability_mask_from_pseudo_target(pseudo_target, config)
        reliable_weight = w_R * reliable_mask
        composition = compute_composition_proxy(pseudo_target)

    beta_params = get_beta_parameters(model)
    adaptation_params = get_adaptation_parameters(model, update_params=update_params)
    min_tc_proxy = float(cfg_get(config, "tta.min_tc_proxy_for_update", 0.0))
    min_reliable_fraction = float(cfg_get(config, "tta.min_reliable_fraction_for_update", 1e-6))
    max_pseudo_entropy = float(cfg_get(config, "tta.max_pseudo_entropy_for_update", 1.0))
    skip_reasons = []
    if composition["c_TC"] < min_tc_proxy:
        skip_reasons.append("tc_proxy_below_threshold")
    if reliable_fraction < min_reliable_fraction:
        skip_reasons.append("reliable_fraction_below_threshold")
    if pseudo_entropy > max_pseudo_entropy:
        skip_reasons.append("pseudo_entropy_above_threshold")
    apply_update = not skip_reasons
    if log_progress:
        print(
            "Case {} TTA patch: start={}, foreground_score={:.6f}, c_TC={:.6f}, reliable={:.6f}, "
            "pseudo_entropy={:.6f}, attempt_update={}".format(
                case_id,
                patch_info["start"],
                patch_info["foreground_score"],
                composition["c_TC"],
                reliable_fraction,
                pseudo_entropy,
                apply_update,
            ),
            flush=True,
        )
        print(
            "Case {} TTA: sequence weights {}, adapting {} {} parameters for {} steps ({})".format(
                case_id,
                [round(float(v), 6) for v in a.detach().cpu().flatten()],
                sum(param.numel() for param in adaptation_params),
                update_params,
                steps,
                adaptation_scope,
            ),
            flush=True,
        )

    last_losses = {
        "total": torch.zeros((), device=x.device),
        "reliable": torch.zeros((), device=x.device),
        "sensitive": torch.zeros((), device=x.device),
        "source_anchor": torch.zeros((), device=x.device),
        "reg": torch.zeros((), device=x.device),
    }
    quality_before = prediction_quality_stats(model, x_tta, x_quality_aug, pseudo_target, reliable_weight, config)
    quality_after = dict(quality_before)
    update_attempted = bool(steps > 0 and adaptation_params and apply_update)
    update_accepted = False
    acceptance_reason = "update_not_attempted"

    if update_attempted:
        if optimizer is None:
            optimizer = torch.optim.AdamW(adaptation_params, lr=lr, weight_decay=0.0)
        adapter_snapshot = _snapshot_adapter_parameters(model)
        optimizer_snapshot = copy.deepcopy(optimizer.state_dict())
        for step in range(steps):
            optimizer.zero_grad()
            loss_dict = selective_consistency_loss(
                model,
                online_teacher,
                x_tta,
                w_R,
                w_S,
                config,
                pseudo_target=pseudo_target,
                reliable_mask=reliable_mask,
                source_teacher=source_teacher,
            )
            loss_dict["total"].backward()
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(adaptation_params, max_grad_norm)
            optimizer.step()
            for param in beta_params:
                param.data.clamp_(-beta_max, beta_max)
            last_losses = loss_dict
            if log_progress:
                print(
                    "Case {} TTA step {}/{}: total={:.6f}, beta_max={:.6f}".format(
                        case_id,
                        step + 1,
                        steps,
                        _float_loss(loss_dict, "total"),
                        beta_abs_max(model),
                    ),
                    flush=True,
                )
        quality_after = prediction_quality_stats(model, x_tta, x_quality_aug, pseudo_target, reliable_weight, config)
        update_accepted, acceptance_reason = _accept_unlabeled_update(quality_before, quality_after, config)
        if update_accepted:
            momentum = float(cfg_get(config, "tta.online_teacher_momentum", 0.99))
            momentum = min(max(momentum, 0.0), 1.0)
            _ema_update_online_teacher(online_teacher, model, momentum)
        else:
            _restore_adapter_parameters(model, adapter_snapshot)
            optimizer.load_state_dict(optimizer_snapshot)
    elif skip_reasons:
        acceptance_reason = ",".join(skip_reasons)

    with torch.no_grad():
        logits_probe = forward_full_modality(model, x_tta, config=config)
        P_probe = logits_to_region_probs(logits_probe, output_type=output_type)
        region_prob_mae = float(torch.mean(torch.abs(P_probe - pseudo_target)).cpu())
        if output_type == "class":
            baseline_probe = torch.argmax(logits0, dim=1)
            adapted_probe = torch.argmax(logits_probe, dim=1)
        else:
            baseline_probe = pseudo_target > 0.5
            adapted_probe = P_probe > 0.5
        prediction_change_fraction = float((baseline_probe != adapted_probe).float().mean().cpu())
        logits_adapt = sliding_window_inference_full(model, x, config=config, case_id=case_id)
        pred = postprocess_prediction(logits_adapt, output_type=output_type)

    logs = {
        "case_id": case_id,
        "composition": composition,
        "patch_info": patch_info,
        "update_attempted": update_attempted,
        "update_accepted": update_accepted,
        "acceptance_reason": acceptance_reason,
        "reliable_fraction": reliable_fraction,
        "pseudo_entropy": pseudo_entropy,
        "sequence_weights": [float(v) for v in a.detach().cpu().flatten()],
        "beta_norm": beta_norm(model),
        "beta_max": beta_abs_max(model),
        "beta_drift_norm": beta_drift_norm(model),
        "adapter_drift_norm": adapter_drift_norm(model),
        "norm_affine_drift_norm": norm_affine_drift_norm(model),
        "region_prob_mae": region_prob_mae,
        "prediction_change_fraction": prediction_change_fraction,
        "L_reliable": _float_loss(last_losses, "reliable"),
        "L_sensitive": _float_loss(last_losses, "sensitive"),
        "L_source_anchor": _float_loss(last_losses, "source_anchor"),
        "L_reg": _float_loss(last_losses, "reg"),
        "quality_before": quality_before,
        "quality_after": quality_after,
    }
    return pred, logs
