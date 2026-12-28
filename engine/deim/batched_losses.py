"""The losses of DEIMCriterion for all decoder layers at once.

DEIMCriterion.forward computes every loss separately for ~9 sets of outputs (last layer, auxiliary,
encoder and denoising outputs). That is thousands of tiny GPU calls per step, and starting them takes
far longer than running them. The functions here do the same with one more leading dimension:
[layers, batch, queries, ...]. tools/tests/test_faster_step.py compares both.
"""
import numpy as np
import torch
import torch.nn.functional as F

from ..misc.dist_utils import get_world_size
from .box_ops import aligned_box_iou, aligned_generalized_box_iou, box_cxcywh_to_xyxy
from .dfine_utils import bbox2distance

SUPPORTED_LOSSES = {'vfl', 'mal', 'boxes', 'local'}


def _uniform(layers):
    return len({(o['pred_logits'].shape, o['pred_logits'].dtype, o['pred_boxes'].dtype) for o in layers}) == 1


def _main_layers(outputs):
    """Outputs that are matched to the targets, with the suffix of their loss names."""
    layers = [('', outputs)] + [(f'_aux_{i}', o) for i, o in enumerate(outputs['aux_outputs'])]
    if 'pre_outputs' in outputs:
        layers.append(('_pre', outputs['pre_outputs']))
    return layers + [(f'_enc_{i}', o) for i, o in enumerate(outputs['enc_aux_outputs'])]


def _denoising_layers(outputs):
    layers = [(f'_dn_{i}', o) for i, o in enumerate(outputs.get('dn_outputs', []))]
    if 'dn_pre_outputs' in outputs:
        layers.append(('_dn_pre', outputs['dn_pre_outputs']))
    return layers


def can_batch_losses(criterion, outputs, targets):
    if not (set(criterion.losses) <= SUPPORTED_LOSSES and criterion.use_uni_set
            and criterion.boxes_weight_format is None and criterion.matcher.use_focal_loss
            and 'aux_outputs' in outputs and 'enc_aux_outputs' in outputs
            and not outputs['enc_meta']['class_agnostic']
            and outputs['pred_logits'].shape[-1] == criterion.num_classes
            and any(len(t['labels']) for t in targets)):
        return False
    denoising = [o for _, o in _denoising_layers(outputs)]
    return _uniform([o for _, o in _main_layers(outputs)]) and (not denoising or _uniform(denoising))


def _flatten_matches(pairs, offsets):
    """Per-image (query, target) index pairs -> [3, n] of image, query, position in the concatenated targets."""
    image = np.repeat(np.arange(len(pairs)), [len(q) for q, _ in pairs])
    query = np.concatenate([np.asarray(q) for q, _ in pairs])
    target = np.concatenate([np.asarray(t) + o for (_, t), o in zip(pairs, offsets)])
    return np.stack([image, query, target]).astype(np.int64)


def _union_of_matches(matches):
    """For each query matched in any layer the target it is matched to most often (ties: the first target).

    Same as DEIMCriterion._get_go_indices, for the whole batch.
    """
    pairs = np.concatenate(matches, axis=1)
    # One integer per (image, query, target): np.unique on columns is much slower
    dims = pairs.max(axis=1) + 1
    keys, counts = np.unique(np.ravel_multi_index(pairs, dims), return_counts=True)
    pairs = np.stack(np.unravel_index(keys, dims))
    image, query, target = pairs
    pairs = pairs[:, np.lexsort((target, -counts, query, image))]
    first = np.ones(pairs.shape[1], dtype=bool)
    first[1:] = (pairs[:2, 1:] != pairs[:2, :-1]).any(axis=0)
    return pairs[:, first]


def _mean_over_ranks(count, device):
    if get_world_size() > 1:
        count = torch.as_tensor([count], dtype=torch.float, device=device)
        torch.distributed.all_reduce(count)
        count = count.item() / get_world_size()
    return max(float(count), 1.0)


def batched_losses(criterion, outputs, targets):
    """The dict of DEIMCriterion.forward. `targets`: without the suppress-source classes."""
    device = outputs['pred_logits'].device
    offsets = np.cumsum([0] + [len(t['labels']) for t in targets])
    main, denoising = _main_layers(outputs), _denoising_layers(outputs)

    # All indices are known on the CPU: copy them to the GPU at once
    matches = [_flatten_matches(pairs, offsets) for pairs in
               criterion.matcher.match_layers([o for _, o in main], targets)]
    union = _union_of_matches(matches)
    index_sets = [np.concatenate(matches, axis=1), union]
    if denoising:
        num_group = outputs['dn_meta']['dn_num_group']
        index_sets.append(_flatten_matches(criterion.get_cdn_matched_indices(outputs['dn_meta'], targets), offsets))
    layer = torch.from_numpy(np.repeat(np.arange(len(matches)), [m.shape[1] for m in matches]))
    packed = torch.from_numpy(np.concatenate(index_sets, axis=1))
    layer, packed = layer.to(device, non_blocking=True), packed.to(device, non_blocking=True)
    per_layer, union_idx, *dn_idx = packed.split([s.shape[1] for s in index_sets], dim=1)

    labels = torch.cat([t['labels'] for t in targets])
    boxes = torch.cat([t['boxes'] for t in targets])
    num_boxes = _mean_over_ranks(int(offsets[-1]), device)
    num_boxes_union = _mean_over_ranks(union.shape[1], device)

    groups = [(main, (layer, *per_layer), union_idx, num_boxes, num_boxes_union)]
    if denoising:
        n, idx = len(denoising), dn_idx[0]
        layer = torch.arange(n, device=device).repeat_interleave(idx.shape[1])
        groups.append((denoising, (layer, *idx.repeat(1, n)), idx, num_boxes * num_group, num_boxes * num_group))

    losses, ddf_weights = {}, None
    for layers, cls_idx, box_idx, cls_norm, box_norm in groups:
        names = [name for name, _ in layers]
        logits = torch.stack([o['pred_logits'] for _, o in layers])
        pred_boxes = torch.stack([o['pred_boxes'] for _, o in layers])
        terms = {}
        for loss in criterion.losses:
            if loss in ('vfl', 'mal'):
                terms[f'loss_{loss}'] = _classification_loss(
                    criterion, loss, logits, pred_boxes, cls_idx, labels, boxes, cls_norm)
            elif loss == 'boxes':
                terms['loss_bbox'], terms['loss_giou'] = _box_losses(pred_boxes, box_idx, boxes, box_norm)
            elif loss == 'local':
                refined = [o for _, o in layers if 'pred_corners' in o]  # always the first ones of the group
                terms['loss_fgl'], ddf, ddf_weights = _local_losses(
                    criterion, refined, pred_boxes, box_idx, boxes, box_norm, outputs['up'], outputs['reg_scale'], ddf_weights)
                if ddf is not None:
                    terms['loss_ddf'] = ddf
        for key, values in terms.items():
            if key not in criterion.weight_dict:
                continue
            values = torch.nan_to_num(values * criterion.weight_dict[key], nan=0.0).unbind(0)
            # Without a distillation term of the last layer: it is the teacher (first of main, last of denoising)
            offset = 1 if key == 'loss_ddf' and layers is main else 0
            losses.update({key + name: v for name, v in zip(names[offset:], values)})
    return losses


def _classification_loss(criterion, kind, logits, pred_boxes, idx, labels, boxes, num_boxes):
    layer, image, query, target = idx
    position = (layer, image, query)
    num_classes = logits.shape[-1]
    ious = aligned_box_iou(box_cxcywh_to_xyxy(pred_boxes[position].detach()), box_cxcywh_to_xyxy(boxes[target]))

    classes = torch.full(logits.shape[:3], num_classes, dtype=torch.int64, device=logits.device)
    classes[position] = labels[target]
    one_hot = F.one_hot(classes, num_classes=num_classes + 1)[..., :-1]
    score = torch.zeros_like(classes, dtype=logits.dtype)
    score[position] = ious.to(score.dtype)
    target_score = score.unsqueeze(-1) * one_hot

    pred_score = F.sigmoid(logits).detach()
    if kind == 'vfl':
        weight = criterion.alpha * pred_score.pow(criterion.gamma) * (1 - one_hot) + target_score
    else:
        target_score = target_score.pow(criterion.gamma)
        mal_alpha = 1 if criterion.mal_alpha is None else criterion.mal_alpha
        weight = mal_alpha * pred_score.pow(criterion.gamma) * (1 - one_hot) + one_hot
    loss = F.binary_cross_entropy_with_logits(logits, target_score, weight=weight, reduction='none')

    # See DEIMCriterion._apply_custom_suppresion
    matched = classes != num_classes
    if criterion.suppress_classes and criterion._suppress_cls_mask is not None:
        loss = loss * (~criterion._suppress_mask(pred_boxes.detach(), matched)).float()
    if criterion.ignore_tags_resolved:
        loss = loss * (~(criterion._ignore_tag_mask.unsqueeze(1) & ~matched.unsqueeze(-1))).float()
    return loss.mean(2).sum((1, 2)) * logits.shape[2] / num_boxes


def _box_losses(pred_boxes, idx, boxes, num_boxes):
    image, query, target = idx
    src, tgt = pred_boxes[:, image, query], boxes[target]
    loss_bbox = (src - tgt).abs().sum((1, 2)) / num_boxes
    giou = aligned_generalized_box_iou(box_cxcywh_to_xyxy(src), box_cxcywh_to_xyxy(tgt))
    return loss_bbox, (1 - giou).sum(1) / num_boxes


def _local_losses(criterion, layers, pred_boxes, idx, boxes, num_boxes, up, reg_scale, ddf_weights, T=5):
    """FGL loss per layer and DDF loss per layer that has a teacher, see DEIMCriterion.loss_local.

    ddf_weights: weights of matched and other queries. The main outputs set them, denoising reuses them.
    """
    image, query, target = idx
    num_layers, bins = len(layers), criterion.reg_max + 1
    corners = torch.stack([o['pred_corners'] for o in layers])  # [layers, bs, queries, 4 * bins]
    tgt_xyxy = box_cxcywh_to_xyxy(boxes[target])
    with torch.no_grad():
        # The reference points are the same for all layers
        distance, weight_right, weight_left = bbox2distance(
            layers[0]['ref_points'][image, query], tgt_xyxy, criterion.reg_max, reg_scale, up)
        ious = aligned_box_iou(box_cxcywh_to_xyxy(pred_boxes[:num_layers, image, query]), tgt_xyxy)  # [layers, n]

    fgl = criterion.unimodal_distribution_focal_loss(
        corners[:, image, query].reshape(-1, bins), distance.repeat(num_layers),
        weight_right.repeat(num_layers), weight_left.repeat(num_layers), reduction='none')
    fgl = (fgl * ious.reshape(-1).repeat_interleave(4).float()).reshape(num_layers, -1).sum(1) / num_boxes

    students = [i for i, o in enumerate(layers) if 'teacher_corners' in o
                and o['pred_corners'].data_ptr() != o['teacher_corners'].data_ptr()]
    if not students:
        return fgl, None, ddf_weights
    teacher = layers[students[0]]
    first, last = students[0], students[-1] + 1
    student_corners = corners[first:last]
    matched = torch.zeros(student_corners.shape[1:3], dtype=torch.bool, device=corners.device)
    matched[image, query] = True
    if ddf_weights is None:
        batch_scale = 8 / matched.shape[0]  # Avoid the influence of batch size per GPU
        ddf_weights = (matched.sum() * 4 * batch_scale) ** 0.5, ((~matched).sum() * 4 * batch_scale) ** 0.5
    num_pos, num_neg = ddf_weights

    with torch.no_grad():
        weight = teacher['teacher_logits'].sigmoid().amax(dim=-1).repeat(last - first, 1, 1)
        weight[:, image, query] = ious[first:last].to(weight.dtype)
        teacher_prob = F.softmax(teacher['teacher_corners'].unflatten(-1, (4, bins)) / T, dim=-1)
    student_log_prob = F.log_softmax(student_corners.unflatten(-1, (4, bins)) / T, dim=-1)
    kl = F.kl_div(student_log_prob, teacher_prob.expand_as(student_log_prob), reduction='none').sum(-1)
    kl = (weight.unsqueeze(-1) * (T ** 2) * kl).float().sum(-1)  # [layers, bs, queries], sum of the 4 sides
    pos = (kl * matched).sum((1, 2)) / (matched.sum() * 4).clamp(min=1)
    neg = (kl * ~matched).sum((1, 2)) / ((~matched).sum() * 4).clamp(min=1)
    return fgl, (pos * num_pos + neg * num_neg) / (num_pos + num_neg), ddf_weights
