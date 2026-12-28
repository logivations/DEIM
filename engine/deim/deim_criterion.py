"""
DEIM: DETR with Improved Matching for Fast Convergence
Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from D-FINE (https://github.com/Peterande/D-FINE/)
Copyright (c) 2024 D-FINE Authors. All Rights Reserved.
"""

import torch
import torch.nn as nn
import torch.distributed
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
import torchvision

import copy

from .dfine_utils import bbox2distance
from .box_ops import box_cxcywh_to_xyxy, box_iou, generalized_box_iou
from .box_ops import aligned_box_iou, aligned_box_iof, aligned_generalized_box_iou
from .utils import filter_suppress_source_targets
from ..misc.dist_utils import get_world_size, is_dist_available_and_initialized
from ..core import register


@register()
class DEIMCriterion(nn.Module):
    """ This class computes the loss for DEIM.
    """
    __share__ = ['num_classes', ]
    __inject__ = ['matcher', ]

    def __init__(self, \
        matcher,
        weight_dict,
        losses,
        alpha=0.2,
        gamma=2.0,
        num_classes=80,
        reg_max=32,
        boxes_weight_format=None,
        share_matched_indices=False,
        mal_alpha=None,
        use_uni_set=True,
        ):
        """Create the criterion.
        Parameters:
            matcher: module able to compute a matching between targets and proposals.
            weight_dict: dict containing as key the names of the losses and as values their relative weight.
            losses: list of all the losses to be applied. See get_loss for list of available losses.
            num_classes: number of object categories, omitting the special no-object category.
            reg_max (int): Max number of the discrete bins in D-FINE.
            boxes_weight_format: format for boxes weight (iou, ).
        """
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.losses = losses
        self.boxes_weight_format = boxes_weight_format
        self.share_matched_indices = share_matched_indices
        self.alpha = alpha
        self.gamma = gamma
        self.fgl_targets, self.fgl_targets_dn = None, None
        self.own_targets, self.own_targets_dn = None, None
        self.reg_max = reg_max
        self.num_pos, self.num_neg = None, None
        self.mal_alpha = mal_alpha
        self.use_uni_set = use_uni_set

        # Filled by solver from dataset-resolved configs (class names → IDs)
        self.suppress_classes = {}  # {cat_id: [suppress_cat_ids]}
        self.ignore_tags_resolved = {}    # {tag_name: [cat_ids]}

        # Per-step caches for the suppress mask (see _prepare_suppress_cache)
        self._suppress_lut = None          # [max_src_id+1, num_classes] bool
        self._suppress_src_boxes = None    # per-image xyxy source boxes
        self._suppress_cls_mask = None     # [bs, num_classes] bool

    def loss_labels_focal(self, outputs, targets, indices, num_boxes):
        assert 'pred_logits' in outputs
        src_logits = outputs['pred_logits']
        idx = self._get_src_permutation_idx(indices)
        target_classes_o = self._gather_targets('labels', targets, indices)
        target_classes = torch.full(src_logits.shape[:2], self.num_classes,
                                    dtype=torch.int64, device=src_logits.device)
        target_classes[idx] = target_classes_o
        target = F.one_hot(target_classes, num_classes=self.num_classes+1)[..., :-1]
        loss = torchvision.ops.sigmoid_focal_loss(src_logits, target, self.alpha, self.gamma, reduction='none')
        
        # Apply custom suppressions for suppress-classes and ignore tags
        loss = self._apply_custom_suppresion(loss, outputs, indices, idx, src_logits)

        loss = loss.mean(1).sum() * src_logits.shape[1] / num_boxes

        return {'loss_focal': loss}

    def loss_labels_vfl(self, outputs, targets, indices, num_boxes, values=None):
        assert 'pred_boxes' in outputs
        idx = self._get_src_permutation_idx(indices)
        if values is None:
            src_boxes = outputs['pred_boxes'][idx]
            target_boxes = self._gather_targets('boxes', targets, indices)
            ious = aligned_box_iou(box_cxcywh_to_xyxy(src_boxes), box_cxcywh_to_xyxy(target_boxes)).detach()
        else:
            ious = values

        src_logits = outputs['pred_logits']
        target_classes_o = self._gather_targets('labels', targets, indices)
        target_classes = torch.full(src_logits.shape[:2], self.num_classes,
                                    dtype=torch.int64, device=src_logits.device)
        target_classes[idx] = target_classes_o
        target = F.one_hot(target_classes, num_classes=self.num_classes + 1)[..., :-1]

        target_score_o = torch.zeros_like(target_classes, dtype=src_logits.dtype)
        target_score_o[idx] = ious.to(target_score_o.dtype)
        target_score = target_score_o.unsqueeze(-1) * target

        pred_score = F.sigmoid(src_logits).detach()
        weight = self.alpha * pred_score.pow(self.gamma) * (1 - target) + target_score

        loss = F.binary_cross_entropy_with_logits(src_logits, target_score, weight=weight, reduction='none')
        
        # Apply custom suppressions for suppress-classes and ignore tags
        loss = self._apply_custom_suppresion(loss, outputs, indices, idx, src_logits)

        loss = loss.mean(1).sum() * src_logits.shape[1] / num_boxes
        return {'loss_vfl': loss}

    def loss_labels_mal(self, outputs, targets, indices, num_boxes, values=None):
        assert 'pred_boxes' in outputs
        idx = self._get_src_permutation_idx(indices)
        if values is None:
            src_boxes = outputs['pred_boxes'][idx]
            target_boxes = self._gather_targets('boxes', targets, indices)
            ious = aligned_box_iou(box_cxcywh_to_xyxy(src_boxes), box_cxcywh_to_xyxy(target_boxes)).detach()
        else:
            ious = values

        src_logits = outputs['pred_logits']
        target_classes_o = self._gather_targets('labels', targets, indices)
        target_classes = torch.full(src_logits.shape[:2], self.num_classes,
                                    dtype=torch.int64, device=src_logits.device)
        target_classes[idx] = target_classes_o
        target = F.one_hot(target_classes, num_classes=self.num_classes + 1)[..., :-1]

        target_score_o = torch.zeros_like(target_classes, dtype=src_logits.dtype)
        target_score_o[idx] = ious.to(target_score_o.dtype)
        target_score = target_score_o.unsqueeze(-1) * target

        pred_score = F.sigmoid(src_logits).detach()
        target_score = target_score.pow(self.gamma)
        if self.mal_alpha != None:
            weight = self.mal_alpha * pred_score.pow(self.gamma) * (1 - target) + target
        else:
            weight = pred_score.pow(self.gamma) * (1 - target) + target

        # print(" ### DEIM-gamma{}-alpha{} ### ".format(self.gamma, self.mal_alpha))
        loss = F.binary_cross_entropy_with_logits(src_logits, target_score, weight=weight, reduction='none')

        # Apply custom suppressions for suppress-classes and ignore tags
        loss = self._apply_custom_suppresion(loss, outputs, indices, idx, src_logits)
        
        loss = loss.mean(1).sum() * src_logits.shape[1] / num_boxes
        return {'loss_mal': loss}

    def loss_boxes(self, outputs, targets, indices, num_boxes, boxes_weight=None):
        """Compute the losses related to the bounding boxes, the L1 regression loss and the GIoU loss
           targets dicts must contain the key "boxes" containing a tensor of dim [nb_target_boxes, 4]
           The target boxes are expected in format (center_x, center_y, w, h), normalized by the image size.
        """
        assert 'pred_boxes' in outputs
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs['pred_boxes'][idx]
        target_boxes = self._gather_targets('boxes', targets, indices)
        losses = {}
        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction='none')
        losses['loss_bbox'] = loss_bbox.sum() / num_boxes

        loss_giou = 1 - aligned_generalized_box_iou(box_cxcywh_to_xyxy(src_boxes), box_cxcywh_to_xyxy(target_boxes))
        loss_giou = loss_giou if boxes_weight is None else loss_giou * boxes_weight
        losses['loss_giou'] = loss_giou.sum() / num_boxes

        return losses

    def loss_local(self, outputs, targets, indices, num_boxes, T=5):
        """Compute Fine-Grained Localization (FGL) Loss
            and Decoupled Distillation Focal (DDF) Loss. """

        losses = {}
        if 'pred_corners' in outputs:
            idx = self._get_src_permutation_idx(indices)
            target_boxes = self._gather_targets('boxes', targets, indices)

            pred_corners = outputs['pred_corners'][idx].reshape(-1, (self.reg_max+1))
            ref_points = outputs['ref_points'][idx].detach()
            with torch.no_grad():
                if self.fgl_targets_dn is None and 'is_dn' in outputs:
                        self.fgl_targets_dn= bbox2distance(ref_points, box_cxcywh_to_xyxy(target_boxes),
                                                        self.reg_max, outputs['reg_scale'], outputs['up'])
                if self.fgl_targets is None and 'is_dn' not in outputs:
                        self.fgl_targets = bbox2distance(ref_points, box_cxcywh_to_xyxy(target_boxes),
                                                        self.reg_max, outputs['reg_scale'], outputs['up'])

            target_corners, weight_right, weight_left = self.fgl_targets_dn if 'is_dn' in outputs else self.fgl_targets

            ious = aligned_box_iou(box_cxcywh_to_xyxy(outputs['pred_boxes'][idx]), box_cxcywh_to_xyxy(target_boxes))
            weight_targets = ious.unsqueeze(-1).repeat(1, 1, 4).reshape(-1).detach()

            losses['loss_fgl'] = self.unimodal_distribution_focal_loss(
                pred_corners, target_corners, weight_right, weight_left, weight_targets, avg_factor=num_boxes)

            if 'teacher_corners' in outputs:
                pred_corners = outputs['pred_corners'].reshape(-1, (self.reg_max+1))
                target_corners = outputs['teacher_corners'].reshape(-1, (self.reg_max+1))
                # The last layer is its own teacher. Comparing the memory instead of the values avoids a sync
                if outputs['pred_corners'].data_ptr() != outputs['teacher_corners'].data_ptr():
                    weight_targets_local = outputs['teacher_logits'].sigmoid().max(dim=-1)[0]

                    mask = torch.zeros_like(weight_targets_local, dtype=torch.bool)
                    mask[idx] = True
                    mask = mask.unsqueeze(-1).repeat(1, 1, 4).reshape(-1)

                    weight_targets_local[idx] = ious.reshape_as(weight_targets_local[idx]).to(weight_targets_local.dtype)
                    weight_targets_local = weight_targets_local.unsqueeze(-1).repeat(1, 1, 4).reshape(-1).detach()

                    loss_match_local = weight_targets_local * (T ** 2) * (nn.KLDivLoss(reduction='none')
                    (F.log_softmax(pred_corners / T, dim=1), F.softmax(target_corners.detach() / T, dim=1))).sum(-1)
                    if 'is_dn' not in outputs:
                        batch_scale = 8 / outputs['pred_boxes'].shape[0]  # Avoid the influence of batch size per GPU
                        self.num_pos, self.num_neg = (mask.sum() * batch_scale) ** 0.5, ((~mask).sum() * batch_scale) ** 0.5
                    loss_match_local = loss_match_local.float()  # a sum can overflow in half precision
                    loss_match_local1 = (loss_match_local * mask).sum() / mask.sum().clamp(min=1)
                    loss_match_local2 = (loss_match_local * ~mask).sum() / (~mask).sum().clamp(min=1)
                    losses['loss_ddf'] = (loss_match_local1 * self.num_pos + loss_match_local2 * self.num_neg) / (self.num_pos + self.num_neg)

        return losses

    @staticmethod
    def _mean_over_ranks(count, device):
        if get_world_size() > 1:
            count = torch.as_tensor([count], dtype=torch.float, device=device)
            torch.distributed.all_reduce(count)
            count = count.item() / get_world_size()
        return max(float(count), 1.0)

    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices (built once per matching result, on the GPU)
        return self._index_cache(indices)[:2]

    def _index_cache(self, indices):
        entry = self._idx_cache.get(id(indices))
        if entry is None:
            sizes = [len(src) for src, _ in indices]
            batch_idx = torch.repeat_interleave(torch.arange(len(sizes)), torch.tensor(sizes))
            src = torch.cat([src for src, _ in indices])
            tgt = torch.cat([tgt for _, tgt in indices])
            offsets = torch.repeat_interleave(torch.tensor(self._tgt_offsets), torch.tensor(sizes))
            dev = self._idx_device
            if src.device.type == 'cpu':
                packed = torch.stack([batch_idx, src, tgt + offsets]).to(dev, non_blocking=True)
                entry = (packed[0], packed[1], packed[2], indices)
            else:
                bo = torch.stack([batch_idx, offsets]).to(dev, non_blocking=True)
                entry = (bo[0], src, tgt + bo[1], indices)
            self._idx_cache[id(indices)] = entry  # keeps `indices` alive, so the id stays unique
        return entry

    def _gather_targets(self, key, targets, indices):
        # enc branch may pass class-agnostic targets: cache per target list
        all_t = self._tgt_cat.get((id(targets), key))
        if all_t is None:
            all_t = torch.cat([t[key] for t in targets])
            self._tgt_cat[(id(targets), key)] = all_t
        return all_t[self._index_cache(indices)[2]]

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def _get_go_indices(self, indices, indices_aux_list):
        """Get a matching union set across all decoder layers. """
        results = []
        for indices_aux in indices_aux_list:
            indices = [(torch.cat([idx1[0], idx2[0]]), torch.cat([idx1[1], idx2[1]]))
                        for idx1, idx2 in zip(indices.copy(), indices_aux.copy())]

        for ind in [torch.cat([idx[0][:, None], idx[1][:, None]], 1) for idx in indices]:
            # For each row (query) pick the most frequent (row, col) pair, without
            # the former per-pair .item() loop that synced GPU->CPU every step.
            # Ties are broken lexicographically (stable sort over the already
            # lexicographically sorted output of torch.unique); the old dict loop
            # relied on an unstable argsort, so its tie-breaks were arbitrary.
            unique, counts = torch.unique(ind, return_counts=True, dim=0)
            count_sort_indices = torch.argsort(counts, descending=True, stable=True)
            unique_sorted = unique[count_sort_indices]
            rows = unique_sorted[:, 0]
            uniq_rows, inverse = torch.unique(rows, return_inverse=True)
            first_pos = torch.full((uniq_rows.numel(),), rows.numel(),
                                   dtype=torch.long, device=ind.device)
            first_pos.scatter_reduce_(0, inverse,
                                      torch.arange(rows.numel(), device=ind.device),
                                      reduce='amin', include_self=True)
            # ascending first_pos reproduces the old dict-insertion order
            picked = unique_sorted[first_pos.sort().values]
            results.append((picked[:, 0].long(), picked[:, 1].long()))
        return results

    def _clear_cache(self):
        self.fgl_targets, self.fgl_targets_dn = None, None
        self.own_targets, self.own_targets_dn = None, None
        self.num_pos, self.num_neg = None, None
        self._suppress_source_targets = None
        self._ignore_tag_mask = None
        self._suppress_src_boxes = None
        self._suppress_cls_mask = None

    def _apply_custom_suppresion(self, loss, outputs, indices, idx, src_logits):
        """Apply suppress-classes and ignore-tag FP suppression to classification loss.

        Two independent suppression mechanisms are applied sequentially:
        1. Suppress-classes: zeros out loss for unmatched predictions that overlap
           (IoF > 0.5) with suppress-source regions (e.g. pallet_bulk zones),
           only for class IDs specified in suppress_classes config.
        2. Ignore-tag: zeros out loss for unmatched predictions on classes that
           were not annotated on this image (e.g. pallets_annotated=false suppresses
           all pallet-related class losses).

        Both only affect unmatched queries — matched predictions keep their full loss.

        Args:
            loss (Tensor): Classification loss tensor [bs, num_queries, num_classes].
            outputs (dict): Model outputs containing 'pred_boxes' [bs, num_queries, 4]
                used for IoF computation with suppress-source boxes.
            indices (list[tuple]): Hungarian matching result — list of (pred_idx, target_idx)
                tuples per batch element.
            idx (tuple): Permuted source indices (batch_idx, query_idx) from
                _get_src_permutation_idx(indices), identifying matched queries.
            src_logits (Tensor): Predicted logits [bs, num_queries, num_classes],
                used for shape/device reference.

        Returns:
            Tensor: Modified loss with suppressed entries zeroed out,
                same shape [bs, num_queries, num_classes].
        """
        # Suppress FP penalty for unmatched predictions overlapping suppress-source regions
        if self._suppress_source_targets is not None and self.suppress_classes:
            suppress_mask = self._get_suppress_mask(outputs, self._suppress_source_targets, indices)
            loss = loss * (~suppress_mask).float()

        # Suppress FP for classes not annotated on this image (ignore tags)
        if (
            self._ignore_tag_mask is not None
            and self._ignore_tag_mask.shape[-1] == src_logits.shape[-1]
            and self.ignore_tags_resolved
        ):
            ignore_mask = self._ignore_tag_mask.unsqueeze(1)  # [bs, 1, num_classes]
            matched_queries = torch.zeros(src_logits.shape[:2], dtype=torch.bool, device=src_logits.device)
            matched_queries[idx] = True
            unmatched = ~matched_queries.unsqueeze(-1)  # [bs, num_queries, 1]
            loss = loss * (~(ignore_mask & unmatched)).float()

        return loss

    def _prepare_suppress_cache(self, suppress_source_targets):
        """Precompute the target-derived parts of the suppress mask once per step.

        _get_suppress_mask runs inside every classification-loss call (~8 layer
        groups per step) but only its prediction-dependent part actually changes
        per layer. The per-image source boxes and the suppressed-class rows are
        step constants, and the old per-box `.item()` label loop was a GPU->CPU
        sync repeated for every layer group.
        """
        self._suppress_src_boxes = None
        self._suppress_cls_mask = None
        if not self.suppress_classes or not suppress_source_targets:
            return

        device = suppress_source_targets[0]['labels'].device
        if self._suppress_lut is None or self._suppress_lut.device != device \
                or self._suppress_lut.shape[1] != self.num_classes:
            lut = torch.zeros(max(self.suppress_classes.keys()) + 1, self.num_classes,
                              dtype=torch.bool, device=device)
            for src_id, dst_ids in self.suppress_classes.items():
                valid = [d for d in dst_ids if d < self.num_classes]
                if valid:
                    lut[src_id, valid] = True
            self._suppress_lut = lut

        if max(len(st['boxes']) for st in suppress_source_targets) == 0:
            return
        # Padded with empty boxes, which no prediction can overlap: one batch instead of a loop over images
        self._suppress_src_boxes = box_cxcywh_to_xyxy(
            pad_sequence([st['boxes'] for st in suppress_source_targets], batch_first=True))  # [bs, max_src, 4]
        labels = pad_sequence([st['labels'] for st in suppress_source_targets], batch_first=True, padding_value=-1)
        rows = self._suppress_lut[labels.clamp(min=0)] & (labels >= 0).unsqueeze(-1)
        self._suppress_cls_mask = rows.any(dim=1)  # [bs, num_classes]

    def _get_suppress_mask(self, outputs, suppress_source_targets, indices):
        """Mask [bs, num_queries, num_classes] — suppress FP cls loss for unmatched
        predictions overlapping suppress-source areas (e.g. pallet_bulk zones).
        """
        bs, num_queries, num_classes = outputs['pred_logits'].shape
        device = outputs['pred_logits'].device

        cls_mask = self._suppress_cls_mask
        if cls_mask is None or cls_mask.shape[-1] != num_classes:
            # No source boxes in this batch, or: class count of this head differs from the full one (class-agnostic
            # encoder branch) — no suppression, matching the old behavior.
            return torch.zeros(bs, num_queries, num_classes, dtype=torch.bool, device=device)

        # Build set of matched predictions (single scatter, no per-image loop)
        matched = torch.zeros(bs, num_queries, dtype=torch.bool, device=device)
        matched[self._get_src_permutation_idx(indices)] = True

        # Unmatched queries overlapping ANY suppress-source box (IoF > 0.5)
        pred_boxes = box_cxcywh_to_xyxy(outputs['pred_boxes'])
        iof = aligned_box_iof(pred_boxes[:, :, None], self._suppress_src_boxes[:, None])
        overlapping = ~matched & (iof.amax(dim=2) > 0.5)

        return overlapping.unsqueeze(-1) & cls_mask.unsqueeze(1)

    def _get_ignore_tag_mask(self, targets):
        """Build [bs, num_classes] mask — True = suppress FP loss for this class/image.
        When a tag (e.g. pallets_annotated) is false/missing for an image, all associated
        class IDs have their FP classification loss zeroed on that image.
        """
        bs = len(targets)
        device = targets[0]['labels'].device
        mask = torch.zeros(bs, self.num_classes, dtype=torch.bool, device=device)
        
        for tag_name, class_ids in self.ignore_tags_resolved.items():
            valid_ids = [c for c in class_ids if c < self.num_classes]
            if not valid_ids:
                continue

            cls_tensor = torch.tensor(valid_ids, device=device)
            # tag=false -> suppress; missing tag -> keep. Vectorized instead of a
            # per-image .item() loop (one GPU sync per image per step).
            present = torch.tensor([tag_name in t for t in targets], device=device)
            one = torch.ones((), dtype=torch.long, device=device)
            vals = torch.stack([t[tag_name].reshape(()).long() if tag_name in t else one
                                for t in targets])
            rows = present & (vals == 0)
            mask[:, cls_tensor] |= rows.unsqueeze(1)

        # Returned unconditionally: an all-False mask is a no-op downstream, and
        # the old `mask.any()` early-out was itself a per-step GPU sync.
        return mask

    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        loss_map = {
            'boxes': self.loss_boxes,
            'focal': self.loss_labels_focal,
            'vfl': self.loss_labels_vfl,
            'mal': self.loss_labels_mal,
            'local': self.loss_local,
        }
        assert loss in loss_map, f'do you really want to compute {loss} loss?'
        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)

    def forward(self, outputs, targets, **kwargs):
        """ This performs the loss computation.
        Parameters:
             outputs: dict of tensors, see the output specification of the model for the format
             targets: list of dicts, such that len(targets) == batch_size.
                      The expected keys in each dict depends on the losses applied, see each loss' doc
        """
        # Split targets: suppress-source classes excluded from matching/loss
        suppress_source_ids = set(self.suppress_classes.keys()) if self.suppress_classes else set()
        filtered_targets, suppress_source_targets = filter_suppress_source_targets(targets, suppress_source_ids)
        outputs_without_aux = {k: v for k, v in outputs.items() if 'aux' not in k}

        self._idx_cache, self._tgt_cat = {}, {}
        self._idx_device = outputs['pred_logits'].device
        self._tgt_offsets = [0]
        for t in filtered_targets[:-1]:
            self._tgt_offsets.append(self._tgt_offsets[-1] + len(t['labels']))

        # Retrieve the matching between the outputs of the last layer and the targets
        if 'aux_outputs' in outputs:
            aux_outputs_list = outputs['aux_outputs'] + ([outputs['pre_outputs']] if 'pre_outputs' in outputs else [])
            layers = [outputs_without_aux] + aux_outputs_list + outputs['enc_aux_outputs']
            matched = iter(self.matcher.forward_many(layers, filtered_targets))
        else:
            matched = iter([self.matcher(outputs_without_aux, filtered_targets)['indices']])
        indices = next(matched)
        self._clear_cache()
        self._suppress_source_targets = suppress_source_targets  # restore after _clear_cache
        self._ignore_tag_mask = self._get_ignore_tag_mask(targets)  # original targets, not filtered
        self._prepare_suppress_cache(suppress_source_targets)  # step-constant parts of suppress mask

        # Get the matching union set across all decoder layers.
        if 'aux_outputs' in outputs:
            cached_indices = [next(matched) for _ in aux_outputs_list]
            cached_indices_enc = [next(matched) for _ in outputs['enc_aux_outputs']]
            indices_go = self._get_go_indices(indices, cached_indices + cached_indices_enc)

            num_boxes_go = sum(len(x[0]) for x in indices_go)
            num_boxes_go = self._mean_over_ranks(num_boxes_go, outputs['pred_logits'].device)
        else:
            assert 'aux_outputs' in outputs, ''

        # Compute the average number of target boxes accross all nodes, for normalization purposes
        # Only count non-suppress-source targets
        num_boxes = sum(len(t["labels"]) for t in filtered_targets)
        num_boxes = self._mean_over_ranks(num_boxes, outputs['pred_logits'].device)

        # Compute all the requested losses, main loss
        losses = {}
        for loss in self.losses:
            # TODO, indices and num_box are different from RT-DETRv2
            use_uni_set = self.use_uni_set and (loss in ['boxes', 'local'])
            indices_in = indices_go if use_uni_set else indices
            num_boxes_in = num_boxes_go if use_uni_set else num_boxes
            meta = self.get_loss_meta_info(loss, outputs, filtered_targets, indices_in)
            l_dict = self.get_loss(loss, outputs, filtered_targets, indices_in, num_boxes_in, **meta)
            l_dict = {k: l_dict[k] * self.weight_dict[k] for k in l_dict if k in self.weight_dict}
            losses.update(l_dict)

        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
        if 'aux_outputs' in outputs:
            for i, aux_outputs in enumerate(outputs['aux_outputs']):
                if 'local' in self.losses:      # only work for local loss
                    aux_outputs['up'], aux_outputs['reg_scale'] = outputs['up'], outputs['reg_scale']
                for loss in self.losses:
                    # TODO, indices and num_box are different from RT-DETRv2
                    use_uni_set = self.use_uni_set and (loss in ['boxes', 'local'])
                    indices_in = indices_go if use_uni_set else cached_indices[i]
                    num_boxes_in = num_boxes_go if use_uni_set else num_boxes
                    meta = self.get_loss_meta_info(loss, aux_outputs, filtered_targets, indices_in)
                    l_dict = self.get_loss(loss, aux_outputs, filtered_targets, indices_in, num_boxes_in, **meta)

                    l_dict = {k: l_dict[k] * self.weight_dict[k] for k in l_dict if k in self.weight_dict}
                    l_dict = {k + f'_aux_{i}': v for k, v in l_dict.items()}
                    losses.update(l_dict)

        # In case of auxiliary traditional head output at first decoder layer. just for dfine
        if 'pre_outputs' in outputs:
            aux_outputs = outputs['pre_outputs']
            for loss in self.losses:
                # TODO, indices and num_box are different from RT-DETRv2
                use_uni_set = self.use_uni_set and (loss in ['boxes', 'local'])
                indices_in = indices_go if use_uni_set else cached_indices[-1]
                num_boxes_in = num_boxes_go if use_uni_set else num_boxes
                meta = self.get_loss_meta_info(loss, aux_outputs, filtered_targets, indices_in)
                l_dict = self.get_loss(loss, aux_outputs, filtered_targets, indices_in, num_boxes_in, **meta)

                l_dict = {k: l_dict[k] * self.weight_dict[k] for k in l_dict if k in self.weight_dict}
                l_dict = {k + '_pre': v for k, v in l_dict.items()}
                losses.update(l_dict)

        # In case of encoder auxiliary losses.
        if 'enc_aux_outputs' in outputs:
            assert 'enc_meta' in outputs, ''
            class_agnostic = outputs['enc_meta']['class_agnostic']
            if class_agnostic:
                orig_num_classes = self.num_classes
                self.num_classes = 1
                enc_targets = copy.deepcopy(filtered_targets)
                for t in enc_targets:
                    t['labels'] = torch.zeros_like(t["labels"])
            else:
                enc_targets = filtered_targets

            for i, aux_outputs in enumerate(outputs['enc_aux_outputs']):
                for loss in self.losses:
                    # TODO, indices and num_box are different from RT-DETRv2
                    use_uni_set = self.use_uni_set and (loss == 'boxes')
                    indices_in = indices_go if use_uni_set else cached_indices_enc[i]
                    num_boxes_in = num_boxes_go if use_uni_set else num_boxes
                    meta = self.get_loss_meta_info(loss, aux_outputs, enc_targets, indices_in)
                    l_dict = self.get_loss(loss, aux_outputs, enc_targets, indices_in, num_boxes_in, **meta)
                    l_dict = {k: l_dict[k] * self.weight_dict[k] for k in l_dict if k in self.weight_dict}
                    l_dict = {k + f'_enc_{i}': v for k, v in l_dict.items()}
                    losses.update(l_dict)

            if class_agnostic:
                self.num_classes = orig_num_classes

        # In case of cdn auxiliary losses.
        if 'dn_outputs' in outputs:
            assert 'dn_meta' in outputs, ''
            indices_dn = self.get_cdn_matched_indices(outputs['dn_meta'], filtered_targets)
            dn_num_boxes = num_boxes * outputs['dn_meta']['dn_num_group']

            for i, aux_outputs in enumerate(outputs['dn_outputs']):
                if 'local' in self.losses:      # only work for local loss
                    aux_outputs['is_dn'] = True
                    aux_outputs['up'], aux_outputs['reg_scale'] = outputs['up'], outputs['reg_scale']
                for loss in self.losses:
                    meta = self.get_loss_meta_info(loss, aux_outputs, filtered_targets, indices_dn)
                    l_dict = self.get_loss(loss, aux_outputs, filtered_targets, indices_dn, dn_num_boxes, **meta)
                    l_dict = {k: l_dict[k] * self.weight_dict[k] for k in l_dict if k in self.weight_dict}
                    l_dict = {k + f'_dn_{i}': v for k, v in l_dict.items()}
                    losses.update(l_dict)

            # In case of auxiliary traditional head output at first decoder layer, just for dfine
            if 'dn_pre_outputs' in outputs:
                aux_outputs = outputs['dn_pre_outputs']
                for loss in self.losses:
                    meta = self.get_loss_meta_info(loss, aux_outputs, filtered_targets, indices_dn)
                    l_dict = self.get_loss(loss, aux_outputs, filtered_targets, indices_dn, dn_num_boxes, **meta)
                    l_dict = {k: l_dict[k] * self.weight_dict[k] for k in l_dict if k in self.weight_dict}
                    l_dict = {k + '_dn_pre': v for k, v in l_dict.items()}
                    losses.update(l_dict)

        # For debugging Objects365 pre-train.
        losses = {k:torch.nan_to_num(v, nan=0.0) for k, v in losses.items()}
        return losses

    def get_loss_meta_info(self, loss, outputs, targets, indices):
        if self.boxes_weight_format is None:
            return {}

        src_boxes = outputs['pred_boxes'][self._get_src_permutation_idx(indices)]
        target_boxes = self._gather_targets('boxes', targets, indices)

        if self.boxes_weight_format == 'iou':
            iou, _ = box_iou(box_cxcywh_to_xyxy(src_boxes.detach()), box_cxcywh_to_xyxy(target_boxes))
            iou = torch.diag(iou)
        elif self.boxes_weight_format == 'giou':
            iou = torch.diag(generalized_box_iou(\
                box_cxcywh_to_xyxy(src_boxes.detach()), box_cxcywh_to_xyxy(target_boxes)))
        else:
            raise AttributeError()

        if loss in ('boxes', ):
            meta = {'boxes_weight': iou}
        elif loss in ('vfl', 'mal'):
            meta = {'values': iou}
        else:
            meta = {}

        return meta

    @staticmethod
    def get_cdn_matched_indices(dn_meta, targets):
        """get_cdn_matched_indices
        """
        dn_positive_idx, dn_num_group = dn_meta["dn_positive_idx"], dn_meta["dn_num_group"]
        num_gts = [len(t['labels']) for t in targets]

        dn_match_indices = []
        for i, num_gt in enumerate(num_gts):
            if num_gt > 0:
                gt_idx = torch.arange(num_gt, dtype=torch.int64)
                gt_idx = gt_idx.tile(dn_num_group)
                assert len(dn_positive_idx[i]) == len(gt_idx)
                dn_match_indices.append((dn_positive_idx[i], gt_idx))
            else:
                dn_match_indices.append((torch.zeros(0, dtype=torch.int64), torch.zeros(0, dtype=torch.int64)))

        return dn_match_indices


    def feature_loss_function(self, fea, target_fea):
        loss = (fea - target_fea) ** 2 * ((fea > 0) | (target_fea > 0)).float()
        return torch.abs(loss)


    def unimodal_distribution_focal_loss(self, pred, label, weight_right, weight_left, weight=None, reduction='sum', avg_factor=None):
        dis_left = label.long()
        dis_right = dis_left + 1

        loss = F.cross_entropy(pred, dis_left, reduction='none') * weight_left.reshape(-1) \
             + F.cross_entropy(pred, dis_right, reduction='none') * weight_right.reshape(-1)

        if weight is not None:
            weight = weight.float()
            loss = loss * weight

        if avg_factor is not None:
            loss = loss.sum() / avg_factor
        elif reduction == 'mean':
            loss = loss.mean()
        elif reduction == 'sum':
            loss = loss.sum()

        return loss

    def get_gradual_steps(self, outputs):
        num_layers = len(outputs['aux_outputs']) + 1 if 'aux_outputs' in outputs else 1
        step = .5 / (num_layers - 1)
        opt_list = [.5  + step * i for i in range(num_layers)] if num_layers > 1 else [1]
        return opt_list
