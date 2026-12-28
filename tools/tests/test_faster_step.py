"""The faster train step must do the same as the code it replaces.

Run in the training image, from the repository root:
    python3 tools/tests/test_faster_step.py
"""
import copy
import os
import sys
from unittest import mock

import torch
import torchvision.transforms.v2 as T
from PIL import Image, ImageDraw
from torchvision import tv_tensors

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from engine.data.transforms import RandomIoUCrop, SanitizeBoundingBoxes, ZoomOutIoUCropResize
from engine.deim import deim_criterion
from engine.deim.deim_criterion import DEIMCriterion
from engine.deim.denoising import get_contrastive_denoising_training_group
from engine.deim.matcher import HungarianMatcher
from engine.deim.utils import PackedTargets, filter_suppress_source_targets, split_and_move_targets
from engine.solver._solver import BaseSolver


def make_sample(seed, size=(1296, 972)):
    g = torch.Generator().manual_seed(seed)
    n = int(torch.randint(1, 8, (1,), generator=g))
    # smooth content: the two paths resample differently, sharp noise would only test the filter
    image = Image.linear_gradient('L').resize(size).convert('RGB')
    draw = ImageDraw.Draw(image)
    xy = torch.rand(n, 2, generator=g) * torch.tensor(size) * 0.8
    wh = (torch.rand(n, 2, generator=g) * 0.2 + 0.02) * torch.tensor(size)
    boxes = torch.cat([xy, xy + wh], 1)
    for i, b in enumerate(boxes.tolist()):
        draw.rectangle(b, fill=(30 * i, 255 - 30 * i, 128))
    target = {'boxes': tv_tensors.BoundingBoxes(boxes, format='XYXY', canvas_size=size[::-1]),
              'labels': torch.arange(n), 'area': wh.prod(1)}
    return image, target


def test_transform():
    size = [512, 512]
    old = [T.RandomZoomOut(fill=0), RandomIoUCrop(p=0.8), SanitizeBoundingBoxes(min_size=1), T.Resize(size)]
    new = ZoomOutIoUCropResize(size=size)
    worst = 0
    for seed in range(150):
        a = b = (*make_sample(seed), None)
        torch.manual_seed(seed)
        for op in old:
            a = op(a)
        torch.manual_seed(seed)
        b = new(b)
        assert a[0].size == b[0].size == (512, 512)
        for k in ('boxes', 'labels', 'area'):
            assert torch.equal(a[1][k].as_subclass(torch.Tensor), b[1][k].as_subclass(torch.Tensor)), (seed, k)
        pa, pb = (T.functional.pil_to_tensor(x[0]).float() for x in (a, b))
        worst = max(worst, float((pa - pb).abs().mean()))
    assert worst < 1.5, worst
    print(f'transform: boxes identical, worst mean pixel difference {worst:.2f} of 255')
    image, target = make_sample(0)
    a, b = T.Resize(size)(image, target), new.forward_no_aug(image, target, None)
    assert a[0].tobytes() == b[0].tobytes() and torch.equal(a[1]['boxes'], b[1]['boxes'])
    print('transform without augmentation: identical')


def test_targets():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    targets = []
    for seed in range(16):
        n = seed % 5  # includes images without objects
        g = torch.Generator().manual_seed(seed)
        targets.append({'boxes': torch.rand(n, 4, generator=g) * 0.4 + 0.1, 'labels': torch.randint(0, 6, (n,), generator=g),
                        'image_id': torch.tensor([seed]), 'pallets_annotated': torch.tensor(seed % 2)})
    packed = PackedTargets(targets)
    assert len(packed) == 16 and all(torch.equal(a[k], b[k]) for a, b in zip(packed, targets) for k in b)
    split = split_and_move_targets(packed, {3}, device)
    plain = [{k: v.to(device) for k, v in t.items()} for t in targets]
    for got, want in zip(filter_suppress_source_targets(split, {3}), filter_suppress_source_targets(plain, {3})):
        for a, b in zip(got, want):
            assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in ('boxes', 'labels', 'pallets_annotated'))
    for a, b in zip(split, plain):
        assert all(torch.equal(a[k], b[k]) for k in b)

    print('target split: identical')


def make_outputs(targets, num_classes, device, bins=33, queries=300, layers=3):
    """Random decoder outputs with the structure of DFINETransformer.forward in training mode."""
    bs = len(targets)
    embed = torch.nn.Embedding(num_classes + 1, 8, device=device)
    *_, dn_meta = get_contrastive_denoising_training_group(targets, num_classes, queries, embed)
    params = []

    def rand(*shape):
        params.append(torch.randn(*shape, device=device, requires_grad=True))
        return params[-1]

    def refined(q):
        logits, corners = rand(layers, bs, q, num_classes), rand(layers, bs, q, 4 * bins)
        boxes, refs = rand(layers, bs, q, 4).sigmoid() * 0.4 + 0.1, torch.rand(bs, q, 4, device=device) * 0.4 + 0.1
        return [{'pred_logits': logits[i], 'pred_boxes': boxes[i], 'pred_corners': corners[i], 'ref_points': refs,
                 'teacher_corners': corners[-1], 'teacher_logits': logits[-1]} for i in range(layers)]

    def plain(q):
        return {'pred_logits': rand(bs, q, num_classes), 'pred_boxes': rand(bs, q, 4).sigmoid() * 0.4 + 0.1}

    *aux, last = refined(queries)
    dn_queries = dn_meta['dn_num_split'][0]
    outputs = {k: v for k, v in last.items() if not k.startswith('teacher')}
    outputs.update(up=torch.tensor([0.5], device=device), reg_scale=torch.tensor([4.0], device=device),
                   aux_outputs=aux, pre_outputs=plain(queries), enc_aux_outputs=[plain(queries)],
                   enc_meta={'class_agnostic': False}, dn_outputs=refined(dn_queries),
                   dn_pre_outputs=plain(dn_queries), dn_meta=dn_meta)
    return outputs, params


def test_batched_losses():
    """The batched path against the per-layer code of DEIMCriterion.forward."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    num_classes = 6
    for kind in ('vfl', 'mal'):
        matcher = HungarianMatcher({'cost_class': 2, 'cost_bbox': 5, 'cost_giou': 2}, use_focal_loss=True)
        criterion = DEIMCriterion(
            matcher, {f'loss_{kind}': 1, 'loss_bbox': 5, 'loss_giou': 2, 'loss_fgl': 0.15, 'loss_ddf': 1.5},
            [kind, 'boxes', 'local'], alpha=0.75, gamma=2.0, num_classes=num_classes)
        criterion.suppress_classes = {3: [0, 1]}
        criterion.ignore_tags_resolved = {'pallets_annotated': [0, 3, 4]}
        for seed in range(10):
            torch.manual_seed(seed)
            targets = []
            for i in range(8):
                n = int(torch.randint(0, 9, (1,))) if i else 3  # includes images without objects
                targets.append({'boxes': torch.rand(n, 4) * 0.4 + 0.1, 'labels': torch.randint(0, num_classes, (n,)),
                                'pallets_annotated': torch.tensor(i % 2)})
            targets[0]['labels'][0] = 0
            targets = split_and_move_targets(targets, {3}, device)
            outputs, params = make_outputs(filter_suppress_source_targets(targets, {3})[0], num_classes, device)
            assert deim_criterion.can_batch_losses(criterion, outputs, filter_suppress_source_targets(targets, {3})[0])
            results = []
            for batched in (False, True):
                with mock.patch.object(deim_criterion, 'can_batch_losses', lambda *_: batched):
                    losses = criterion(outputs, targets)
                results.append((losses, torch.autograd.grad(sum(losses.values()), params, retain_graph=True)))
            (old, old_grads), (new, new_grads) = results
            assert old.keys() == new.keys(), old.keys() ^ new.keys()
            for k in old:
                assert torch.isclose(old[k], new[k], rtol=1e-5), (kind, seed, k, old[k], new[k])
            for a, b in zip(old_grads, new_grads):
                assert (a - b).norm() <= 1e-5 * a.norm(), (kind, seed, a.shape, (a - b).norm() / a.norm())
    print('batched losses: values and gradients equal to the per-layer code')


def test_resume_optimizer():
    """Checkpoints from before and after `fused: True` must continue under GradScaler."""
    if not torch.cuda.is_available():
        return print('resume: skipped, needs a GPU')

    def make_solver(fused, state=None):
        torch.manual_seed(0)
        solver = BaseSolver(None)
        solver.model = torch.nn.Linear(4, 2).cuda()
        solver.optimizer = torch.optim.AdamW(solver.model.parameters(), lr=1e-2, fused=fused)
        if state is not None:
            solver.load_state_dict(state)
        scaler = torch.amp.GradScaler()
        for i in range(3):
            scaler.scale(solver.model(torch.full((3, 4), i + 1., device='cuda')).square().sum()).backward()
            scaler.step(solver.optimizer)
            scaler.update()
            solver.optimizer.zero_grad()
        return solver

    for saved in (None, True):
        first = make_solver(saved)
        weights = []
        for fused in (None, True):
            state = {'model': first.model.state_dict(), 'optimizer': first.optimizer.state_dict()}
            weights.append(make_solver(fused, copy.deepcopy(state)).model.weight)
        assert torch.allclose(*weights, rtol=1e-5), (saved, weights)
    print('resume: same steps with and without fused AdamW')


if __name__ == '__main__':
    test_transform()
    test_targets()
    test_batched_losses()
    test_resume_optimizer()
