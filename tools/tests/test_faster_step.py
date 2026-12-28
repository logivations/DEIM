"""The faster train step must do the same as the code it replaces.

Run in the training image, from the repository root:
    python3 tools/tests/test_faster_step.py
"""
import os
import sys

import torch
import torchvision.transforms.v2 as T
from PIL import Image, ImageDraw
from torchvision import tv_tensors

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from engine.data.transforms import RandomIoUCrop, SanitizeBoundingBoxes, ZoomOutIoUCropResize
from engine.deim.matcher import HungarianMatcher
from engine.deim.utils import PackedTargets, filter_suppress_source_targets, split_and_move_targets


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


def test_targets_and_matcher():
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

    matcher = HungarianMatcher({'cost_class': 2, 'cost_bbox': 5, 'cost_giou': 2}, use_focal_loss=True)
    layers = [{'pred_logits': torch.randn(16, 300, 6, device=device),
               'pred_boxes': torch.rand(16, 300, 4, device=device) * 0.4 + 0.1} for _ in range(5)]
    for layer, many in zip(layers, matcher.forward_many(layers, plain)):
        for (i, j), (k, l) in zip(matcher(layer, plain)['indices'], many):
            assert torch.equal(i, k) and torch.equal(j, l)
    print('target split and matcher: identical')


if __name__ == '__main__':
    test_transform()
    test_targets_and_matcher()
