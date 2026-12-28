"""
Copied from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""

import math

import torch
import torch.nn as nn

import torchvision
import torchvision.transforms.v2 as T
import torchvision.transforms.v2.functional as F

import PIL
import PIL.Image

from typing import Any, Dict, List, Optional

from .._misc import convert_to_tv_tensor, _boxes_keys
from .._misc import Image, Video, Mask, BoundingBoxes
from .._misc import SanitizeBoundingBoxes

from ...core import register
torchvision.disable_beta_transforms_warning()


RandomPhotometricDistort = register()(T.RandomPhotometricDistort)
RandomZoomOut = register()(T.RandomZoomOut)
RandomHorizontalFlip = register()(T.RandomHorizontalFlip)
Resize = register()(T.Resize)
# ToImageTensor = register()(T.ToImageTensor)
# ConvertDtype = register()(T.ConvertDtype)
# PILToTensor = register()(T.PILToTensor)
SanitizeBoundingBoxes = register(name='SanitizeBoundingBoxes')(SanitizeBoundingBoxes)
RandomCrop = register()(T.RandomCrop)
Normalize = register()(T.Normalize)


@register()
class EmptyTransform(T.Transform):
    def __init__(self, ) -> None:
        super().__init__()

    def forward(self, *inputs):
        inputs = inputs if len(inputs) > 1 else inputs[0]
        return inputs


@register()
class PadToSize(T.Pad):
    _transformed_types = (
        PIL.Image.Image,
        Image,
        Video,
        Mask,
        BoundingBoxes,
    )
    def _get_params(self, flat_inputs: List[Any]) -> Dict[str, Any]:
        sp = F.get_spatial_size(flat_inputs[0])
        h, w = self.size[1] - sp[0], self.size[0] - sp[1]
        self.padding = [0, 0, w, h]
        return dict(padding=self.padding)

    def __init__(self, size, fill=0, padding_mode='constant') -> None:
        if isinstance(size, int):
            size = (size, size)
        self.size = size
        super().__init__(0, fill, padding_mode)

    def _transform(self, inpt: Any, params: Dict[str, Any]) -> Any:
        fill = self._fill[type(inpt)]
        padding = params['padding']
        return F.pad(inpt, padding=padding, fill=fill, padding_mode=self.padding_mode)  # type: ignore[arg-type]

    # For torchvision 0.22+ compatibility
    def transform(self, inpt: Any, params: Dict[str, Any]) -> Any:
        return self._transform(inpt, params)

    def __call__(self, *inputs: Any) -> Any:
        outputs = super().forward(*inputs)
        if len(outputs) > 1 and isinstance(outputs[1], dict):
            outputs[1]['padding'] = torch.tensor(self.padding)
        return outputs


@register()
class RandomIoUCrop(T.RandomIoUCrop):
    def __init__(self, min_scale: float = 0.3, max_scale: float = 1, min_aspect_ratio: float = 0.5, max_aspect_ratio: float = 2, sampler_options: Optional[List[float]] = None, trials: int = 40, p: float = 1.0):
        super().__init__(min_scale, max_scale, min_aspect_ratio, max_aspect_ratio, sampler_options, trials)
        self.p = p

    def __call__(self, *inputs: Any) -> Any:
        if torch.rand(1) >= self.p:
            return inputs if len(inputs) > 1 else inputs[0]

        return super().forward(*inputs)


def _recording(transform_cls):
    """Same transform, but remembers the parameters it sampled (None = not applied)."""
    class Recording(transform_cls):
        params = None

        def make_params(self, flat_inputs):
            self.params = super().make_params(flat_inputs)
            return self.params

        def check_inputs(self, flat_inputs):
            pass  # torchvision insists on an image, the boxes know the canvas size too
    return Recording


@register()
class ZoomOutIoUCropResize(nn.Module):
    """RandomZoomOut + RandomIoUCrop + SanitizeBoundingBoxes + Resize with one pixel operation.

    The separate ops pad and crop multi-megapixel canvases that Resize then shrinks to the
    training size. Here the original transforms run on the boxes only (same random numbers,
    same boxes); the image is resampled once, from the resulting window straight to `size`.
    """
    def __init__(self, size, fill=0, zoom_p=0.5, crop_p=0.8, min_size=1) -> None:
        super().__init__()
        self.size = size
        self.fill = fill
        self.zoom_out = _recording(T.RandomZoomOut)(fill=fill, p=zoom_p)
        self.iou_crop = _recording(RandomIoUCrop)(p=crop_p)
        self.sanitize = SanitizeBoundingBoxes(min_size=min_size)

    def forward(self, *inputs: Any) -> Any:
        return self._run(*(inputs if len(inputs) > 1 else inputs[0]), augment=True)

    def forward_no_aug(self, *inputs: Any) -> Any:
        """Resize only, used once the policy stops the augmentations."""
        return self._run(*(inputs if len(inputs) > 1 else inputs[0]), augment=False)

    def _run(self, image, target, dataset, augment):
        if 'masks' in target or 'keypoints' in target:
            raise NotImplementedError('ZoomOutIoUCropResize supports boxes only')
        width, height = image.size
        left, top, win_w, win_h = 0, 0, width, height  # window in image coordinates
        boxes = target['boxes']
        if augment:
            self.zoom_out.params = self.iou_crop.params = None
            # boxes alone in a dict: without an image, v2 would treat a plain tensor as one
            boxes = self.zoom_out({'boxes': boxes})['boxes']
            if self.zoom_out.params:
                pad_l, pad_t, pad_r, pad_b = self.zoom_out.params['padding']
                left, top = -pad_l, -pad_t
                win_w, win_h = width + pad_l + pad_r, height + pad_t + pad_b
            boxes = self.iou_crop({'boxes': boxes})['boxes']
            if self.iou_crop.params:
                crop = self.iou_crop.params
                left, top = left + crop['left'], top + crop['top']
                win_w, win_h = crop['width'], crop['height']
            target = {**target, 'boxes': boxes}
            image, target, dataset = self.sanitize(image, target, dataset)
        target = {**target, 'boxes': F.resize(target['boxes'], self.size)}
        return self._resample(image, left, top, win_w, win_h), target, dataset

    def _resample(self, image, left, top, win_w, win_h):
        out_h, out_w = self.size
        sx, sy = out_w / win_w, out_h / win_h
        # Output pixels that lie completely inside the image; the rest is padding
        x0 = max(0, math.ceil(-left * sx - 1e-6))
        y0 = max(0, math.ceil(-top * sy - 1e-6))
        x1 = min(out_w, math.floor((image.width - left) * sx + 1e-6))
        y1 = min(out_h, math.floor((image.height - top) * sy + 1e-6))
        if x1 <= x0 or y1 <= y0:
            return PIL.Image.new(image.mode, (out_w, out_h), self._fill(image))
        box = (max(0, left + x0 / sx), max(0, top + y0 / sy),
               min(image.width, left + x1 / sx), min(image.height, top + y1 / sy))
        part = image.resize((x1 - x0, y1 - y0), PIL.Image.Resampling.BILINEAR, box=box)
        if part.size == (out_w, out_h):
            return part
        output = PIL.Image.new(image.mode, (out_w, out_h), self._fill(image))
        output.paste(part, (x0, y0))
        return output

    def _fill(self, image):
        return tuple([self.fill] * len(image.getbands())) if isinstance(self.fill, (int, float)) else tuple(self.fill)


@register()
class ConvertBoxes(T.Transform):
    _transformed_types = (
        BoundingBoxes,
    )
    def __init__(self, fmt='', normalize=False) -> None:
        super().__init__()
        self.fmt = fmt
        self.normalize = normalize

    def _transform(self, inpt: Any, params: Dict[str, Any]) -> Any:
        spatial_size = getattr(inpt, _boxes_keys[1])
        if self.fmt:
            in_fmt = inpt.format.value.lower()
            inpt = torchvision.ops.box_convert(inpt, in_fmt=in_fmt, out_fmt=self.fmt.lower())
            inpt = convert_to_tv_tensor(inpt, key='boxes', box_format=self.fmt.upper(), spatial_size=spatial_size)

        if self.normalize:
            inpt = inpt / torch.tensor(spatial_size[::-1]).tile(2)[None]

        return inpt

    # For torchvision 0.22+ compatibility
    def transform(self, inpt: Any, params: Dict[str, Any]) -> Any:
        return self._transform(inpt, params)


@register()
class ConvertPILImage(T.Transform):
    _transformed_types = (
        PIL.Image.Image,
    )
    def __init__(self, dtype='float32', scale=True) -> None:
        super().__init__()
        self.dtype = dtype
        self.scale = scale

    def _transform(self, inpt: Any, params: Dict[str, Any]) -> Any:
        inpt = F.pil_to_tensor(inpt)
        if self.dtype == 'float32':
            inpt = inpt.float()

        if self.scale:
            inpt = inpt / 255.

        inpt = Image(inpt)

        return inpt

    # For torchvision 0.22+ compatibility
    def transform(self, inpt: Any, params: Dict[str, Any]) -> Any:
        return self._transform(inpt, params)
