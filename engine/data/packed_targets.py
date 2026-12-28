import torch


class PackedTargets:
    """Targets of one batch as one tensor per key instead of one per image and key.

    Built in the DataLoader workers: hundreds of tiny tensors per batch keep the pin-memory
    thread busy, which competes with the training loop for the GIL. Iterating yields the
    usual per-image dicts.
    """
    def __init__(self, targets):
        # key -> (tensor, number of rows per image or None for scalars)
        self.data = {}
        for k in targets[0]:
            vals = [t[k].as_subclass(torch.Tensor) for t in targets]
            if vals[0].dim() == 0:
                self.data[k] = (torch.stack(vals), None)
            else:
                self.data[k] = (torch.cat(vals), [len(v) for v in vals])
        self.length = len(targets)

    def _map(self, fn):
        out = object.__new__(PackedTargets)
        out.data = {k: (fn(v), sizes) for k, (v, sizes) in self.data.items()}
        out.length = self.length
        return out

    def pin_memory(self):
        return self._map(lambda v: v.pin_memory())

    def to(self, device):
        return self._map(lambda v: v.to(device, non_blocking=True))

    def select_boxes(self, mask):
        """Keep only the boxes in `mask`, in every key that has one row per box."""
        counts = self.data['labels'][1]
        new_counts = [int(m.sum()) for m in mask.split(counts)]
        out = object.__new__(PackedTargets)
        out.data = {k: (v[mask], new_counts) if sizes == counts else (v, sizes)
                    for k, (v, sizes) in self.data.items()}
        out.length = self.length
        return out

    def num_boxes(self):
        return len(self.data['labels'][0])

    def unpack(self):
        out = [{} for _ in range(self.length)]
        for k, (v, sizes) in self.data.items():
            for o, part in zip(out, v.unbind(0) if sizes is None else v.split(sizes)):
                o[k] = part
        return out

    def __len__(self):
        return self.length

    def __iter__(self):
        return iter(self.unpack())

    def __getitem__(self, i):
        return self.unpack()[i]
