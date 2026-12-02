"""Read-only snapshots of an ICL transformer's fixed context.

ICL inference appends with torch.cat and prunes by indexing, replacing tensors
rather than changing them in place. Retain the tensor storage, but copy the cache
containers on capture and restore so generated entries cannot modify a snapshot.
"""

from dataclasses import dataclass

METADATA = (
    "type_ids_cache",
    "seq_ids_cache",
    "frame_ids_cache",
    "cache_type_ids_cache",
)


@dataclass(frozen=True)
class ICLCacheSnapshot:
    metadata: tuple
    layers: tuple
    cache_name: str
    model_id: int

    @classmethod
    def capture(cls, model, cache_name):
        types = model.cache_type_ids_cache
        if types is not None and (types == 1).any():
            raise ValueError("Fixed context snapshot cannot contain prediction tokens")
        layers = tuple(
            (
                dict(block.attn1.attn_caches[cache_name])
                if cache_name in block.attn1.attn_caches
                else None
            )
            for block in model.blocks
        )
        return cls(
            tuple(getattr(model, name) for name in METADATA),
            layers,
            cache_name,
            id(model),
        )

    @property
    def nbytes(self):
        tensors = [value for value in self.metadata if value is not None]
        tensors += [value for layer in self.layers if layer for value in layer.values()]
        return sum(value.numel() * value.element_size() for value in tensors)

    def restore(self, model):
        if id(model) != self.model_id or len(model.blocks) != len(self.layers):
            raise ValueError("Context cache belongs to a different transformer")
        for name, value in zip(METADATA, self.metadata):
            setattr(model, name, value)
        for block, layer in zip(model.blocks, self.layers):
            if layer is None:
                block.attn1.attn_caches.pop(self.cache_name, None)
            else:
                block.attn1.attn_caches[self.cache_name] = dict(layer)
