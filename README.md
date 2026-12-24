# model_script

[0_calculateModelParams](0_calculateModelParams) counts tensor elements in a
PyTorch checkpoint without constructing the model. It prints the total in
millions.

## Run the counter

1. Use a Python environment with PyTorch installed.
2. Open `0_calculateModelParams` and set `PATH` to a trusted checkpoint file.
3. From the repository root, run `python 0_calculateModelParams`. The script
   filename has no `.py` extension.

## Check the input format

The script expects a dictionary with a `params` key that maps names to tensors.
For a small example, run this in Python and set `PATH` to `'example.pt'` in
the script, using the same working directory.

```python
import torch

torch.save({"params": {
    "weight": torch.zeros(3, 4),
    "bias": torch.zeros(3),
}}, "example.pt")
```

The weight contributes 12 elements and the bias contributes 3. The script
prints `1.5e-05` (15 divided by one million).

## Count a checkpoint on CPU without editing the script

If the script raises `KeyError: 'params'` or you are loading a GPU checkpoint
on a CPU machine, try this standalone example with a trusted file. Keep only
the `weights` assignment that matches how the weights were saved.

```python
import torch

checkpoint = torch.load("example.pt", map_location="cpu", weights_only=True)
weights = checkpoint["params"]       # Example above
# weights = checkpoint["state_dict"] # Checkpoint with a state_dict key
# weights = checkpoint               # Plain state dictionary

total = sum(t.numel() for t in weights.values() if torch.is_tensor(t))
print(f"{total:,} elements ({total / 1e6:g} M)")
```

For `example.pt`, the output is `15 elements (1.5e-05 M)`. For a checkpoint
that also contains optimizer state or training metadata, select the model
weights first. The snippet counts only tensors directly in the chosen mapping.

Every tensor in the selected mapping contributes to the total, including
any saved buffers. The result can therefore differ from the number of
trainable parameters.
