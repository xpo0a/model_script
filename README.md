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

If you get `KeyError: 'params'`, check the checkpoint layout. For a plain
state dictionary, iterate over `model.values()` and sum each tensor's
`numel()`. For a checkpoint nested under `state_dict`, use that key in
both places where the script accesses `params`.

Every tensor in the selected mapping contributes to the total, including
any saved buffers. The result can therefore differ from the number of
trainable parameters.
