# Training MarioC

First prepare the WebDataset train and validation shards as described in
[WebDataset.md](WebDataset.md), and create `models\marioc_initial.pth` with
`python .\Tools\InitMarioC.py`. The training environment needs PyTorch,
torchvision, Pillow and Hugging Face Datasets.
Optionally, prepare the predecoded cache described there and pass its directory
with `--data-dir` to a new run.

From the project root:

```powershell
python .\MarioCTraining.py --epochs 10 --batch-size 4
python .\MarioCTraining.py --help
```

By default this loads the initial weights, freezes everything except the final
classifier layer, and trains with Adam and binary cross-entropy with logits.
It uses CUDA when available, otherwise CPU. Each new run gets the next
available directory under `models\runs`, such as `v001`. Use `--runs-dir`,
`--data-dir`, `--initial-weights`, `--device`, `--learning-rate`,
`--shuffle-buffer`, `--seed`, and `--save-every-epochs` to change the defaults.
Keep the dataset and its split assignments fixed throughout a run.

The training and validation loaders default to half the logical CPU count
(at least one worker). Use `--num-workers 4` to set the worker count, or
`--num-workers 0` to load in the main process. Streaming datasets can use at
most one worker per shard, so additional workers may remain idle. More workers
also use more memory and can be slower, particularly on Windows; compare epoch
times for your machine.

Each run contains:

- `latest.pth`: model and optimizer state, configuration, progress, random
  state, and per-epoch training and validation metrics.
- `best.pth`: the plain model state dictionary with the lowest validation loss
  among checkpoint epochs and the final epoch; it can be loaded using
  `MarioC.LoadMarioC`. Validation results from other epochs are not considered.

The script prints loss, accuracy, precision and recall after each epoch.
Precision and recall are zero when their denominator is zero. Reserve the test
split for a separate final evaluation; training does not read it.

Press Ctrl+C during training to request a checkpoint and stop at the next safe
batch boundary. A checkpoint is also saved every five completed epochs by
default and at the final epoch. Use `--save-every-epochs N` on a new run to
change the interval. Best-model selection happens only at these scheduled
checkpoints and the final epoch; a Ctrl+C checkpoint does not select a new best
model. Consequently, `best.pth` may not exist yet if training is interrupted
before the first scheduled checkpoint. If a run crashes before its first
scheduled checkpoint or a Ctrl+C save, it has no `latest.pth` to resume from.
A forced termination, crash or power failure cannot be handled; up to five
epochs of progress may be lost with the default interval. Resume from the most
recent checkpoint instead. Resume the same
version and configuration with:

```powershell
python .\MarioCTraining.py --resume .\models\runs\v001
```

Resuming a partially completed epoch replays the input stream up to the saved
batch, which can take time. The saved PyTorch random state preserves model
randomness; reproducibility also depends on using the same software and
hardware. The script checks shard names, sizes and modification times before
resuming, but these checks are not a content integrity guarantee. During
validation an interrupt saves training progress and validation is repeated on
resume. A completed run does not start another epoch when resumed; start a new
version with `--initial-weights` pointing to its `best.pth` to train further.
Checkpoints should only be loaded from trusted sources.
The loader worker count is saved with each new run and cannot be changed on
resume. Older checkpoints without this setting resume with zero workers, as
before, so that their batch order is not changed.
Older checkpoints with the former batch-based `--save-every` setting switch to
five-epoch checkpoints when resumed. Previously saved `best.pth` remains eligible
as the best model. The old batch-based option is no longer supported.

## Evaluate MarioC

Run final evaluation on the reserved test split with the default
`models\marioc_current.pth` weights:

```powershell
python .\MarioCEvaluation.py
python .\MarioCEvaluation.py .\models\runs\v001\best.pth
python .\MarioCEvaluation.py --weights .\models\marioc_current.pth --data-dir .\data\webdataset
```

The evaluator prints loss, accuracy, precision and recall, followed by
relative manifest paths for false negatives and false positives. Use
`--split validation` or `--split train` for a diagnostic run; `test` is the
default.
