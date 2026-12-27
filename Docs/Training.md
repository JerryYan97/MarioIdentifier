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
`--shuffle-buffer`, `--seed`, and `--save-every` to change the defaults.
Keep the dataset and its split assignments fixed throughout a run.

The training and validation loaders default to half the logical CPU count
(at least one worker). Use `--num-workers 4` to set the worker count, or
`--num-workers 0` to load in the main process. Streaming datasets can use at
most one worker per shard, so additional workers may remain idle. More workers
also use more memory and can be slower, particularly on Windows; compare epoch
times for your machine.

To see where training time is spent, add `--profile`:

```powershell
python .\MarioCTraining.py --num-workers 4 --profile
python .\MarioCTraining.py --resume .\models\runs\v001 --profile
```

The script prints cumulative wall-clock timings after the first training batch,
after every 100 batches processed in this invocation, after each epoch, and
when training stops. The first report includes startup and worker warmup. It
separates data wait, device transfer, forward/loss, backward, optimizer,
checkpoint saving, and other
stages. Validation combines its loading and computation. Resume replay is
reported separately, and total time covers the training function, not initial
model loading. Other work and timing overhead appear as an unmeasured remainder.
On CUDA, profiling synchronizes the GPU around measured GPU stages; this makes
their timings meaningful but can slow training and change overlap. Use an
unprofiled run to measure normal throughput. Profiling is off by default and
can be enabled on resume without changing the saved run configuration.

Each run contains:

- `latest.pth`: model and optimizer state, configuration, progress, random
  state, and per-epoch training and validation metrics.
- `best.pth`: the plain model state dictionary with the lowest validation loss;
  it can be loaded using `MarioC.LoadMarioC`.

The script prints loss, accuracy, precision and recall after each epoch.
Precision and recall are zero when their denominator is zero. Reserve the test
split for a separate final evaluation; training does not read it.

Press Ctrl+C during training to request a checkpoint and stop at the next safe
batch boundary. A checkpoint is also saved every 100 batches by default and
after every epoch. A forced termination, crash or power failure cannot be
handled; resume from the most recent checkpoint instead. Resume the same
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
