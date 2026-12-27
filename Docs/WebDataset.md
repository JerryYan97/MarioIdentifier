# WebDataset export

Keep the raw images and `data\manifest.json` as the source of truth. Generate or
update the manifest as described in [DatasetManifest.md](DatasetManifest.md)
before exporting. The exporter keeps every manifest label and split, and does
not modify the raw data or the manifest.

Install Pillow and Hugging Face Datasets in the Python environment you use for
the export and loading:

```powershell
python -m pip install Pillow datasets
```

From the project root:

```powershell
python .\Tools\ExportWebDataset.py
```

On Windows, `.\GenerateWebDataset.bat` runs the same exporter. It also accepts
the options below, for example `.\GenerateWebDataset.bat --output data\export2`.

This writes `data\webdataset\train-00000.tar`, `validation-00000.tar`, and
`test-00000.tar` as needed, with at most 1,000 images per shard. Empty splits
produce no shards. Each sample has an RGB PNG image, a binary `.cls` label,
and a `.json` file containing its original manifest path. Images are decoded
and re-encoded as PNG for a consistent schema across JPEG, PNG, AVIF, and other
source formats; this can take substantial time and disk space. Transparency is
discarded and only the first frame of an animated image is used.

The output directory must not already exist. For a new export, select another
path with `--output PATH` and replace the old export only after verifying the
new one. Use `--data-dir PATH` to select another raw data directory,
`--shard-size N` to change the number of images per shard, and `--seed N` to
change the deterministic shuffle within each split. The default output remains
`data\webdataset` even when `--data-dir` is supplied.
The exporter processes separate shards in parallel using up to four worker
processes by default (or fewer if there are fewer CPUs or shards). Use
`--workers N` to adjust this, or `--workers 1` for sequential processing.
Smaller shards allow more parallelism, but generate more files. Completion
messages show elapsed wall time, including validation and disk I/O; actual
speed depends on image sizes and storage performance.

## Predecoded training cache

To avoid decoding and resizing images every epoch, generate a separate cache
from the raw images and manifest:

```powershell
python .\Tools\PrepareTrainingDataset.py
python .\MarioCTraining.py --data-dir .\data\webdataset-predecoded
```

The cache retains the manifest's splits, labels, and original paths. Each TAR
sample stores a `.pixels` field containing uncompressed 224-by-224 RGB uint8
pixels in row-major, interleaved channel order, plus the same `.cls` and
`.json` fields as the PNG export. Resize uses bilinear interpolation, matching
the current training transform; conversion to tensors and normalization
remain in the training pipeline. The loader detects either format.

The default cache directory is `data\webdataset-predecoded` and must not
already exist. `--data-dir`, `--output`, `--shard-size`, `--seed`, and
`--workers` have the same meanings as for the PNG exporter. The exporter stages the cache in a
temporary directory and publishes it only after successful completion. It
needs about 150,528 bytes per image, plus TAR and filesystem overhead, and
the source images and manifest remain unchanged.

Keep the cache fixed during a training run, including resumes. To update the
dataset, generate a new cache directory and use it for a new run; an existing
run resumes with its saved dataset path and cannot switch formats. A cache
reflects the raw files at generation time, so regenerate it after changing
source images, labels, or split assignments. Offline preprocessing may reduce
CPU work but can increase disk I/O; compare epoch times to measure the benefit.

Upload the resulting TAR files, not the raw `data` directory, to a Hugging Face
dataset repository. Check source licensing and permissions before sharing.
The predecoded cache is intended for this project's loader rather than as a
portable replacement for the PNG dataset.

## Local loading

`load_local_dataset` returns a streaming Hugging Face `IterableDataset`; it
does not download anything. It accepts both the PNG export and the predecoded
training cache. Samples contain `image` (a PIL RGB image unless a
transform is supplied), integer `label`, `json` (original path), and
WebDataset metadata. Pass a transform that returns tensors before using a
PyTorch `DataLoader`:

```python
from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import transforms
from WebDatasetLoader import load_local_dataset

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])
train = load_local_dataset(
    Path("data/webdataset"), "train", transform=transform, shuffle_buffer=1000
)
loader = DataLoader(train, batch_size=32, num_workers=0)
```

Install PyTorch and torchvision separately for this example. Set
`shuffle_buffer` only when shuffling is wanted; validation and test should
normally use the default of zero. For different training shuffle orders across
epochs, call `train.set_epoch(epoch)` before iterating. Splits without shards
raise an error rather than returning an empty dataset.

For the training script, checkpoints, and versioned runs, see
[Training MarioC](Training.md).
