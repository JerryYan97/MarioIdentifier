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

Upload the resulting TAR files, not the raw `data` directory, to a Hugging Face
dataset repository. Check source licensing and permissions before sharing.

## Local loading

`load_local_dataset` returns a streaming Hugging Face `IterableDataset`; it
does not download anything. Samples contain `image` (a PIL RGB image unless a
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
