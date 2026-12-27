# Dataset manifest

Run from the project root:

```powershell
python .\Tools\GenerateManifest.py
```

The script writes `data\manifest.json` as a dictionary with `train`,
`validation`, and `test` keys. Each key contains a list of records with paths
relative to `data` and binary labels (`1` for Mario and `0` for not Mario):

```json
{
  "train": [{"path": "MarioImagesRaw\\example.png", "label": 1}],
  "validation": [],
  "test": []
}
```

The script reads images recursively from `MarioImagesRaw`,
`OtherNintendoImagesRaw`, and `ImageNetNotMario`. Supported extensions are
AVIF, BMP, GIF, JPEG, PNG, and WebP; your training image loader must also
support the formats you use.

To include a specific number of ImageNet images while keeping all Mario and
other Nintendo images, use:

```powershell
python .\Tools\GenerateManifest.py --imagenet-count 100
```

The default includes all ImageNet images; zero excludes them. The requested
count cannot exceed the number available. ImageNet images are selected using
the seed (default 42), so selection is repeatable for the same files and seed.
Changing the count or seed can exclude previously recorded ImageNet images
without requiring `--allow-removed`; retained images keep their split assignments.

The initial split targets 70%/15%/15% per source using seed 42. Rerunning the
script preserves existing assignments and assigns only new images. Exact
byte-for-byte duplicates stay in the same split, so actual proportions can
differ from the targets. If duplicate files have conflicting labels or
existing split assignments, the script stops for you to resolve the conflict.
Existing list-format manifests are converted automatically without changing
their assignments.
It does not detect visually similar images, crops, or re-encoded duplicates:
review these and keep related images in the same split, including when adding
new data. Confirm all labels, especially negatives, before training.

If images are removed or renamed, the script stops rather than silently
discarding their records. After checking, rerun with `--allow-removed` to remove
those records; renamed files are treated as new images, so manually preserve
their previous assignments if necessary. Keep a backup of the manifest: deleting
it and starting over can change the split. Data (including the manifest) is
gitignored.

For another dataset location, use `--data-dir PATH`; the manifest is written
there by default. Use `--output PATH` to select another manifest location.

To package the existing splits for Hugging Face without moving the raw images,
see [WebDataset export](WebDataset.md).
