---
configs:
- config_name: default
  data_files:
  - split: train
    path: "webdataset/train-*.tar"
  - split: validation
    path: "webdataset/validation-*.tar"
  - split: test
    path: "webdataset/test-*.tar"
---

# Mario Identifier dataset

Images for binary Mario identification, packaged as WebDataset TAR shards.
Each sample contains an RGB PNG image, a `.cls` label (`1` for Mario and `0`
for not Mario), and a `.json` file with the original relative image path.

The shards preserve the training, validation, and test assignments from the
source manifest. The PNG images are converted from the original files and are
not exact backups: transparency and additional animation frames are discarded.

The source images include ImageNet and other images. Check the applicable
source licenses and permissions before using or redistributing this dataset.
