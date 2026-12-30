# Mario Identifier

Mario Identifier is an image-classification experiment that determines whether
an image contains Mario. It includes the PyTorch model, dataset and training
pipeline, command-line inference, and a web application that can run inference
through a relay and a local model worker.

The result is exposed as a Mario/not-Mario verdict with a confidence score.
The web interface also reports whether the relay and model host are available.

**Try it live:** https://marioc-relay-c32tg.ondigitalocean.app/

![Mario prediction in the browser](imgs/FrontExample.PNG)

## Features

- Binary image classification with a VGG-style PyTorch network
- End-to-end dataset manifest, WebDataset export, and training pipeline
- CPU and CUDA inference
- Command-line predictions with configurable model weights
- Static browser interface with image resizing and upload validation
- Go relay server and authenticated Python model worker
- Checkpointed training with validation metrics and test-split evaluation

## How the web app works

```text
Browser
  |  HTTP upload/status
  v
Go relay server
  |  Authenticated WebSocket
  v
Python model worker
  |  MarioC inference
  v
Mario / Not Mario + probability
```

The front end is a static HTML, CSS, and JavaScript application. The Go relay
serves the page and API, while the Python worker keeps the model loaded and
connects outward to the relay. This setup allows the model computer to provide
inference without exposing an inbound public port.

## Download the model and datasets

The trained model and prepared datasets are hosted on Hugging Face:

- [MarioC model weights](https://huggingface.co/JerryJiaruiYan/mario-identifier)
- [Mario Identifier datasets](https://huggingface.co/datasets/JerryJiaruiYan/MarioIdentifierDS)

Run the commands below in PowerShell from the project root. Install the
Hugging Face CLI in your Python environment:

```powershell
python -m pip install -U huggingface_hub
```

### Model weights

Download the trained weights for CLI inference, the web worker, or evaluation:

```powershell
hf download JerryJiaruiYan/mario-identifier marioc_current.pth --local-dir .\models
```

This places the file at `models\marioc_current.pth`, the default location used
by inference and the worker. The model download is about 558 MB. The dataset is
not needed for classifying individual images.

### Prepared datasets

For training or evaluation, download either or both dataset formats:

```powershell
# Standard PNG WebDataset, used by default for training and evaluation
hf download JerryJiaruiYan/MarioIdentifierDS --repo-type dataset --include "webdataset/*.tar" --local-dir .\data

# Optional predecoded dataset for training or evaluation
hf download JerryJiaruiYan/MarioIdentifierDS --repo-type dataset --include "webdataset-predecoded/*.tar" --local-dir .\data
```

The commands preserve the paths in the dataset repository:

```text
data\
  webdataset\              train-*.tar, validation-*.tar, test-*.tar
  webdataset-predecoded\   train-*.tar, validation-*.tar, test-*.tar
models\
  marioc_current.pth
```

The predecoded format avoids image decoding and resizing during training but
can have different storage and I/O requirements. Pass
`--data-dir .\data\webdataset-predecoded` to training or evaluation to use it.
These prepared shards do not require the raw images or manifest. Consult the
dataset card for source licensing and permissions before use or redistribution.

The data and model directories are ignored by Git. Downloading into existing
directories may update matching files; back up local weights or datasets you
want to keep. Avoid changing dataset files during a training run, including
when resuming.

## Run CLI inference

Download the model weights as described above, install PyTorch, torchvision,
and Pillow for your platform, then run the script from the project root:

```powershell
python -m pip install torch torchvision Pillow
python .\MarioIdentifierInfer.py .\path\to\image.jpg
```

Example output:

```text
Mario
Mario probability: 0.9100
```

The default weights are `models\marioc_current.pth`. A different state
dictionary can be supplied with `--weights`, and inference can explicitly use
CPU or CUDA:

```powershell
python .\MarioIdentifierInfer.py .\path\to\image.jpg --weights .\models\marioc_current.pth --device cuda
python .\MarioIdentifierInfer.py .\path\to\image.jpg --device cpu
```

## Run the web application locally

Three processes are needed: the relay, the Python model worker, and the browser
connecting to the relay. Download the model weights first, and install PyTorch,
torchvision, and Pillow as in the CLI section.

### 1. Start the relay

From `WebService\RelayServer`, generate a secret and start the Go service:

```powershell
$bytes = [byte[]]::new(32)
[System.Security.Cryptography.RandomNumberGenerator]::Fill($bytes)
$env:MARIO_WORKER_TOKEN = [Convert]::ToBase64String($bytes)
cd .\WebService\RelayServer
go run .
```

Open `http://127.0.0.1:8080`. The relay serves the front end and API on port
8080 by default.

### 2. Start the model worker

In another terminal, set the same token and start the worker from the project
root:

```powershell
$env:MARIO_WORKER_TOKEN = "<same secret as the relay>"
python -m pip install -r WebService\LocalServer\requirements.txt
python WebService\LocalServer\worker.py
```

The worker loads `models\marioc_current.pth` by default. Use `--weights`,
`--device`, or `--relay` to select different weights, CPU/CUDA, or a remote
relay.

### 3. Test the interface

Upload a JPEG, PNG, or WebP image in the browser. The client limits and
preprocesses the image before sending it to the relay. The page displays the
worker status and the predicted label and Mario probability.

## Dataset preparation

To use the published shards, follow [Download the model and datasets](#download-the-model-and-datasets).
To build a dataset from your own source images instead, keep the images under
`data`; `data\manifest.json` is the dataset record. The source directories are:

- `data\MarioImagesRaw`
- `data\OtherNintendoImagesRaw`
- `data\ImageNetNotMario`

Generate or update the manifest from the project root:

```powershell
python .\Tools\GenerateManifest.py
```

The manifest builder preserves existing train, validation, and test assignments
for known files and assigns only new images to splits. Review labels and
similar/near-duplicate images before training.

Package the manifest into train, validation, and test WebDataset shards:

```powershell
python -m pip install Pillow datasets
python .\Tools\ExportWebDataset.py
```

`GenerateDataset.bat` generates the manifest and both the standard PNG
WebDataset export and a predecoded training cache.

See [Dataset manifest documentation](Docs/DatasetManifest.md),
[WebDataset documentation](Docs/WebDataset.md), and
[Hugging Face dataset format](Docs/HuggingFaceDatasetREADME.md) for details.

## Train and evaluate

Install the training dependencies and download the model and a dataset as
described above. To start a new training run from the published MarioC weights:

```powershell
python -m pip install torch torchvision Pillow datasets
python .\MarioCTraining.py --initial-weights .\models\marioc_current.pth --epochs 10 --batch-size 4
python .\MarioCEvaluation.py --weights .\models\marioc_current.pth --split test
```

These commands use `data\webdataset` by default. To use the predecoded dataset
instead, add `--data-dir .\data\webdataset-predecoded`. The training command
starts a new run; it does not resume a previous optimizer checkpoint.

Alternatively, to initialize a new MarioC model from pretrained VGG19 weights
instead of the published MarioC weights:

```powershell
python .\Tools\VGGModelSave.py
python .\Tools\InitMarioC.py
python .\MarioCTraining.py --epochs 10 --batch-size 4
```

Training uses CUDA when available and otherwise CPU. It produces resumable
versioned runs under `models\runs`, with `latest.pth` and the lowest-validation-loss
`best.pth` checkpoint.

For training options, resume behavior, checkpoint format, and evaluation, see
[Training documentation](Docs/Training.md).

## Project layout

```text
MarioC.py                   VGG-style model and weight helpers
MarioCTraining.py           Training and checkpointing
MarioCEvaluation.py         Test/validation/training split evaluation
MarioIdentifierInfer.py     Standalone image inference
WebDatasetLoader.py         Streaming WebDataset loader
Tools/                      Manifest, export, cache, and weight utilities
Tests/                      Python and integration tests
Docs/                       Dataset, training, and web documentation
WebService/
  FrontEnd/                 Static browser application
  RelayServer/              Go relay and HTTP API
  LocalServer/              Python model worker
imgs/                       Example browser screenshots
```

## Tests

Run the focused Python and worker tests from the project root:

```powershell
python -m unittest Tests.TestLocalServer Tests.TestMarioIdentifierInfer
python -m unittest discover -s Tests
```

Run the Go relay tests from `WebService\RelayServer`:

```powershell
cd .\WebService\RelayServer
go test ./...
```

