# CIFAR-10 classification with a convolutional neural network

A convolutional neural network that classifies CIFAR-10 images, written in Python 2 with Theano and Lasagne.
It reaches a **13.98% test error rate** (86.02% accuracy) by combining dropout, L2 weight decay and on-the-fly image augmentation.

> **Note:** Written by hand (without AI) in January–February 2016 as the final project for the Neural Networks course at the Institute of Computer Science, University of Wrocław.
> In December 2026 it was tidied up for presentation with the help of AI. Only the documentation and tooling changed; the code is as it was.
> See [Project history](#project-history).

![Training and validation error rate of the final network](docs/images/training-curve.png)

*Batch training error (blue) and validation error (red) over training iterations of the final network, as saved in `project.ipynb` (also Figure 6 of the report).*

## About

This was the final project of the Neural Networks course (winter semester 2015/16) at the Institute of Computer Science, University of Wrocław (II UWr), done alone.
The task is to classify the 32×32 colour images of [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) into 10 classes.
The 50,000 training images are split into 40,000 for training and 10,000 for validation (early stopping); the 10,000 test images are used only for the final score.

The work went through two implementations:

1. **From scratch in Theano** (`project_old.ipynb`): own convolution, max-pooling, affine, ReLU and dropout layers, and SGD with momentum written by hand. With random image shifts it reached 18.14% test error.
2. **Rewritten with Lasagne** (`project.ipynb`): the same kind of network built from Lasagne layers, which trained faster and made it practical to train with dropout for thousands of epochs. Adding dropout, a horizontal flip and a tuned weight decay brought the test error down to 13.98%.

The data loading with Fuel and the structure of the training loop follow the course's lecture notebooks and assignments by Jan Chorowski.
Progress was written up as it happened in the [project wiki](https://github.com/gjurdzinski/nn_cifar10/wiki), and the full write-up is in the [final report](docs/final_report.pdf) (7 pages, 19 February 2016).

Parts worth a look:

- **Data augmentation** (`Shift`, `HorizontalFlip`): every training batch gets one randomly chosen transformation, either a random shift by up to ±4 pixels in each direction or a horizontal flip.
- **Dropout placement:** p = 0.2 after each pooling layer and p = 0.5 after each hidden dense layer.
- **Early stopping with a growing budget:** each time the validation error improves at epoch *e*, the number of epochs to run becomes max(current, 2*e* + 1). The best parameters are snapshotted and restored at the end.
- **Feature-map visualisation:** the notebooks plot the outputs of the convolution and pooling layers for a sample image.

## Model and training

```
Input 3×32×32, pixels scaled to [-1, 1]
Conv 5×5, 50 filters, ReLU   → max-pool 2×2 → dropout 0.2
Conv 5×5, 100 filters, ReLU  → max-pool 2×2 → dropout 0.2
Dense 500, ReLU → dropout 0.5
Dense 500, ReLU → dropout 0.5
Dense 100, ReLU → dropout 0.5
Dense 10, softmax
```

- Loss: categorical cross-entropy plus L2 weight decay (1e-3 × the sum of squared weights)
- Optimiser: SGD with Nesterov momentum 0.9, mini-batches of 25 images
- Learning rate: 0.01 × K / max(K, i), with K = 10,000 and i the batch number

## Results

Best test error rates reported in the [final report](docs/final_report.pdf):

| Network | Test error rate |
| --- | --- |
| CNN without weight decay | over 25% |
| CNN | 24.59% |
| CNN + dropout | 19.38% |
| CNN + image transformations | 18.61% |
| CNN + dropout + image transformations | **13.98%** |

Weight decay sweep for the final network (with dropout and image transformations):

| Weight decay constant | 0 | 1e-5 | 1e-4 | 1e-3 | 5e-3 |
| --- | --- | --- | --- | --- | --- |
| Test error rate | 16.97% | 17.62% | 15.96% | **13.98%** | 18.21% |

The `test_predictions` file was produced later by a retrained network, which reached 14.04% (see [Known issues](#known-issues-and-limitations)).

## Tech stack

As used in 2016:

- Python 2.7 in IPython notebooks
- [Theano](https://github.com/Theano/Theano) (development version) and [Lasagne](https://github.com/Lasagne/Lasagne) (development version)
- [Fuel](https://github.com/mila-iqia/fuel) for loading CIFAR-10 and iterating over batches
- NumPy and Matplotlib
- `common.plotting.plot_mat`, a helper from the course's [assignment repository](https://github.com/janchorowski/nn_assignments)
- NVIDIA GTX 780 GPUs (CUDA) in the institute's labs for training
- LaTeX for the report

Added in 2026 to run it today: a Docker image with Python 2.7.18, Theano 0.8.2 (set to `floatX=float32`, as on the original GPU setup), Lasagne at its master commit of 17 February 2016, Fuel 0.1.1 and Jupyter Notebook 5.7, plus a Makefile.

## Project structure

```
.
├── project.ipynb                    # final network (Lasagne): training, test error, feature-map plots
├── project_old.ipynb                # earlier from-scratch Theano implementation (18.14% test error)
├── for_test_predictions_file.ipynb  # retraining run that wrote test_predictions
├── test_predictions                 # predicted and true class of each of the 10,000 test images
├── docs/
│   ├── final_report.pdf             # project report (February 2016)
│   └── images/training-curve.png    # figure from project.ipynb, used above
├── Dockerfile                       # Python 2.7 environment (added in 2026)
├── requirements.txt                 # pinned Python dependencies (added in 2026)
├── Makefile                         # build, data, run, score and clean targets (added in 2026)
└── LICENSE
```

`test_predictions` has one line per test image, in test-set order: `<predicted class> <true class>`.
Classes are numbered 0–9 in CIFAR-10 order: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.

## Getting started

### Prerequisites

- [Docker](https://docs.docker.com/get-docker/) on an x86-64 machine. The image is built for `linux/amd64`; on Apple Silicon Docker Desktop runs it under emulation, where the notebooks hang in the browser (see [Known issues](#known-issues-and-limitations)).
- `make`
- About 2 GB of disk space for the image, plus 360 MB while `make data` runs (the 170 MB download is deleted after conversion, leaving a 184 MB file)

No GPU is needed to run the notebooks, but the image runs Theano on the CPU, so full training is impractical (see [Known issues](#known-issues-and-limitations)).

### Setup and running

```bash
make build   # build the Docker image
make data    # download CIFAR-10 into data/ and convert it to Fuel's HDF5 format
make run     # start Jupyter Notebook
```

`make run` prints a link like `http://(<container id> or 127.0.0.1):8888/?token=...`; open the `http://127.0.0.1:8888/?token=...` form of it in a browser to use the notebooks.
If port 8888 is taken, use `make run PORT=8889` and change the port in the link to match.
Stop the server by pressing Ctrl+C twice.
`make help` lists all targets, and `make clean` removes `data/` and `.cache/`.
The image itself can be removed with `docker rmi nn-cifar10`.

The same steps without `make`:

```bash
docker build --platform linux/amd64 -t nn-cifar10 .
mkdir -p data .cache/home
docker run --rm -it --platform linux/amd64 --user "$(id -u):$(id -g)" -e HOME=/work/.cache/home -v "$PWD":/work nn-cifar10 sh -c 'fuel-download cifar10 -d data && fuel-convert cifar10 -d data -o data && fuel-download cifar10 -d data --clear'
docker run --rm -it --platform linux/amd64 --user "$(id -u):$(id -g)" -e HOME=/work/.cache/home -v "$PWD":/work -p 127.0.0.1:8888:8888 nn-cifar10
```

**What was tested (December 2026, Apple Silicon Mac, Docker Desktop with amd64 emulation):**
- The image builds, `make data` downloads and converts the dataset, and `make run` starts Jupyter and serves the notebooks.
- Every code cell of the three notebooks ran unmodified in the image's IPython, outside Jupyter. The training cells ran on 500-image subsets and were stopped early.
- Running the notebooks from the browser hangs on that machine (see [Known issues](#known-issues-and-limitations)).
- Nothing was tested on an x86-64 machine.

The container runs as your user with the repository mounted at `/work`, so keep in mind:

- Jupyter saves notebooks in place, and running cells replaces the outputs from 2016. `git restore '*.ipynb'` brings them back.
- The training cells save parameter checkpoints (`*.pkl`, ignored by git) in the repository root, and the prediction cell of `for_test_predictions_file.ipynb` overwrites `test_predictions`.

## Usage

Check the committed predictions without Docker:

```console
$ make score
1404 of 10000 test images misclassified: 14.04% error rate
```

In Jupyter:

- **`project.ipynb`**: run the cells in order. The training cell runs until early stopping; to stop it sooner, use *Kernel → Interrupt*. The cell catches the interrupt, restores the best parameters, prints the test error and plots the error curves, which is how the original runs were ended. The next cell reloads the best parameters from `LasagneTest.pkl`, and the remaining cells plot the feature maps and the image transformations.
- **`for_test_predictions_file.ipynb`**: resumes training from the `LasagneTest*.pkl` checkpoints that `project.ipynb` writes, then writes `test_predictions`.
- **`project_old.ipynb`**: the from-scratch Theano version, run the same way. It saves its checkpoints as `Conv2*.pkl`.

## Known issues and limitations

- **Old stack:** the code is Python 2 only (`print` statements, `xrange`) and depends on discontinued libraries (Theano, Fuel and a development snapshot of Lasagne). It runs today only through the pinned Docker environment.
- **Notebooks hang in the browser on Apple Silicon Macs:** Docker Desktop runs the amd64 image under Rosetta emulation, and there any process started from a Jupyter kernel hangs (`fork()` never returns). Theano starts `g++` as soon as it's imported, so the first cell of each notebook never finishes. The same cells run fine in a plain Python process in the container. Turning off *Use Rosetta for x86_64/amd64 emulation on Apple Silicon* in Docker Desktop's settings switches to QEMU emulation, which might avoid the problem; this is untested. A native arm64 image isn't provided because these 2016 library versions have no Python 2.7 builds for arm64 and don't compile there without patches.
- **No trained weights:** the parameter files were overwritten in 2016, so the results can only be reproduced by training again. The final run took about 23 hours on a GTX 780 GPU and was stopped after 2,719 epochs. The Docker image runs Theano 0.8.2 on the CPU instead: on an Apple Silicon Mac (amd64 emulation) one epoch over the 40,000 training images takes about 25 minutes, against about 30 seconds on the GPU in 2016. A rerun will also not give exactly the same numbers.
- **`test_predictions` comes from a retrained network:** the prediction file was forgotten at first, and the original parameters had already been overwritten, so the network was trained again. It reached 14.04% test error instead of 13.98%; the report was not changed.
- **`for_test_predictions_file.ipynb` can't run top to bottom on a fresh clone:** it resumes from `LasagneTest*.pkl` checkpoints, which have to be created by the training cell of `project.ipynb` first.
- **Error rate printed as a fraction:** the Lasagne notebooks print `Test error rate: 0.139800%`, which means 13.98%.
- **`Shift.name()` is broken:** it uses `self.shift.size` instead of `self.shift_size` and would raise `AttributeError`, but nothing calls it.
- **Dropout is off in `project_old.ipynb`:** its dropout layers are defined, but training calls `train_step(..., 0)  # DROPOUT OFF`, so they are never active there.
- **Notebook outputs come from several sessions:** for example, in `project.ipynb` the training output ends with the parameters from epoch 2625, while the next cell reloads a checkpoint labelled as epoch 1211. Both report 13.98%.

## Authors

Grzegorz Jurdziński ([@gjurdzinski](https://github.com/gjurdzinski)), sole author.

## Acknowledgements and third-party code

- The data pipeline and the structure of the training loop follow the Neural Networks course materials by Jan Chorowski ([janchorowski/nn_assignments](https://github.com/janchorowski/nn_assignments)), and the `common.plotting` helper comes from there. The helper isn't part of this repository: the Docker build downloads it from that repository.
- `project_old.ipynb` contains three weight initialisation classes (`Constant`, `IsotropicGaussian` and `Uniform`) taken from [Blocks](https://github.com/mila-iqia/blocks), which is under the MIT License:

  <details>
  <summary>Blocks license notice</summary>

  ```
  The MIT License (MIT)

  Copyright (c) 2014 Université de Montréal

  Permission is hereby granted, free of charge, to any person obtaining a copy
  of this software and associated documentation files (the "Software"), to deal
  in the Software without restriction, including without limitation the rights
  to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
  copies of the Software, and to permit persons to whom the Software is
  furnished to do so, subject to the following conditions:

  The above copyright notice and this permission notice shall be included in all
  copies or substantial portions of the Software.

  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
  IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
  FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
  AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
  LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
  OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
  SOFTWARE.
  ```

  </details>

- CIFAR-10 is by Alex Krizhevsky, Vinod Nair and Geoffrey Hinton ([Learning Multiple Layers of Features from Tiny Images](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf), 2009). The sample image grid in the report is taken from the dataset's web page.

## License

MIT License, see [LICENSE](LICENSE).
The third-party parts listed above keep their own terms.

## Project history

- **January–February 2016:** developed alone as the final project for the Neural Networks course (winter semester 2015/16) at the Institute of Computer Science, University of Wrocław. The code was written by hand, without AI tools. Progress was logged in the [wiki](https://github.com/gjurdzinski/nn_cifar10/wiki), and the report is dated 19 February 2016.
- **December 2026:** the repository was cleaned up for presentation with the help of AI (Claude Code). The source code was not modified. Changes made:
  - Rewrote the README: description, model, results, setup and usage instructions, known issues and credits
  - Added a Dockerfile, a pinned `requirements.txt` and a `.dockerignore` for a Python 2.7 environment (Theano 0.8.2, Lasagne from February 2016, Fuel 0.1.1, Jupyter Notebook 5.7)
  - Added a Makefile with `build`, `data`, `run`, `score` and `clean` targets
  - Added the MIT license
  - Added a `.gitignore`
  - Moved the project report into `docs/`
  - Saved the training-curve figure from `project.ipynb` as `docs/images/training-curve.png`
