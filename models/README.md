# Model weights

`crack_resnet50.onnx` (about 94 MB) is not stored in git.

It was converted from the original Keras file `resnet_model1.h5`
(94,740,536 bytes, MD5 `3e87fc9d68dc249c27defc77a2bdecf8`), kept in the old
`crack_detection` application folder and in the project's Google Drive backup.

Convert it once (TensorFlow is needed only for this step):

```powershell
uv venv .venv-convert --python 3.11
uv pip install --python .venv-convert\Scripts\python.exe -r requirements-convert.txt
.venv-convert\Scripts\python.exe tools\convert_model.py path\to\resnet_model1.h5
```

The script writes `models/crack_resnet50.onnx` and checks that its output
matches the Keras model.

## What the model is

ResNet50 (ImageNet weights, frozen), global average pooling, then two dense
layers. It classifies a patch as cracked or not cracked. Inputs must be
preprocessed exactly as in training (resize to 224, bilateral filter,
grayscale, ResNet50 preprocessing); `crackmon/vision/classifier.py` does this.

It was trained on 3,600 augmented close-up images and scored F1 = 1.0 on a
200-image test set. That set is easy and small: do not read the score as
accuracy on lab or field footage.

## A later model

The Drive backup also holds a retrained file from 2 May 2023
(`new resnet/resnet_model1.h5`). It has not been tried here. Convert it with the
same command, using `--out` to keep both, and select it with the
`CRACKMON_MODEL` environment variable.
