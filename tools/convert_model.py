"""Convert the 2023 Keras ResNet50 crack classifier (.h5) to ONNX.

Run once, in an environment built from requirements-convert.txt:

    python tools/convert_model.py path/to/resnet_model1.h5

The exported graph takes the already-preprocessed tensor (see
crackmon/vision/classifier.py) and returns:
    score  (N, 2)     final sigmoid outputs [negative, positive]
    prob   (N, 2)     softmax of the trained head, used as the crack probability
    cam    (N, 7, 7)  class activation map for the positive class
"""
import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
import tf2onnx

ROOT = Path(__file__).resolve().parents[1]


def build_export_model(h5_path: str) -> tf.keras.Model:
    # compile=False: the saved optimizer references a tensorflow_addons metric
    # that is only needed for training.
    src = tf.keras.models.load_model(h5_path, compile=False)
    backbone, head, out = src.layers[0], src.layers[1], src.layers[2]

    features = tf.keras.Model(backbone.input, backbone.get_layer("conv5_block3_out").output)
    inp = tf.keras.Input((224, 224, 3), name="image")
    fmap = features(inp)
    pooled = tf.keras.layers.GlobalAveragePooling2D()(fmap)
    prob = head(pooled)
    score = out(prob)

    kernel, _ = head.get_weights()  # (2048, 2)
    cam_weights = kernel[:, 1] - kernel[:, 0]
    cam = tf.keras.layers.Lambda(
        lambda f: tf.reduce_sum(f * tf.constant(cam_weights), axis=-1), name="cam"
    )(fmap)

    return tf.keras.Model(inp, [score, prob, cam])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("h5")
    ap.add_argument("--out", default=str(ROOT / "models" / "crack_resnet50.onnx"))
    args = ap.parse_args()

    model = build_export_model(args.h5)
    spec = (tf.TensorSpec((None, 224, 224, 3), tf.float32, name="image"),)

    @tf.function(input_signature=spec)
    def serve(image):
        score, prob, cam = model(image, training=False)
        return {"score": score, "prob": prob, "cam": cam}

    tf2onnx.convert.from_function(serve, input_signature=spec, opset=15, output_path=args.out)

    # Parity check: a silent conversion error would corrupt every later result.
    import onnxruntime as ort

    x = np.random.default_rng(0).uniform(-120, 130, (4, 224, 224, 3)).astype(np.float32)
    sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    onnx_prob = sess.run(["prob"], {"image": x})[0]
    tf_prob = model.predict(x, verbose=0)[1]
    diff = float(np.abs(onnx_prob - tf_prob).max())
    if diff > 1e-3:
        raise SystemExit(f"ONNX output differs from Keras by {diff}; do not use this file")
    print(f"wrote {args.out} (max difference from Keras: {diff:.2e})")


if __name__ == "__main__":
    main()
