"""Class-specific activation maps using the signed pre-sigmoid score."""
import cv2
import numpy as np
import tensorflow as tf

from config import DECISION_THRESHOLD


def explain_image(model, inputs, bounds, original_shape):
    probe = tf.keras.Model(model.inputs, [model.get_layer(name).output for name in
                                           ("conv_128", "crack_logit", "crack_probability")])
    tf_inputs = tf.convert_to_tensor(inputs)
    with tf.GradientTape() as tape:
        tape.watch(tf_inputs)
        features, logit, prediction = probe([tf_inputs], training=False)
        probability = float(prediction.numpy()[0, 0])
        score = logit[0, 0] if probability >= DECISION_THRESHOLD else -logit[0, 0]
    gradients = tape.gradient(score, features)
    weights = tf.reduce_mean(gradients, axis=(0, 1, 2))
    heat = tf.nn.relu(tf.reduce_sum(features[0] * weights, axis=-1)).numpy()
    heat = heat / heat.max() if heat.max() > 0 else heat
    size = inputs.shape[1]
    heat = cv2.resize(heat, (size, size), interpolation=cv2.INTER_LINEAR)
    x, y, width, height = bounds
    original_h, original_w = original_shape
    return probability, cv2.resize(heat[y:y + height, x:x + width], (original_w, original_h))


def colorize(heat):
    colors = cv2.applyColorMap(np.uint8(np.clip(heat, 0, 1) * 255), cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(colors, cv2.COLOR_BGR2RGB)


def overlay(rgb, heat, opacity):
    alpha = (heat * opacity)[..., None]
    return np.uint8(np.clip(rgb * (1 - alpha) + colorize(heat) * alpha, 0, 255))
