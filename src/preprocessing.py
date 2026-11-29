"""Image decoding shared by preparation and inspection."""
import warnings

import cv2
import numpy as np
from PIL import Image, ImageOps


def read_rgb(source):
    """Decode completely, honor EXIF orientation and reject unusually large images."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(source) as image:
                if image.width * image.height > 40_000_000:
                    raise ValueError("Image exceeds 40 megapixels.")
                if image.format not in {"JPEG", "PNG", "BMP", "TIFF", "WEBP"}:
                    raise ValueError("Unsupported image format.")
                return np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    except (OSError, SyntaxError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as error:
        raise ValueError("Could not decode this image.") from error


def resize(rgb, size):
    """Letterbox to square. Return pixels and the content bounds for Grad-CAM."""
    height, width = rgb.shape[:2]
    scale = size / max(height, width)
    new_w, new_h = max(1, round(width * scale)), max(1, round(height * scale))
    pixels = cv2.resize(rgb, (new_w, new_h),
                        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    x, y = (size - new_w) // 2, (size - new_h) // 2
    output = np.zeros((size, size, 3), dtype=np.uint8)
    output[y:y + new_h, x:x + new_w] = pixels
    return output, (x, y, new_w, new_h)


def model_input(rgb, size):
    pixels, bounds = resize(rgb, size)
    return pixels[np.newaxis, ...].astype("float32") / 255.0, bounds


def image_dataset(frame, size, batch_size, training=False):
    import tensorflow as tf
    from config import SEED

    paths = [str(path) for path in frame.path]
    dataset = tf.data.Dataset.from_tensor_slices((paths, frame.label.astype("float32").to_numpy()))
    if training:
        dataset = dataset.shuffle(len(paths), seed=SEED)

    def decode(path, label):
        # Source files here are prepared RGB PNGs of exactly the configured shape.
        image = tf.io.decode_png(tf.io.read_file(path), channels=3)
        image = tf.ensure_shape(image, (size, size, 3))
        return tf.image.convert_image_dtype(image, tf.float32), tf.reshape(label, (1,))

    return dataset.map(decode, num_parallel_calls=2).batch(batch_size).prefetch(1)
