import tensorflow as tf
import numpy as np
from PIL import Image
import base64
import io

IMAGE_SIZE = 224

model = tf.keras.models.load_model("best_model.h5", compile=False)

def preprocess_image(image):

    image = image.resize((IMAGE_SIZE, IMAGE_SIZE))

    image = np.array(image) / 255.0

    image = np.expand_dims(image, axis=0)

    return image


def predict_mask(image):

    img = preprocess_image(image)

    pred = model.predict(img)[0]

    # Convert binary mask (0/1) to (0/255) for image generation
    mask_array = (pred > 0.5).astype(np.uint8) * 255
    
    # If the output resembles (224, 224, 1), remove the trailing channel dimension
    if len(mask_array.shape) == 3 and mask_array.shape[2] == 1:
        mask_array = mask_array.squeeze(axis=-1)

    # Convert the array to a PIL object
    mask_img = Image.fromarray(mask_array, mode="L")
    
    # Save the generated mask to a bytes buffer
    buffered = io.BytesIO()
    mask_img.save(buffered, format="PNG")
    
    # Encode the buffer as a base64 string
    mask_base64 = base64.b64encode(buffered.getvalue()).decode("utf-8")

    return mask_base64