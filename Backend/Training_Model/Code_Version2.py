
import os
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, Model

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print("GPU Enabled")

IMAGE_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 10   
LEARNING_RATE = 1e-4

TRAIN_IMG_PATH = "./DataSet/ISIC-2/ISIC2018_Task1-2_Training_Input"
TRAIN_MASK_PATH = "./DataSet/ISIC-2/ISIC2018_Task1_Training_GroundTruth"

def load_image_mask(img_path):

    filename = tf.strings.split(img_path, os.sep)[-1]
    mask_name = tf.strings.regex_replace(filename, ".jpg", "_segmentation.png")
    mask_path = tf.strings.join([TRAIN_MASK_PATH, mask_name], separator=os.sep)

    img = tf.io.read_file(img_path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    img = tf.cast(img, tf.float32) / 255.0

    mask = tf.io.read_file(mask_path)
    mask = tf.image.decode_png(mask, channels=1)
    mask = tf.image.resize(mask, (IMAGE_SIZE, IMAGE_SIZE))
    mask = tf.cast(mask, tf.float32) / 255.0
    mask = tf.where(mask > 0.5, 1.0, 0.0)

    return img, mask

def multi_scale_block(x, filters):

    conv3 = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    conv5 = layers.Conv2D(filters, 5, padding="same", activation="relu")(x)

    out = layers.Concatenate()([conv3, conv5])

    return out

image_files = sorted([
    os.path.join(TRAIN_IMG_PATH, f)
    for f in os.listdir(TRAIN_IMG_PATH)
    if f.endswith(".jpg")
])

train_files, val_files = train_test_split(
    image_files, test_size=0.2, random_state=42
)

def create_dataset(files, augment_data=False):

    dataset = tf.data.Dataset.from_tensor_slices(files)

    dataset = dataset.map(load_image_mask,
                          num_parallel_calls=tf.data.AUTOTUNE)

    if augment_data:
        dataset = dataset.map(augment,
                              num_parallel_calls=tf.data.AUTOTUNE)

    dataset = dataset.shuffle(100)
    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset

train_dataset = create_dataset(train_files, augment_data=True)
val_dataset = create_dataset(val_files)

def attention_gate(x, g, filters):
    theta_x = layers.Conv2D(filters, 1, padding="same")(x)
    phi_g = layers.Conv2D(filters, 1, padding="same")(g)

    add = layers.Add()([theta_x, phi_g])
    act = layers.Activation("relu")(add)

    psi = layers.Conv2D(1, 1, padding="same")(act)
    psi = layers.Activation("sigmoid")(psi)

    return layers.Multiply()([x, psi])


def decoder_block(x, skip, filters):

    x = layers.UpSampling2D((2,2))(x)

    skip = attention_gate(skip, x, filters)

    x = layers.Concatenate()([x, skip])

    x = multi_scale_block(x, filters)

    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)

    return x

def build_model():

    base_model = tf.keras.applications.ResNet50(
        include_top=False,
        weights="imagenet",
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3)
    )

    for layer in base_model.layers[:-30]:
        layer.trainable = False

    for layer in base_model.layers[-30:]:
        layer.trainable = True
    

    skip1 = base_model.get_layer("conv1_relu").output
    skip2 = base_model.get_layer("conv2_block3_out").output
    skip3 = base_model.get_layer("conv3_block4_out").output
    skip4 = base_model.get_layer("conv4_block6_out").output
    bridge = base_model.get_layer("conv5_block3_out").output

    d1 = decoder_block(bridge, skip4, 512)
    d2 = decoder_block(d1, skip3, 256)
    d3 = decoder_block(d2, skip2, 128)
    d4 = decoder_block(d3, skip1, 64)

    d5 = layers.UpSampling2D((2,2))(d4)
    d5 = layers.Conv2D(32, 3, padding="same", activation="relu")(d5)

    output = layers.Conv2D(1, 1, activation="sigmoid")(d5)

    return Model(inputs=base_model.input, outputs=output)

model = build_model()

def dice_loss(y_true, y_pred):
    smooth = 1e-6
    y_true = tf.reshape(y_true, [-1])
    y_pred = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true * y_pred)
    return 1 - (2. * intersection + smooth) / (
        tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) + smooth)

def bce_dice_loss(y_true, y_pred):
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return bce + dice_loss(y_true, y_pred)

def iou_metric(y_true, y_pred):
    y_pred = tf.where(y_pred > 0.5, 1.0, 0.0)
    intersection = tf.reduce_sum(y_true * y_pred)
    union = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) - intersection
    return (intersection + 1e-6) / (union + 1e-6)

def augment(img, mask):

    if tf.random.uniform([]) > 0.5:
        img = tf.image.flip_left_right(img)
        mask = tf.image.flip_left_right(mask)

    if tf.random.uniform([]) > 0.5:
        img = tf.image.flip_up_down(img)
        mask = tf.image.flip_up_down(mask)

    img = tf.image.random_brightness(img, 0.2)
    img = tf.image.random_contrast(img, 0.8, 1.2)

    return img, mask

model.compile(
    optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
    loss=bce_dice_loss,
    metrics=[iou_metric]
)

model.summary()

callbacks = [
    tf.keras.callbacks.ModelCheckpoint("best_model.h5",
                                       save_best_only=True,
                                       monitor="val_loss"),
    tf.keras.callbacks.EarlyStopping(patience=5,
                                     restore_best_weights=True)
]

history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS,
    callbacks=callbacks
)

def visualize_predictions(dataset):
    for images, masks in dataset.take(1):
        preds = model.predict(images)

        for i in range(3):
            plt.figure(figsize=(12,4))

            plt.subplot(1,3,1)
            plt.title("Image")
            plt.imshow(images[i])

            plt.subplot(1,3,2)
            plt.title("Ground Truth")
            plt.imshow(tf.squeeze(masks[i]), cmap="gray")

            plt.subplot(1,3,3)
            plt.title("Prediction")
            plt.imshow(tf.squeeze(preds[i]) > 0.5, cmap="gray")

            plt.show()

visualize_predictions(val_dataset)