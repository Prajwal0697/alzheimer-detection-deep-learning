import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt

# Dataset paths
# TODO: Update these paths to your local dataset location
dataset1_path = "C:/Users/ksath/OneDrive/Documents/ALZHEIMER/Alzheimer dataset-1/OriginalDataset"
dataset2_path = "C:/Users/ksath/OneDrive/Documents/ALZHEIMER/Alzheimers disease dataset(Mendeley)/Alzheimers disease dataset/Alzheimer's dataset/OriginalDataset"

# Parameters
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
NUM_CLASSES = 4
EPOCHS = 4
LEARNING_RATE = 0.0001

# Function to load and prepare data
def load_data(path):
    data_gen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=0.2  # 20% for validation
    )
    
    train_gen = data_gen.flow_from_directory(
        path,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training",
        shuffle=True
    )
    
    val_gen = data_gen.flow_from_directory(
        path,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
        shuffle=False
    )
    
    return train_gen, val_gen

# Load data from both datasets
# Note: Ensure these paths exist or comment out if only using one dataset
try:
    train_gen1, val_gen1 = load_data(dataset1_path)
    train_gen2, val_gen2 = load_data(dataset2_path)
    
    # Combine generators
    def combine_generators(gen1, gen2):
        while True:
            x1, y1 = next(gen1)
            x2, y2 = next(gen2)
            yield (np.concatenate((x1, x2)), np.concatenate((y1, y2)))
            
    train_generator = combine_generators(train_gen1, train_gen2)
    validation_generator = combine_generators(val_gen1, val_gen2)
    
    steps_per_epoch = len(train_gen1) # Simplified for example
    validation_steps = len(val_gen1)

except Exception as e:
    print(f"Error loading datasets: {e}")
    print("Please check the dataset paths in the code.")
    # Fallback to empty or exit
    exit(1)


# Build the model
base_model = ResNet50(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.5)(x)
output = Dense(NUM_CLASSES, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=output)

# Freeze the base model
for layer in base_model.layers:
    layer.trainable = False

# Compile the model
model.compile(
    optimizer=Adam(learning_rate=LEARNING_RATE),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# Train the model
history = model.fit(
    train_generator,
    steps_per_epoch=steps_per_epoch,
    validation_data=(next(validation_generator)),
    validation_steps=validation_steps,
    epochs=EPOCHS
)

# Unfreeze the base model for fine-tuning
for layer in base_model.layers:
    layer.trainable = True

# Re-compile the model
model.compile(
    optimizer=Adam(learning_rate=LEARNING_RATE / 10),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# Fine-tune the model
history_fine_tune = model.fit(
    train_generator,
    steps_per_epoch=steps_per_epoch,
    validation_data=(next(validation_generator)),
    validation_steps=validation_steps,
    epochs=10
)

# Evaluate the model
val_loss, val_accuracy = model.evaluate(val_gen1)
print(f"Validation Loss: {val_loss}")
print(f"Validation Accuracy: {val_accuracy}")

# Save the trained model
model.save("alzheimer_model.h5")

# Generate predictions
val_gen1.reset()  # Reset the validation generator
predictions = model.predict(val_gen1, steps=len(val_gen1))
predicted_classes = np.argmax(predictions, axis=1)
true_classes = val_gen1.classes

# Classification report
print("Classification Report:")
print(classification_report(true_classes, predicted_classes, target_names=list(val_gen1.class_indices.keys())))

# Plotting accuracy and loss
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Loss')
plt.legend()

plt.show()
