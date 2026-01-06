import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# Load the trained model
# TODO: Ensure the model file exists
model_path = "alzheimer_model.h5" 
if not os.path.exists(model_path):
    # Try the hardcoded path just in case, or warn
    print(f"Warning: {model_path} not found.")
    # model_path = "C:/Users/ksath/OneDrive/Documents/ALZHEIMER/alzheimer_model.h5"

try:
    model = load_model(model_path)
except Exception as e:
    print(f"Error loading model: {e}")
    exit(1)

# Class labels for interpretation
class_labels = {
    0: "Mild Demented",
    1: "Moderate Demented",
    2: "Non Demented",
    3: "Very Mild Demented"
}

# Function to predict a single image
def predict_single_image(image_path):
    """
    Predict the class of a single image.
    """
    if not os.path.exists(image_path):
        print(f"Error: Image not found at {image_path}")
        return

    # Load and preprocess the image
    image = load_img(image_path, target_size=(224, 224))  # Resize to model's input size
    image_array = img_to_array(image)  # Convert to NumPy array
    image_array = image_array / 255.0  # Normalize pixel values
    image_array = np.expand_dims(image_array, axis=0)  # Add batch dimension

    # Predict the class
    predictions = model.predict(image_array)
    predicted_class = np.argmax(predictions[0])
    
    print(f"Predicted Class Index: {predicted_class}")
    print(f"Predicted Label: {class_labels[predicted_class]}")
    return class_labels[predicted_class]

# Example usage for a single image
# Replace with the path to a sample image
# image_path = "C:/Users/ksath/OneDrive/Documents/ALZHEIMER/Alzheimer dataset-1/OriginalDataset/ModerateDemented/moderateDem6.jpg"
# print("Single Image Prediction:")
# predict_single_image(image_path)


# Function to evaluate on a dataset
def evaluate_dataset(dataset_path):
    """
    Evaluate the model on a dataset.
    """
    # Prepare the data generator
    data_gen = ImageDataGenerator(rescale=1./255)  # Rescale pixel values

    val_gen = data_gen.flow_from_directory(
        dataset_path,
        target_size=(224, 224),
        batch_size=32,
        class_mode="categorical",
        shuffle=False
    )

    # Evaluate the model
    val_loss, val_accuracy = model.evaluate(val_gen)
    print(f"Validation Loss: {val_loss}")
    print(f"Validation Accuracy: {val_accuracy}")

    # Predict and generate classification report
    predictions = model.predict(val_gen)
    predicted_classes = np.argmax(predictions, axis=1)
    true_classes = val_gen.classes

    print("\nClassification Report:")
    from sklearn.metrics import classification_report
    print(classification_report(true_classes, predicted_classes, target_names=list(val_gen.class_indices.keys())))

    print("\nConfusion Matrix:")
    from sklearn.metrics import confusion_matrix
    print(confusion_matrix(true_classes, predicted_classes))


# Example usage for evaluation
# Replace with the path to your dataset folder
# dataset_path = "C:/Users/ksath/OneDrive/Documents/ALZHEIMER/Alzheimer dataset-1/OriginalDataset"
# print("\nDataset Evaluation:")
# evaluate_dataset(dataset_path)
