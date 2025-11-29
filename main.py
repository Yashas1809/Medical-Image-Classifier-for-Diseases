# MEDICAL IMAGE CLASSIFIER PROJECT

# 1. Import Necessary Libraries
import os
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt


# 2. Load Dataset (Function)

def load_images(folder):
    """
    Loads images from folder, converts to grayscale,
    resizes to 64x64, flattens to 4096 features.
    """
    X = []
    y = []
    classes = sorted(os.listdir(folder))

    for label, cls in enumerate(classes):
        cls_path = os.path.join(folder, cls)

        for img_name in os.listdir(cls_path):
            img = Image.open(os.path.join(cls_path, img_name))
            img = img.convert("L").resize((64, 64))
            X.append(np.array(img).flatten())
            y.append(label)

    return np.array(X), np.array(y), classes



# 3. Load Training & Validation Data


print("Loading training images...")
X_train, y_train, classes = load_images("dataset/train")

print("Loading validation images...")
X_val, y_val, _ = load_images("dataset/val")

print("\nClasses found:", classes)
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))



# 4. Model Training


model = RandomForestClassifier(n_estimators=150, random_state=42)
model.fit(X_train, y_train)

print("\nModel training completed!")

# 5. Predictions


predictions = model.predict(X_val)



# 6. Evaluation Metrics


print("\nClassification Report:\n")
print(classification_report(y_val, predictions, target_names=classes))



# 7. Confusion Matrix


cm = confusion_matrix(y_val, predictions)

plt.imshow(cm, cmap="viridis")
plt.title("Confusion Matrix - Medical Image Classifier")
plt.xlabel("Predicted Labels")
plt.ylabel("Actual Labels")
plt.colorbar()

# Display confusion matrix values on the grid
for i in range(len(cm)):
    for j in range(len(cm[i])):
        plt.text(j, i, cm[i][j], ha='center', va='center', color='black')

plt.show()



# 8. Predict on a Single Image (Optional)


def predict_single_image(img_path):
    img = Image.open(img_path).convert("L").resize((64,64))
    arr = np.array(img).flatten().reshape(1, -1)

    pred = model.predict(arr)[0]
    print("\nPredicted Class:", classes[pred])


