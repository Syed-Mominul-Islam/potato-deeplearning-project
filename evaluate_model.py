import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ================= কনফিগারেশন =================
MODEL_PATH = "d:/Anwar_Vi/project/potato_model_v2.keras"
DATASET_PATH = "d:/Anwar_Vi/project/Balanced_Dataset"
BATCH_SIZE = 32
IMAGE_SIZE = 256

# ================= ১. ভ্যালিডেশন ডেটা লোড (সঠিক নিয়মে) =================
print("Loading Validation Data (Random Mix)...")
# এখানে shuffle=True দিচ্ছি যাতে সব ফোল্ডার থেকে ছবি আসে
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2, 
    subset="validation",
    seed=123, 
    image_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE,
    shuffle=True # <--- এটা True করে দিলাম
)

class_names = val_ds.class_names
print(f"Classes: {class_names}")

# ================= ২. মডেল লোড =================
print("Loading Model...")
model = load_model(MODEL_PATH)

# ================= ৩. প্রেডিকশন এবং লেবেল বের করা =================
print("Running Predictions on all classes...")

y_true = [] # আসল নাম
y_pred = [] # মডেল যা বলছে

# লুপ চালিয়ে ব্যাচ ধরে ধরে প্রেডিকশন করা (সবচেয়ে নির্ভুল পদ্ধতি)
for images, labels in val_ds:
    # আসল লেবেল রাখা
    y_true.extend(labels.numpy())
    
    # প্রেডিকশন করা
    preds = model.predict(images, verbose=0)
    pred_labels = np.argmax(preds, axis=1)
    
    # মডেলের প্রেডিকশন রাখা
    y_pred.extend(pred_labels)

y_true = np.array(y_true)
y_pred = np.array(y_pred)

# ================= ৪. Confusion Matrix তৈরি =================
print("Generating Correct Confusion Matrix...")
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix (All Classes)')
plt.xticks(rotation=45)
plt.tight_layout()

# সেভ করা
plt.savefig("d:/Anwar_Vi/project/confusion_matrix_fixed.png")
print("Saved: confusion_matrix_fixed.png")
plt.show()

# ================= ৫. রিপোর্ট জেনারেট =================
print("\n" + "="*50)
print("FINAL CLASSIFICATION REPORT")
print("="*50)
report = classification_report(y_true, y_pred, target_names=class_names)
print(report)

with open("d:/Anwar_Vi/project/classification_report_final.txt", "w") as f:
    f.write(report)