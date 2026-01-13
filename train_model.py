import tensorflow as tf
from tensorflow.keras import models, layers
import matplotlib.pyplot as plt
import os

# ================= কনফিগারেশন =================
BATCH_SIZE = 32
IMAGE_SIZE = 256
CHANNELS = 3
EPOCHS = 50  # একুরেসি বাড়াতে ইপক বাড়ানো হলো
DATASET_PATH = "d:/Anwar_Vi/project/Balanced_Dataset"

# ================= ১. ডেটাসেট লোড করা =================
print("Loading Dataset...")
try:
    dataset = tf.keras.utils.image_dataset_from_directory(
        DATASET_PATH,
        shuffle=True,
        image_size=(IMAGE_SIZE, IMAGE_SIZE),
        batch_size=BATCH_SIZE
    )
except Exception as e:
    print(f"Error loading dataset: {e}")
    exit()

class_names = dataset.class_names
print(f"Classes Found: {class_names}")
print(f"Total Classes: {len(class_names)}")

# ================= ২. ডেটা স্প্লিটিং =================
def get_dataset_partitions_tf(ds, train_split=0.8, val_split=0.1, test_split=0.1, shuffle=True, shuffle_size=10000):
    ds_size = len(ds)
    if shuffle:
        ds = ds.shuffle(shuffle_size, seed=12)
    train_size = int(train_split * ds_size)
    val_size = int(val_split * ds_size)
    train_ds = ds.take(train_size)    
    val_ds = ds.skip(train_size).take(val_size)
    test_ds = ds.skip(train_size).skip(val_size)
    return train_ds, val_ds, test_ds

train_ds, val_ds, test_ds = get_dataset_partitions_tf(dataset)

# পারফরম্যান্স অপ্টিমাইজেশন
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
test_ds = test_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)

# ================= ৩. আপডেটেড মডেল আর্কিটেকচার (BatchNormalization সহ) =================
input_shape = (BATCH_SIZE, IMAGE_SIZE, IMAGE_SIZE, CHANNELS)

model = models.Sequential([
    layers.Resizing(IMAGE_SIZE, IMAGE_SIZE),
    layers.Rescaling(1.0/255), 
    
    # Layer 1
    layers.Conv2D(32, kernel_size=(3,3), activation='relu', input_shape=input_shape),
    layers.BatchNormalization(), # <--- নতুন ফিচার: ফাস্ট লার্নিংয়ের জন্য
    layers.MaxPooling2D((2, 2)),
    
    # Layer 2
    layers.Conv2D(64, kernel_size=(3,3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    
    # Layer 3
    layers.Conv2D(64, kernel_size=(3,3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    
    # Layer 4
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    
    # Layer 5
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),
    
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.5), # ওভারফিটিং রোধে ৫০% ড্রপআউট
    
    layers.Dense(len(class_names), activation='softmax')
])

model.build(input_shape=input_shape)
model.summary()

# ================= ৪. মডেল কম্পাইল ও ট্রেইনিং =================
model.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
    metrics=['accuracy']
)

print(f"\nStarting Training for {EPOCHS} Epochs...")
history = model.fit(
    train_ds,
    batch_size=BATCH_SIZE,
    validation_data=val_ds,
    verbose=1,
    epochs=EPOCHS
)

# ================= ৫. মডেল সেভ করা (ভার্সন ২) =================
model_version = 2
save_path = f"d:/Anwar_Vi/project/potato_model_v{model_version}.keras"
model.save(save_path)
print(f"Model Saved Successfully at: {save_path}")

# ================= ৬. গ্রাফ তৈরি (Improved Design) =================
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']

plt.figure(figsize=(12, 6))

# Accuracy Graph
plt.subplot(1, 2, 1)
plt.plot(range(EPOCHS), acc, label='Training Accuracy')
plt.plot(range(EPOCHS), val_acc, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.grid(True) # গ্রিড লাইন

# Loss Graph
plt.subplot(1, 2, 2)
plt.plot(range(EPOCHS), loss, label='Training Loss')
plt.plot(range(EPOCHS), val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.grid(True)

plt.savefig("d:/Anwar_Vi/project/training_graph_v2.png")
print("Training Graph saved as 'training_graph_v2.png'")
plt.show()