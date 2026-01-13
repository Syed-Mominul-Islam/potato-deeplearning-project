import os
import glob
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img
from tqdm import tqdm
from PIL import Image

# ================= কনফিগারেশন =================
# আপনার অরিজিনাল ডেটাসেটের পাথ (যেখানে এখন ছবি আছে)
SOURCE_DIR = "d:/Anwar_Vi/Potato-Disease-Dataset"

# যেখানে নতুন ব্যালেন্সড ডেটা সেভ হবে (আপনার প্রজেক্ট ফোল্ডারের ভেতর)
DEST_DIR = "d:/Anwar_Vi/project/Balanced_Dataset"

# প্রতিটি ক্লাসে আমরা কতগুলো ছবি চাই
TARGET_COUNT = 1000 

# ইমেজ অগমেন্টেশন সেটিংস (আলুর জন্য রোটেশন ও ফ্লিপ খুব জরুরি)
datagen = ImageDataGenerator(
    rotation_range=90,      # আলুর ছবি যেকোনো দিকে ঘুরতে পারে
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.3,         # জুম করে ক্লোজ শট তৈরি করা
    horizontal_flip=True,
    vertical_flip=True,     # আলুর কোনো 'সোজা' দিক নেই, তাই ভার্টিক্যাল ফ্লিপও চলবে
    brightness_range=[0.7, 1.3], # আলোর তারতম্য
    fill_mode='nearest'
)

def balance_dataset():
    if not os.path.exists(SOURCE_DIR):
        print(f"Error: Source directory not found at {SOURCE_DIR}")
        return

    # আউটপুট ফোল্ডার তৈরি করা
    if not os.path.exists(DEST_DIR):
        os.makedirs(DEST_DIR)

    classes = os.listdir(SOURCE_DIR)
    
    print(f"Total Classes Found: {len(classes)}")
    print("-" * 50)

    for class_name in classes:
        class_path = os.path.join(SOURCE_DIR, class_name)
        
        # ফোল্ডার না হলে স্কিপ করবে
        if not os.path.isdir(class_path):
            continue

        # নতুন ফোল্ডারেও একই নামে ফোল্ডার তৈরি করা
        dest_class_path = os.path.join(DEST_DIR, class_name)
        if not os.path.exists(dest_class_path):
            os.makedirs(dest_class_path)

        # সব ইমেজ খোঁজা (jpg, png, jpeg)
        images = glob.glob(class_path + "/*.jpg") + glob.glob(class_path + "/*.png") + glob.glob(class_path + "/*.jpeg")
        current_count = len(images)
        
        print(f"Processing '{class_name}': Found {current_count} images.")

        # ১. আগে অরিজিনাল ছবিগুলো কপি করি
        count = 0
        for img_path in images:
            try:
                img = Image.open(img_path)
                # কনভার্ট টু RGB (যাতে কালার সমস্যা না হয়)
                img = img.convert('RGB')
                file_name = f"org_{count}.jpg"
                img.save(os.path.join(dest_class_path, file_name))
                count += 1
            except Exception as e:
                print(f"Error copying image: {e}")

        # ২. যদি ১০০০ এর কম থাকে, তাহলে অগমেন্টেশন শুরু
        if current_count < TARGET_COUNT:
            needed = TARGET_COUNT - current_count
            print(f"  -> Generating {needed} augmented images...")
            
            # লুপ চালিয়ে ছবি জেনারেট করা
            generated_count = 0
            
            # প্রগ্রেস বার (tqdm) দিয়ে দেখানো
            pbar = tqdm(total=needed)
            
            while generated_count < needed:
                # র‍্যান্ডমলি একটি অরিজিনাল ছবি সিলেক্ট করা
                random_img_path = np.random.choice(images)
                
                try:
                    image = load_img(random_img_path)
                    image = img_to_array(image)
                    image = image.reshape((1,) + image.shape)

                    # একটি অগমেন্টেড ছবি তৈরি ও সেভ করা
                    for batch in datagen.flow(image, batch_size=1, 
                                              save_to_dir=dest_class_path, 
                                              save_prefix='aug', 
                                              save_format='jpg'):
                        generated_count += 1
                        pbar.update(1)
                        break # একটি লুপে একটাই ছবি নেব, যাতে ভ্যারাইটি বাড়ে
                except Exception as e:
                    print(f"Error augmenting: {e}")
            
            pbar.close()
        
        print(f"  -> '{class_name}' is now balanced with {len(os.listdir(dest_class_path))} images.\n")

    print("=" * 50)
    print(f"SUCCESS! All balanced data saved in: {DEST_DIR}")

if __name__ == "__main__":
    balance_dataset()