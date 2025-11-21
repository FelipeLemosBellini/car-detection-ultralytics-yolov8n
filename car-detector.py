# https://www.kaggle.com/code/youssefahmedd03/yolo8-car-detection/notebook

import pandas as pd
import os
import cv2
import shutil
from pathlib import Path
import random
from sklearn.model_selection import train_test_split
from ultralytics import YOLO
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv( f"data/train_solution_bounding_boxes (1).csv")
print(df.head())

labels_dir = f"working/labels/"
os.makedirs(labels_dir, exist_ok=True)

for img_name, group in df.groupby("image"):
  img_path = f"data/training_images/{img_name}"
  img = cv2.imread(img_path)
  h, w, _ = img.shape
    
 
  label_path = os.path.join(labels_dir, img_name.replace(".jpg", ".txt"))
  with open(label_path, "w") as f:
        for _, row in group.iterrows():
          xmin, ymin, xmax, ymax = row[["xmin", "ymin", "xmax", "ymax"]]
            
          
          x_center = ((xmin + xmax) / 2) / w
          y_center = ((ymin + ymax) / 2) / h
          width = (xmax - xmin) / w
          height = (ymax - ymin) / h
            
          f.write(f"0 {x_center} {y_center} {width} {height}\n")
          
          
images_dir = Path("data/training_images")
labels_dir = Path("working/labels")
output_dir = Path("working/dataset")

all_images = list(images_dir.glob("*.jpg"))

train_imgs, val_imgs = train_test_split(all_images, test_size=0.2, random_state=42)

for split in ["train", "val"]:
    (output_dir / f"images/{split}").mkdir(parents=True, exist_ok=True)
    (output_dir / f"labels/{split}").mkdir(parents=True, exist_ok=True)

def move_files(img_list, split):
    for img_path in img_list:
        dest_img = output_dir / f"images/{split}/{img_path.name}"
        shutil.copy2(img_path, dest_img)

        label_file = labels_dir / (img_path.stem + ".txt")
        if label_file.exists():
            dest_label = output_dir / f"labels/{split}/{label_file.name}"
            shutil.copy2(label_file, dest_label)

move_files(train_imgs, "train")
move_files(val_imgs, "val")          

class_img = { 0: "car" }


train_images_dir = Path("working/dataset/images/train")

image_files = list(train_images_dir.glob("*.jpg"))

sample_files = random.sample(image_files, min(9, len(image_files)))

fig, axes = plt.subplots(3, 3, figsize=(20, 12))
axes = axes.flatten()

for ax, img_path in zip(axes, sample_files):
    img = cv2.imread(str(img_path))                  
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)       
    ax.imshow(img)
    ax.axis("off")
    ax.set_title(img_path.name, fontsize=20)

plt.tight_layout()
plt.show()


train_dir = Path("working/dataset/images/train")
valid_dir = Path("working/dataset/images/val")
test_dir = Path("data/testing_images")

train_count = len(list(train_images_dir.glob("*.jpg")))
valid_count = len(list(train_images_dir.glob("*.jpg")))
test_count = len(list(train_images_dir.glob("*.jpg")))

print(f"Train Image count: {train_count}")
print(f"Test Image count: {test_count}")
print(f"Val Image count: {valid_count}")


plt.figure(figsize=(15,5))
plt.bar(['Train', 'Valid', 'Test'], [train_count, valid_count, test_count], color=['red', 'green', 'blue'])
plt.title('Number of Images in Each Dataset Split')
plt.ylabel('Number of Images')
plt.show()

def plot_with_boxes(image_path,label_path):
    image = cv2.imread(image_path)
    height, width = image.shape[:2]
    
    with open(label_path, "r") as f:
        lines = f.readlines()
    
    for line in lines:
        class_id, x_center, y_center, w, h = map(float, line.strip().split())
        
        # Convert normalized coords to pixel values
        x_center *= width
        y_center *= height
        w *= width
        h *= height
    
        # Get top-left and bottom-right
        x1 = int(x_center - w / 2)
        y1 = int(y_center - h / 2)
        x2 = int(x_center + w / 2)
        y2 = int(y_center + h / 2)
    
        # Draw rectangle
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, f"{class_img[class_id]}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    return image


train_images_dir = Path("working/dataset/images/train")
train_label_dir = Path("working/dataset/labels/train")

image_files = list(train_images_dir.glob("*.jpg"))

valid_images = [img for img in image_files if (train_label_dir / f"{img.stem}.txt").exists()]

sample_files = random.sample(valid_images, min(9, len(valid_images)))

fig, axes = plt.subplots(3, 3, figsize=(20, 12))
axes = axes.flatten()

for ax, img_path in zip(axes, sample_files):
    label_path = train_label_dir / f"{img_path.stem}.txt"
    image_with_boxes = plot_with_boxes(img_path, label_path)
    image_with_boxes = cv2.cvtColor(image_with_boxes, cv2.COLOR_BGR2RGB)
    
    ax.imshow(image_with_boxes)
    ax.axis("off")
    ax.set_title(img_path.name, fontsize=12)

plt.tight_layout()
plt.show()


yaml_path = "working/dataset.yaml"

model = YOLO("echo "# car-detection-ultralytics-yolov8n" >> README.md
git init
git add README.md.pt")

model.info()

results = model.train(data=yaml_path, epochs=50, batch=-1, imgsz=640, workers=5)