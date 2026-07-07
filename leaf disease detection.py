# ==========================================================
# PART 1 : IMAGE PREPROCESSING
# Resize + CLAHE + Gaussian Filter + Normalization
# ==========================================================

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# ----------------------------------------------------------
# Dataset Path
# ----------------------------------------------------------
DATASET_PATH = "/content/Dataset"      # Change your dataset path
OUTPUT_PATH = "/content/Preprocessed"

os.makedirs(OUTPUT_PATH, exist_ok=True)

IMG_SIZE = (224,224)

# ----------------------------------------------------------
# Read Image
# ----------------------------------------------------------
def read_image(path):

    img = cv2.imread(path)

    img = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)

    return img

# ----------------------------------------------------------
# Resize
# ----------------------------------------------------------
def resize_image(img):

    return cv2.resize(img,IMG_SIZE)

# ----------------------------------------------------------
# CLAHE
# ----------------------------------------------------------
def contrast_enhancement(img):

    lab = cv2.cvtColor(img,cv2.COLOR_RGB2LAB)

    l,a,b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8,8)
    )

    l = clahe.apply(l)

    lab = cv2.merge((l,a,b))

    enhanced = cv2.cvtColor(
        lab,
        cv2.COLOR_LAB2RGB
    )

    return enhanced

# ----------------------------------------------------------
# Gaussian Filter
# ----------------------------------------------------------
def gaussian_filter(img):

    return cv2.GaussianBlur(
        img,
        (5,5),
        0
    )

# ----------------------------------------------------------
# Normalize
# ----------------------------------------------------------
def normalize(img):

    return img.astype(np.float32)/255.0

# ----------------------------------------------------------
# Visualize
# ----------------------------------------------------------
def visualize(original,
              resized,
              enhanced,
              filtered,
              normalized):

    plt.figure(figsize=(20,5))

    plt.subplot(151)
    plt.imshow(original)
    plt.title("Original")
    plt.axis("off")

    plt.subplot(152)
    plt.imshow(resized)
    plt.title("Resized")
    plt.axis("off")

    plt.subplot(153)
    plt.imshow(enhanced)
    plt.title("CLAHE")
    plt.axis("off")

    plt.subplot(154)
    plt.imshow(filtered)
    plt.title("Gaussian")
    plt.axis("off")

    plt.subplot(155)
    plt.imshow(normalized)
    plt.title("Normalized")
    plt.axis("off")

    plt.tight_layout()

    plt.show()

# ----------------------------------------------------------
# Process Dataset
# ----------------------------------------------------------

images = []
labels = []

classes = sorted(os.listdir(DATASET_PATH))

print("Classes :",classes)

for cls in classes:

    class_path = os.path.join(
        DATASET_PATH,
        cls
    )

    save_class = os.path.join(
        OUTPUT_PATH,
        cls
    )

    os.makedirs(save_class,exist_ok=True)

    files = os.listdir(class_path)

    print(f"\nProcessing {cls}")

    for file in tqdm(files):

        path = os.path.join(
            class_path,
            file
        )

        try:

            img = read_image(path)

            resized = resize_image(img)

            enhanced = contrast_enhancement(resized)

            filtered = gaussian_filter(enhanced)

            normalized = normalize(filtered)

            save = (normalized*255).astype(np.uint8)

            cv2.imwrite(
                os.path.join(
                    save_class,
                    file
                ),
                cv2.cvtColor(
                    save,
                    cv2.COLOR_RGB2BGR
                )
            )

            images.append(normalized)

            labels.append(cls)

        except:

            continue

print("\nFinished")

images = np.array(images)

labels = np.array(labels)

print("Images Shape :",images.shape)

print("Labels Shape :",labels.shape)

# ----------------------------------------------------------
# Visualize First Image
# ----------------------------------------------------------

sample_path = os.path.join(
    DATASET_PATH,
    classes[0],
    os.listdir(os.path.join(DATASET_PATH,classes[0]))[0]
)

img = read_image(sample_path)

resized = resize_image(img)

enhanced = contrast_enhancement(resized)

filtered = gaussian_filter(enhanced)

normalized = normalize(filtered)

visualize(
    img,
    resized,
    enhanced,
    filtered,
    normalized
)

print("\nAll Preprocessed Images Saved Successfully.")
# ==========================================================
# PART 2A : COLOR-BASED DISEASE SEGMENTATION
# ==========================================================

import cv2
import numpy as np
import matplotlib.pyplot as plt

# ----------------------------------------------------------
# INPUT IMAGE
# ----------------------------------------------------------

IMAGE_PATH = "/content/Preprocessed/sample.jpg"   # Change path

# ----------------------------------------------------------
# READ IMAGE
# ----------------------------------------------------------

image = cv2.imread(IMAGE_PATH)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# ----------------------------------------------------------
# RGB -> HSV
# ----------------------------------------------------------

hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

# ----------------------------------------------------------
# GREEN LEAF MASK
# ----------------------------------------------------------

lower_green = np.array([25,40,40])
upper_green = np.array([95,255,255])

green_mask = cv2.inRange(
    hsv,
    lower_green,
    upper_green
)

# ----------------------------------------------------------
# DISEASE MASK (Yellow + Brown)
# ----------------------------------------------------------

lower_yellow = np.array([10,40,40])
upper_yellow = np.array([40,255,255])

yellow_mask = cv2.inRange(
    hsv,
    lower_yellow,
    upper_yellow
)

lower_brown = np.array([0,40,20])
upper_brown = np.array([25,255,200])

brown_mask = cv2.inRange(
    hsv,
    lower_brown,
    upper_brown
)

disease_mask = cv2.bitwise_or(
    yellow_mask,
    brown_mask
)

# ----------------------------------------------------------
# MORPHOLOGY
# ----------------------------------------------------------

kernel = np.ones((5,5),np.uint8)

disease_mask = cv2.morphologyEx(
    disease_mask,
    cv2.MORPH_OPEN,
    kernel
)

disease_mask = cv2.morphologyEx(
    disease_mask,
    cv2.MORPH_CLOSE,
    kernel
)

# ----------------------------------------------------------
# APPLY MASK
# ----------------------------------------------------------

segmented = cv2.bitwise_and(
    image,
    image,
    mask=disease_mask
)

# ----------------------------------------------------------
# VISUALIZATION
# ----------------------------------------------------------

titles = [
    "Original",
    "HSV",
    "Leaf Mask",
    "Disease Mask",
    "Segmented Disease"
]

images = [
    image,
    hsv,
    green_mask,
    disease_mask,
    segmented
]

plt.figure(figsize=(18,5))

for i in range(5):

    plt.subplot(1,5,i+1)

    if len(images[i].shape)==2:
        plt.imshow(images[i],cmap='gray')
    else:
        if i==1:
            plt.imshow(cv2.cvtColor(hsv,cv2.COLOR_HSV2RGB))
        else:
            plt.imshow(images[i])

    plt.title(titles[i],fontsize=12,fontweight='bold')
    plt.axis("off")

plt.tight_layout()
plt.show()

# ----------------------------------------------------------
# SAVE
# ----------------------------------------------------------

cv2.imwrite(
    "DiseaseMask.png",
    disease_mask
)

cv2.imwrite(
    "SegmentedDisease.png",
    cv2.cvtColor(segmented,cv2.COLOR_RGB2BGR)
)

print("Part 2A Completed Successfully")
# ==========================================================
# PART 2B : ROI EXTRACTION + BOUNDING BOX
# ==========================================================

import cv2
import numpy as np
import matplotlib.pyplot as plt

# ----------------------------------------------------------
# LOAD
# ----------------------------------------------------------

image = cv2.imread(IMAGE_PATH)
image = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)

mask = cv2.imread(
    "DiseaseMask.png",
    0
)

# ----------------------------------------------------------
# FIND CONTOURS
# ----------------------------------------------------------

contours,_ = cv2.findContours(
    mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

output = image.copy()

largest_area = 0
largest_contour = None

for cnt in contours:

    area = cv2.contourArea(cnt)

    if area > largest_area:

        largest_area = area
        largest_contour = cnt

# ----------------------------------------------------------
# DRAW BOUNDING BOX
# ----------------------------------------------------------

if largest_contour is not None:

    x,y,w,h = cv2.boundingRect(
        largest_contour
    )

    cv2.rectangle(
        output,
        (x,y),
        (x+w,y+h),
        (255,0,0),
        3
    )

    roi = image[
        y:y+h,
        x:x+w
    ]

else:

    roi = image

# ----------------------------------------------------------
# DISEASE AREA
# ----------------------------------------------------------

disease_pixels = np.sum(mask>0)

leaf_pixels = image.shape[0]*image.shape[1]

percentage = disease_pixels/leaf_pixels*100

print("Disease Area : %.2f %%"%percentage)

# ----------------------------------------------------------
# VISUALIZATION
# ----------------------------------------------------------

plt.figure(figsize=(15,5))

plt.subplot(131)
plt.imshow(image)
plt.title("Original")
plt.axis("off")

plt.subplot(132)
plt.imshow(output)
plt.title("Bounding Box")
plt.axis("off")

plt.subplot(133)
plt.imshow(roi)
plt.title("Disease ROI")
plt.axis("off")

plt.tight_layout()
plt.show()

# ----------------------------------------------------------
# SAVE
# ----------------------------------------------------------

cv2.imwrite(
    "BoundingBox.png",
    cv2.cvtColor(output,cv2.COLOR_RGB2BGR)
)

cv2.imwrite(
    "DiseaseROI.png",
    cv2.cvtColor(roi,cv2.COLOR_RGB2BGR)
)

print("Part 2B Completed Successfully")
# ==========================================================
# PART 3A : COLOR FEATURE EXTRACTION
# ==========================================================

import cv2
import numpy as np
import pandas as pd

# ----------------------------------------------------------
# INPUT
# ----------------------------------------------------------

IMAGE_PATH = "/content/DiseaseROI.png"

# ----------------------------------------------------------
# READ IMAGE
# ----------------------------------------------------------

img = cv2.imread(IMAGE_PATH)

img = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)

# ----------------------------------------------------------
# RGB FEATURES
# ----------------------------------------------------------

R = img[:,:,0]
G = img[:,:,1]
B = img[:,:,2]

rgb_features = {

    "R Mean":np.mean(R),
    "G Mean":np.mean(G),
    "B Mean":np.mean(B),

    "R Std":np.std(R),
    "G Std":np.std(G),
    "B Std":np.std(B)

}

# ----------------------------------------------------------
# HSV FEATURES
# ----------------------------------------------------------

hsv = cv2.cvtColor(
    img,
    cv2.COLOR_RGB2HSV
)

H = hsv[:,:,0]
S = hsv[:,:,1]
V = hsv[:,:,2]

hsv_features = {

    "H Mean":np.mean(H),
    "S Mean":np.mean(S),
    "V Mean":np.mean(V),

    "H Std":np.std(H),
    "S Std":np.std(S),
    "V Std":np.std(V)

}

# ----------------------------------------------------------
# COLOR MOMENTS
# ----------------------------------------------------------

moments = {}

channels = {

    "Red":R,
    "Green":G,
    "Blue":B

}

for name,ch in channels.items():

    moments[f"{name}_Mean"] = np.mean(ch)

    moments[f"{name}_Variance"] = np.var(ch)

    moments[f"{name}_Skewness"] = np.mean(
        (ch-np.mean(ch))**3
    )**(1/3)

# ----------------------------------------------------------
# MERGE
# ----------------------------------------------------------

features = {}

features.update(rgb_features)

features.update(hsv_features)

features.update(moments)

# ----------------------------------------------------------
# DATAFRAME
# ----------------------------------------------------------

df = pd.DataFrame([features])

print(df)

df.to_csv(
    "Color_Features.csv",
    index=False
)

print("\nSaved : Color_Features.csv")
# ==========================================================
# PART 3B : GLCM FEATURE EXTRACTION
# ==========================================================

import cv2
import pandas as pd

from skimage.feature import graycomatrix
from skimage.feature import graycoprops

# ----------------------------------------------------------
# READ IMAGE
# ----------------------------------------------------------

img = cv2.imread(
    IMAGE_PATH,
    0
)

# ----------------------------------------------------------
# GLCM
# ----------------------------------------------------------

glcm = graycomatrix(

    img,

    distances=[1],

    angles=[0],

    levels=256,

    symmetric=True,

    normed=True

)

# ----------------------------------------------------------
# FEATURES
# ----------------------------------------------------------

contrast = graycoprops(
    glcm,
    "contrast"
)[0,0]

homogeneity = graycoprops(
    glcm,
    "homogeneity"
)[0,0]

energy = graycoprops(
    glcm,
    "energy"
)[0,0]

correlation = graycoprops(
    glcm,
    "correlation"
)[0,0]

asm = graycoprops(
    glcm,
    "ASM"
)[0,0]

texture = {

    "Contrast":contrast,

    "Homogeneity":homogeneity,

    "Energy":energy,

    "Correlation":correlation,

    "ASM":asm

}

texture_df = pd.DataFrame([texture])

print(texture_df)

texture_df.to_csv(

    "Texture_Features.csv",

    index=False

)

print("\nSaved : Texture_Features.csv")
# ==========================================================
# PART 3C : DISEASE AREA FEATURE
# ==========================================================

import cv2
import pandas as pd
import numpy as np

mask = cv2.imread(
    "DiseaseMask.png",
    0
)

disease_pixels = np.sum(mask>0)

total_pixels = mask.shape[0]*mask.shape[1]

percentage = disease_pixels/total_pixels*100

df = pd.DataFrame({

    "Disease Pixels":[disease_pixels],

    "Leaf Pixels":[total_pixels],

    "Disease Percentage":[percentage]

})

print(df)

df.to_csv(

    "DiseaseArea.csv",

    index=False

)

print("Saved : DiseaseArea.csv")
# ==========================================================
# PART 3D : MERGE ALL FEATURES
# ==========================================================

import pandas as pd

color = pd.read_csv("Color_Features.csv")

texture = pd.read_csv("Texture_Features.csv")

area = pd.read_csv("DiseaseArea.csv")

dataset = pd.concat(

    [color,texture,area],

    axis=1

)

print(dataset)

dataset.to_csv(

    "Extracted_Features.csv",

    index=False

)

print("\nFinal Feature Shape :",dataset.shape)

print("Saved : Extracted_Features.csv")
# ==========================================================
# PART 4A : BEE SWARM OPTIMIZATION FEATURE SELECTION
# ==========================================================

import numpy as np
import pandas as pd
import random
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ----------------------------------------------------------
# LOAD FEATURES
# ----------------------------------------------------------

df = pd.read_csv("Extracted_Features.csv")

# ----------------------------------------------------------
# DUMMY LABEL
# Replace with your actual labels
# ----------------------------------------------------------

if "Label" not in df.columns:
    df["Label"] = np.random.randint(0,2,len(df))

X = df.drop("Label",axis=1)
y = df["Label"]

feature_names = list(X.columns)

# ----------------------------------------------------------
# PARAMETERS
# ----------------------------------------------------------

NUM_BEES = 20
MAX_ITER = 30

# ----------------------------------------------------------
# FITNESS FUNCTION
# ----------------------------------------------------------

def fitness(solution):

    selected = np.where(solution==1)[0]

    if len(selected)==0:
        return 0

    X_selected = X.iloc[:,selected]

    X_train,X_test,y_train,y_test = train_test_split(
        X_selected,
        y,
        test_size=0.2,
        random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train,y_train)

    pred = model.predict(X_test)

    acc = accuracy_score(y_test,pred)

    return acc

# ----------------------------------------------------------
# INITIAL POPULATION
# ----------------------------------------------------------

population = np.random.randint(
    0,
    2,
    (NUM_BEES,len(feature_names))
)

best_solution = None
best_score = 0

# ----------------------------------------------------------
# OPTIMIZATION
# ----------------------------------------------------------

for iteration in range(MAX_ITER):

    print(f"Iteration {iteration+1}")

    for bee in range(NUM_BEES):

        score = fitness(population[bee])

        if score > best_score:

            best_score = score

            best_solution = population[bee].copy()

    # Local Search

    for bee in range(NUM_BEES):

        candidate = best_solution.copy()

        index = random.randint(
            0,
            len(feature_names)-1
        )

        candidate[index] = 1-candidate[index]

        if fitness(candidate) > fitness(population[bee]):

            population[bee] = candidate

print("\nBest Accuracy :",best_score)
# ==========================================================
# SAVE SELECTED FEATURES
# ==========================================================

selected_index = np.where(best_solution==1)[0]

selected_features = X.iloc[:,selected_index]

selected_features["Label"] = y.values

print("\nSelected Features")

print(selected_features.head())

selected_features.to_csv(

    "Selected_Features.csv",

    index=False

)

print("\nSaved : Selected_Features.csv")

print("\nSelected Feature Names")

for i in selected_index:

    print(feature_names[i])
# ==========================================================
# FEATURE IMPORTANCE
# ==========================================================

import matplotlib.pyplot as plt

importance = RandomForestClassifier()

importance.fit(X,y)

score = importance.feature_importances_

index = np.argsort(score)

plt.figure(figsize=(10,6))

plt.barh(

    np.array(feature_names)[index],

    score[index]

)

plt.xlabel("Importance")

plt.title("Selected Feature Importance")

plt.tight_layout()

plt.savefig(

    "Feature_Importance.png",

    dpi=600

)

plt.show()
# ==========================================================
# PART 5A : DATASET LOADING & PREPARATION
# ==========================================================

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# ----------------------------------------------------------
# DATASET PATH
# ----------------------------------------------------------

DATASET_PATH = "/content/Preprocessed"

IMAGE_SIZE = 224
BATCH_SIZE = 16

# ----------------------------------------------------------
# LOAD DATASET
# ----------------------------------------------------------

images = []
labels = []

classes = sorted(os.listdir(DATASET_PATH))

print("Classes :", classes)

for cls in classes:

    class_path = os.path.join(DATASET_PATH, cls)

    for file in os.listdir(class_path):

        img_path = os.path.join(class_path, file)

        img = cv2.imread(img_path)

        if img is None:
            continue

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

        img = img.astype("float32") / 255.0

        images.append(img)

        labels.append(cls)

# ----------------------------------------------------------
# NUMPY
# ----------------------------------------------------------

images = np.array(images, dtype=np.float32)

labels = np.array(labels)

print("Images Shape :", images.shape)

print("Labels Shape :", labels.shape)

# ----------------------------------------------------------
# LABEL ENCODER
# ----------------------------------------------------------

encoder = LabelEncoder()

labels = encoder.fit_transform(labels)

print("Classes :", encoder.classes_)

print("Encoded Labels :", np.unique(labels))

# ----------------------------------------------------------
# TRAIN TEST SPLIT
# ----------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(

    images,

    labels,

    test_size=0.20,

    random_state=42,

    stratify=labels

)

print("\nTraining Images :", X_train.shape)

print("Testing Images :", X_test.shape)

# ----------------------------------------------------------
# DATA AUGMENTATION
# ----------------------------------------------------------

data_augmentation = tf.keras.Sequential([

    tf.keras.layers.RandomFlip("horizontal"),

    tf.keras.layers.RandomRotation(0.15),

    tf.keras.layers.RandomZoom(0.15),

    tf.keras.layers.RandomContrast(0.20),

    tf.keras.layers.RandomBrightness(0.20),

])

# ----------------------------------------------------------
# TF DATASET
# ----------------------------------------------------------

train_dataset = tf.data.Dataset.from_tensor_slices(

    (X_train, y_train)

)

train_dataset = train_dataset.shuffle(1000)

train_dataset = train_dataset.batch(BATCH_SIZE)

train_dataset = train_dataset.prefetch(

    tf.data.AUTOTUNE

)

test_dataset = tf.data.Dataset.from_tensor_slices(

    (X_test, y_test)

)

test_dataset = test_dataset.batch(BATCH_SIZE)

test_dataset = test_dataset.prefetch(

    tf.data.AUTOTUNE

)

# ----------------------------------------------------------
# VISUALIZATION
# ----------------------------------------------------------

plt.figure(figsize=(12,8))

for i in range(9):

    plt.subplot(3,3,i+1)

    plt.imshow(X_train[i])

    plt.title(

        encoder.inverse_transform([y_train[i]])[0]

    )

    plt.axis("off")

plt.tight_layout()

plt.show()

# ----------------------------------------------------------
# AUGMENTATION EXAMPLE
# ----------------------------------------------------------

sample = X_train[0]

sample = np.expand_dims(sample, axis=0)

augmented = data_augmentation(sample)

plt.figure(figsize=(10,5))

plt.subplot(121)

plt.imshow(sample[0])

plt.title("Original")

plt.axis("off")

plt.subplot(122)

plt.imshow(augmented[0])

plt.title("Augmented")

plt.axis("off")

plt.show()

# ----------------------------------------------------------
# SAVE LABEL ENCODER
# ----------------------------------------------------------

import pickle

with open("label_encoder.pkl", "wb") as f:

    pickle.dump(encoder, f)

print("\nLabel Encoder Saved Successfully.")

print("\nDataset Ready for CNN Training.")
# ==========================================================
# PART 5B : RESNET50 MODEL
# ==========================================================

import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import (
    Dense,
    Dropout,
    GlobalAveragePooling2D,
    BatchNormalization
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import plot_model

# ----------------------------------------------------------
# NUMBER OF CLASSES
# ----------------------------------------------------------

NUM_CLASSES = len(encoder.classes_)

print("Number of Classes :", NUM_CLASSES)

# ----------------------------------------------------------
# LOAD PRETRAINED RESNET50
# ----------------------------------------------------------

base_model = ResNet50(

    weights="imagenet",

    include_top=False,

    input_shape=(224,224,3)

)

print("ResNet50 Loaded Successfully")

# ----------------------------------------------------------
# FREEZE BASE MODEL
# ----------------------------------------------------------

for layer in base_model.layers:

    layer.trainable = False

print("Base Model Frozen")

# ----------------------------------------------------------
# CUSTOM CLASSIFICATION HEAD
# ----------------------------------------------------------

x = base_model.output

x = GlobalAveragePooling2D()(x)

x = BatchNormalization()(x)

x = Dense(

    512,

    activation="relu"

)(x)

x = Dropout(0.50)(x)

x = Dense(

    256,

    activation="relu"

)(x)

x = Dropout(0.30)(x)

output = Dense(

    NUM_CLASSES,

    activation="softmax"

)(x)

# ----------------------------------------------------------
# CREATE MODEL
# ----------------------------------------------------------

model = Model(

    inputs=base_model.input,

    outputs=output

)

# ----------------------------------------------------------
# COMPILE MODEL
# ----------------------------------------------------------

model.compile(

    optimizer=Adam(

        learning_rate=0.0001

    ),

    loss="sparse_categorical_crossentropy",

    metrics=[

        "accuracy"

    ]

)

print("\nModel Compiled Successfully")

# ----------------------------------------------------------
# MODEL SUMMARY
# ----------------------------------------------------------

model.summary()

# ----------------------------------------------------------
# TRAINABLE PARAMETERS
# ----------------------------------------------------------

trainable_params = np.sum(

    [tf.keras.backend.count_params(w)

     for w in model.trainable_weights]

)

non_trainable_params = np.sum(

    [tf.keras.backend.count_params(w)

     for w in model.non_trainable_weights]

)

print("\nTrainable Parameters :", trainable_params)

print("Non-Trainable Parameters :", non_trainable_params)

print("Total Parameters :", trainable_params + non_trainable_params)

# ----------------------------------------------------------
# SAVE MODEL ARCHITECTURE IMAGE
# ----------------------------------------------------------

plot_model(

    model,

    to_file="ResNet50_Architecture.png",

    show_shapes=True,

    show_layer_names=True,

    dpi=200

)

print("\nArchitecture Saved Successfully")

# ----------------------------------------------------------
# TEST MODEL
# ----------------------------------------------------------

dummy = tf.random.normal(

    (1,224,224,3)

)

prediction = model.predict(dummy)

print("\nPrediction Shape :", prediction.shape)

print("Prediction :", prediction)

print("\nPart 5B Completed Successfully")
# ==========================================================
# PART 5D : MODEL EVALUATION & PREDICTION
# ==========================================================

import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc
)

# ----------------------------------------------------------
# LOAD BEST MODEL
# ----------------------------------------------------------

model = tf.keras.models.load_model(
    "leaf_disease_resnet50.keras"
)

print("Model Loaded Successfully")

# ----------------------------------------------------------
# PREDICTION
# ----------------------------------------------------------

prediction = model.predict(test_dataset)

y_pred = np.argmax(prediction, axis=1)

y_true = y_test

# ----------------------------------------------------------
# METRICS
# ----------------------------------------------------------

accuracy = accuracy_score(
    y_true,
    y_pred
)

precision = precision_score(
    y_true,
    y_pred,
    average="weighted"
)

recall = recall_score(
    y_true,
    y_pred,
    average="weighted"
)

f1 = f1_score(
    y_true,
    y_pred,
    average="weighted"
)

print("\n========================")

print("Accuracy :",accuracy)

print("Precision :",precision)

print("Recall :",recall)

print("F1 Score :",f1)

print("========================")

# ----------------------------------------------------------
# CLASSIFICATION REPORT
# ----------------------------------------------------------

print(

classification_report(

y_true,

y_pred,

target_names=encoder.classes_

)

)

# ----------------------------------------------------------
# CONFUSION MATRIX
# ----------------------------------------------------------

cm = confusion_matrix(

y_true,

y_pred

)

plt.figure(figsize=(7,6))

sns.heatmap(

cm,

annot=True,

fmt="d",

cmap="Blues",

xticklabels=encoder.classes_,

yticklabels=encoder.classes_

)

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.title("Confusion Matrix")

plt.tight_layout()

plt.savefig(

"Confusion_Matrix.png",

dpi=600

)

plt.show()

# ----------------------------------------------------------
# ROC CURVE
# ----------------------------------------------------------

if len(encoder.classes_)==2:

    probability = prediction[:,1]

    fpr,tpr,_ = roc_curve(

        y_true,

        probability

    )

    roc_auc = auc(

        fpr,

        tpr

    )

    plt.figure(figsize=(6,6))

    plt.plot(

        fpr,

        tpr,

        linewidth=3,

        label="AUC = %.4f"%roc_auc

    )

    plt.plot(

        [0,1],

        [0,1],

        '--'

    )

    plt.xlabel("False Positive Rate")

    plt.ylabel("True Positive Rate")

    plt.title("ROC Curve")

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(

        "ROC_Curve.png",

        dpi=600

    )

    plt.show()

# ----------------------------------------------------------
# SINGLE IMAGE PREDICTION
# ----------------------------------------------------------

IMAGE_PATH = "/content/test_leaf.jpg"

img = cv2.imread(

    IMAGE_PATH

)

img = cv2.cvtColor(

    img,

    cv2.COLOR_BGR2RGB

)

original = img.copy()

img = cv2.resize(

    img,

    (224,224)

)

img = img.astype(np.float32)/255.0

img = np.expand_dims(

    img,

    axis=0

)

pred = model.predict(img)

class_id = np.argmax(pred)

label = encoder.inverse_transform(

    [class_id]

)[0]

confidence = np.max(pred)*100

print("\nPrediction :",label)

print("Confidence : %.2f %%"%confidence)

# ----------------------------------------------------------
# VISUALIZATION
# ----------------------------------------------------------

plt.figure(figsize=(6,6))

plt.imshow(original)

plt.title(

f"Prediction : {label}\nConfidence : {confidence:.2f}%"

)

plt.axis("off")

plt.tight_layout()

plt.savefig(

"Prediction_Result.png",

dpi=600

)

plt.show()

print("\nPrediction Completed Successfully")