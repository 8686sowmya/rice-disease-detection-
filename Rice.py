import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

# Optimized Bat Algorithm

def bat_algorithm(model, train_generator, val_generator, population_size=10, max_iter=10, alpha=0.05):
    original_weights = model.get_weights()
    population = [ [np.copy(w) for w in original_weights] for _ in range(population_size) ]
    fitness = [float('inf')] * population_size
    best_weights = [np.copy(w) for w in original_weights]
    best_fitness = float('inf')

    for iteration in range(max_iter):
        for i in range(population_size):
            candidate_weights = [w + np.random.uniform(-alpha, alpha, size=w.shape).astype(np.float32) for w in population[i]]
            model.set_weights(candidate_weights)
            val_loss, _ = model.evaluate(val_generator, verbose=0)

            if val_loss < fitness[i]:
                fitness[i] = val_loss
                population[i] = [np.copy(w) for w in candidate_weights]

            if val_loss < best_fitness:
                best_fitness = val_loss
                best_weights = [np.copy(w) for w in candidate_weights]

        print(f"Iteration {iteration + 1}/{max_iter}, Best Validation Loss: {best_fitness:.4f}")

    model.set_weights(best_weights)
    return model

# Dataset Paths
TRAINING_DIR = "C:\\Users\\narra\\OneDrive\\Desktop\\Riceplant\\archive\\RiceLeafsDisease\\train"
VALIDATION_DIR = "C:\\Users\\narra\\OneDrive\\Desktop\\Riceplant\\archive\\RiceLeafsDisease\\validation"

# Data Augmentation
train_datagen = ImageDataGenerator(rescale=1.0 / 255, rotation_range=30, width_shift_range=0.2,
                                   height_shift_range=0.2, shear_range=0.2, zoom_range=0.2, horizontal_flip=True)
val_datagen = ImageDataGenerator(rescale=1.0 / 255)

train_generator = train_datagen.flow_from_directory(TRAINING_DIR, target_size=(150, 150), batch_size=32, class_mode='categorical')
validation_generator = val_datagen.flow_from_directory(VALIDATION_DIR, target_size=(150, 150), batch_size=32, class_mode='categorical')

# Load Pretrained Model
base_model = DenseNet121(include_top=False, weights='imagenet', input_shape=(150, 150, 3))
base_model.trainable = False

# Custom Classification Head
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)
output_layer = Dense(6, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output_layer)

# Compile Model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train Model
history = model.fit(train_generator, validation_data=validation_generator, epochs=20, verbose=1)

# Apply Bat Algorithm
optimized_model = bat_algorithm(model, train_generator, validation_generator)

# Evaluate Optimized Model
eval_loss, eval_accuracy = optimized_model.evaluate(validation_generator, verbose=1)
print(f"Validation Accuracy after Optimization: {eval_accuracy:.4f}")

# Performance Metrics
true_classes = validation_generator.classes
predictions = optimized_model.predict(validation_generator)
predicted_classes = np.argmax(predictions, axis=1)

# Classification Report
print(classification_report(true_classes, predicted_classes, target_names=validation_generator.class_indices.keys()))

# Confusion Matrix
conf_matrix = confusion_matrix(true_classes, predicted_classes)
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=validation_generator.class_indices.keys(), yticklabels=validation_generator.class_indices.keys())
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
plt.show()

# Plot Accuracy & Loss Graphs
def plot_training_history(history):
    plt.figure(figsize=(12, 5))

    # Accuracy Plot
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.title('Training & Validation Accuracy')

    # Loss Plot
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training & Validation Loss')

    plt.show()

plot_training_history(history)