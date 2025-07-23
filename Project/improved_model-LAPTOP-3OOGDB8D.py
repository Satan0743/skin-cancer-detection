import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import numpy as np
import os

def create_improved_model(input_shape=(224, 224, 3)):
    """
    Creates an improved CNN model for skin cancer classification
    with better architecture and regularization
    """
    model = models.Sequential([
        # First Convolutional Block
        layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Second Convolutional Block
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Third Convolutional Block
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Fourth Convolutional Block
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Flatten and Dense Layers
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(2, activation='softmax')  # 2 classes: benign and malignant
    ])

    # Compile model with proper loss function for binary classification
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model

def train_model(train_dir, validation_dir, batch_size=32, epochs=50):
    """
    Train the improved model with data augmentation and callbacks
    """
    # Data augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        vertical_flip=True,
        fill_mode='nearest'
    )

    # Only rescaling for validation
    validation_datagen = ImageDataGenerator(rescale=1./255)

    # Create data generators
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(224, 224),
        batch_size=batch_size,
        class_mode='categorical'
    )

    validation_generator = validation_datagen.flow_from_directory(
        validation_dir,
        target_size=(224, 224),
        batch_size=batch_size,
        class_mode='categorical'
    )

    # Create model
    model = create_improved_model()

    # Compile model
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
    )

    # Callbacks
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
        ModelCheckpoint('best_model.h5', monitor='val_accuracy', save_best_only=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=1e-6)
    ]

    # Train model
    history = model.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // batch_size,
        epochs=epochs,
        validation_data=validation_generator,
        validation_steps=validation_generator.samples // batch_size,
        callbacks=callbacks
    )

    return model, history

def predict_image(model, image_path, class_names=['benign', 'malignant']):
    """
    Make prediction on a single image with proper probability normalization and debugging
    """
    try:
        # Load and preprocess image
        img = tf.keras.preprocessing.image.load_img(
            image_path, target_size=(224, 224)
        )
        img_array = tf.keras.preprocessing.image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0  # Normalize to [0,1]

        # Debug: Print image statistics
        print("\n=== Image Statistics ===")
        print(f"Image shape: {img_array.shape}")
        print(f"Min pixel value: {np.min(img_array)}")
        print(f"Max pixel value: {np.max(img_array)}")
        print(f"Mean pixel value: {np.mean(img_array)}")
        print("======================\n")

        # Get predictions
        predictions = model.predict(img_array, verbose=0)
        
        # Debug: Print raw predictions
        print("\n=== Raw Predictions ===")
        print(f"Raw prediction shape: {predictions.shape}")
        print(f"Raw prediction values: {predictions}")
        print("=====================\n")
        
        # Apply softmax to get probabilities
        probabilities = tf.nn.softmax(predictions[0])
        
        # Get the predicted class and confidence
        predicted_class_idx = np.argmax(probabilities)
        predicted_class = class_names[predicted_class_idx]
        
        # Calculate confidence based on the difference between top two probabilities
        top_two_probs = np.sort(probabilities)[-2:]
        confidence = round(100 * (top_two_probs[1] - top_two_probs[0]), 2)
        
        # Adjust confidence based on the absolute probability
        base_confidence = round(100 * float(probabilities[predicted_class_idx]), 2)
        confidence = (confidence + base_confidence) / 2
        
        # Ensure confidence is between 0 and 100
        confidence = max(0, min(100, confidence))
        
        # Debug: Print final predictions
        print("\n=== Final Predictions ===")
        print(f"Class probabilities: {probabilities.numpy()}")
        print(f"Predicted class: {predicted_class}")
        print(f"Confidence: {confidence}%")
        print("========================\n")
        
        return predicted_class, confidence, probabilities.numpy()
    except Exception as e:
        print(f"Error in prediction: {str(e)}")
        return "error", 0, np.array([0.5, 0.5])  # Return neutral prediction on error 