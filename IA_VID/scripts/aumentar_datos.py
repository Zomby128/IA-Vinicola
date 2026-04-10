import os
import cv2
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from PIL import Image

def aumentar_dataset(input_dir, output_dir, target_count=500):
    """
    Aumenta el dataset de 30 a 500+ imágenes
    """
    os.makedirs(output_dir, exist_ok=True)
    
    datagen = ImageDataGenerator(
        rotation_range=40,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.3,
        horizontal_flip=True,
        vertical_flip=True,
        brightness_range=[0.7, 1.3],
        fill_mode='nearest'
    )
    
    for categoria in os.listdir(input_dir):
        cat_path = os.path.join(input_dir, categoria)
        if os.path.isdir(cat_path):
            output_cat_path = os.path.join(output_dir, categoria)
            os.makedirs(output_cat_path, exist_ok=True)
            
            imagenes = [f for f in os.listdir(cat_path) 
                       if f.endswith(('.jpg', '.png', '.jpeg'))]
            
            for i, img_name in enumerate(imagenes):
                img_path = os.path.join(cat_path, img_name)
                img = cv2.imread(img_path)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (224, 224))
                
                # Guardar original
                Image.fromarray(img).save(
                    os.path.join(output_cat_path, f'original_{i}.jpg')
                )
                
                # Generar imágenes aumentadas
                img_array = img.reshape((1,) + img.shape)
                batch_size = target_count // len(imagenes)
                
                for j, batch in enumerate(datagen.flow(
                    img_array, 
                    batch_size=1, 
                    save_to_dir=output_cat_path,
                    save_prefix=f'aug_{i}',
                    save_format='jpg'
                )):
                    if j >= batch_size:
                        break
    
    print(f"Dataset aumentado guardado en: {output_dir}")
    print(f"Imágenes por categoría:")
    for cat in os.listdir(output_dir):
        cat_path = os.path.join(output_dir, cat)
        if os.path.isdir(cat_path):
            count = len([f for f in os.listdir(cat_path) 
                        if f.endswith('.jpg')])
            print(f"  {cat}: {count} imágenes")

# Ejecutar
if __name__ == "__main__":
    aumentar_dataset("datos/entrenamiento", "datos/aumentadas", target_count=300)