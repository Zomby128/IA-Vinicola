# ==============================================
# IA SIMPLE PARA DIAGNÓSTICO DE VIÑAS - 100% FUNCIONAL
# ==============================================

import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import random
import shutil

# ============ PARTE 1: PREPARAR DATOS ============
print("📁 PASO 1: Preparando datos...")

def preparar_datos():
    """Organiza tus imágenes y crea dataset aumentado"""
    
    # Ruta donde tienes tus imágenes
    base_path = "imagenes/"
    categorias = ['sanas', 'enfermas']
    
    datos = []
    etiquetas = []
    
    for idx, categoria in enumerate(categorias):
        carpeta = os.path.join(base_path, categoria)
        
        if not os.path.exists(carpeta):
            print(f"⚠️ Advertencia: No existe la carpeta {carpeta}")
            print(f"   Crea la carpeta y pon tus imágenes allí")
            continue
        
        archivos = [f for f in os.listdir(carpeta) 
                   if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        print(f"   {categoria}: {len(archivos)} imágenes encontradas")
        
        for archivo in archivos:
            try:
                # Cargar imagen
                img_path = os.path.join(carpeta, archivo)
                img = Image.open(img_path)
                
                # Redimensionar a tamaño fijo
                img = img.resize((100, 100))
                
                # Convertir a array y normalizar
                img_array = np.array(img) / 255.0
                
                # Si es escala de grises, convertir a RGB
                if len(img_array.shape) == 2:
                    img_array = np.stack([img_array]*3, axis=-1)
                elif img_array.shape[2] == 4:  # RGBA
                    img_array = img_array[:,:,:3]
                
                datos.append(img_array)
                etiquetas.append(idx)  # 0=sanas, 1=enfermas
                
            except Exception as e:
                print(f"   Error con {archivo}: {e}")
    
    if len(datos) == 0:
        print("❌ ERROR: No se encontraron imágenes.")
        print("   Asegúrate de que:")
        print("   1. Existe la carpeta 'imagenes/'")
        print("   2. Dentro hay carpetas 'sanas/' y 'enfermas/'")
        print("   3. Hay imágenes .jpg o .png en esas carpetas")
        return None, None
    
    print(f"✅ Total: {len(datos)} imágenes preparadas")
    return np.array(datos), np.array(etiquetas)

# ============ PARTE 2: AUMENTAR DATOS ============
def aumentar_datos(X, y, factor=5):
    """Aumenta el dataset con transformaciones simples"""
    print(f"🔄 PASO 2: Aumentando datos (x{factor})...")
    
    X_aug = []
    y_aug = []
    
    for img, label in zip(X, y):
        # Guardar original
        X_aug.append(img)
        y_aug.append(label)
        
        # Crear versiones aumentadas
        for i in range(factor - 1):
            img_aug = img.copy()
            
            # Aplicar transformaciones aleatorias
            if random.random() > 0.5:
                # Voltear horizontal
                img_aug = np.fliplr(img_aug)
            
            if random.random() > 0.5:
                # Rotar ligeramente
                angle = random.uniform(-20, 20)
                from scipy.ndimage import rotate
                img_aug = rotate(img_aug, angle, reshape=False, mode='reflect')
            
            if random.random() > 0.5:
                # Cambiar brillo
                img_aug = np.clip(img_aug * random.uniform(0.8, 1.2), 0, 1)
            
            X_aug.append(img_aug)
            y_aug.append(label)
    
    print(f"✅ Dataset aumentado: {len(X_aug)} imágenes")
    return np.array(X_aug), np.array(y_aug)

# ============ PARTE 3: MODELO SIMPLE ============
print("\n🧠 PASO 3: Creando modelo de IA...")

# Intentamos usar TensorFlow, si no funciona usamos un modelo más simple
try:
    import tensorflow as tf
    from tensorflow import keras
    
    print("✅ TensorFlow cargado correctamente")
    
    def crear_modelo_tf():
        """Crea un modelo CNN simple con TensorFlow"""
        model = keras.Sequential([
            keras.layers.Input(shape=(100, 100, 3)),
            
            # Capas convolucionales
            keras.layers.Conv2D(32, (3, 3), activation='relu'),
            keras.layers.MaxPooling2D(2, 2),
            keras.layers.Dropout(0.25),
            
            keras.layers.Conv2D(64, (3, 3), activation='relu'),
            keras.layers.MaxPooling2D(2, 2),
            keras.layers.Dropout(0.25),
            
            # Aplanar y capas densas
            keras.layers.Flatten(),
            keras.layers.Dense(128, activation='relu'),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(2, activation='softmax')  # 2 clases: sana/enferma
        ])
        
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    usar_tensorflow = True
    
except ImportError:
    print("⚠️ TensorFlow no está disponible, usando modelo más simple...")
    
    def crear_modelo_simple():
        """Modelo simple sin TensorFlow"""
        from sklearn.ensemble import RandomForestClassifier
        
        return RandomForestClassifier(n_estimators=100, random_state=42)
    
    usar_tensorflow = False

# ============ PARTE 4: ENTRENAR ============
def entrenar_modelo():
    """Función principal de entrenamiento"""
    print("\n🎯 INICIANDO ENTRENAMIENTO...")
    
    # 1. Preparar datos
    X, y = preparar_datos()
    if X is None:
        return None
    
    # 2. Aumentar datos (especialmente importante con solo 30 imágenes)
    X, y = aumentar_datos(X, y, factor=10)  # x10 aumento
    
    # 3. Dividir en entrenamiento y prueba
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"   Entrenamiento: {len(X_train)} imágenes")
    print(f"   Prueba: {len(X_test)} imágenes")
    
    # 4. Crear y entrenar modelo
    if usar_tensorflow:
        print("   Usando TensorFlow (CNN)...")
        model = crear_modelo_tf()
        
        # Entrenar
        history = model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=30,
            batch_size=8,
            verbose=1
        )
        
        # Evaluar
        loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
        print(f"\n📊 RESULTADOS:")
        print(f"   Precisión en prueba: {accuracy:.2%}")
        
        # Guardar modelo
        model.save('modelo_entrenado.h5')
        print(f"   Modelo guardado: 'modelo_entrenado.h5'")
        
        return model
        
    else:
        print("   Usando RandomForest (sin TensorFlow)...")
        
        # Para RandomForest, necesitamos aplanar las imágenes
        X_train_flat = X_train.reshape(X_train.shape[0], -1)
        X_test_flat = X_test.reshape(X_test.shape[0], -1)
        
        model = crear_modelo_simple()
        model.fit(X_train_flat, y_train)
        
        # Evaluar
        y_pred = model.predict(X_test_flat)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"\n📊 RESULTADOS:")
        print(f"   Precisión en prueba: {accuracy:.2%}")
        
        # Guardar modelo
        joblib.dump(model, 'modelo_entrenado.pkl')
        print(f"   Modelo guardado: 'modelo_entrenado.pkl'")
        
        return model

# ============ PARTE 5: PROBAR ============
def probar_modelo(model, image_path=None):
    """Prueba el modelo con una imagen"""
    print("\n🔍 PROBANDO MODELO...")
    
    if image_path is None:
        # Usar una imagen de prueba si no se especifica
        if os.path.exists("imagenes/sanas/") and os.listdir("imagenes/sanas/"):
            image_path = os.path.join("imagenes/sanas/", os.listdir("imagenes/sanas/")[0])
        elif os.path.exists("imagenes/enfermas/") and os.listdir("imagenes/enfermas/"):
            image_path = os.path.join("imagenes/enfermas/", os.listdir("imagenes/enfermas/")[0])
        else:
            print("❌ No hay imágenes para probar")
            return
    
    try:
        # Cargar y preparar imagen
        img = Image.open(image_path)
        img = img.resize((100, 100))
        img_array = np.array(img) / 255.0
        
        if len(img_array.shape) == 2:
            img_array = np.stack([img_array]*3, axis=-1)
        elif img_array.shape[2] == 4:
            img_array = img_array[:,:,:3]
        
        # Preparar para predicción
        if usar_tensorflow:
            # Para TensorFlow
            img_array = np.expand_dims(img_array, axis=0)
            prediccion = model.predict(img_array, verbose=0)[0]
            prob_sana = prediccion[0]
            prob_enferma = prediccion[1]
        else:
            # Para RandomForest
            img_flat = img_array.reshape(1, -1)
            prob_sana = model.predict_proba(img_flat)[0][0]
            prob_enferma = model.predict_proba(img_flat)[0][1]
        
        # Mostrar resultados
        print(f"\n📈 RESULTADO PARA: {os.path.basename(image_path)}")
        print(f"   Probabilidad SANO: {prob_sana:.1%}")
        print(f"   Probabilidad ENFERMO: {prob_enferma:.1%}")
        
        if prob_sana > prob_enferma:
            print(f"   📗 DIAGNÓSTICO: SANO ({prob_sana:.1%} de confianza)")
        else:
            print(f"   📕 DIAGNÓSTICO: ENFERMO ({prob_enferma:.1%} de confianza)")
        
        # Mostrar imagen
        plt.figure(figsize=(6, 6))
        plt.imshow(img)
        plt.title(f"SANO: {prob_sana:.1%} | ENFERMO: {prob_enferma:.1%}")
        plt.axis('off')
        plt.show()
        
    except Exception as e:
        print(f"❌ Error al probar: {e}")

# ============ PARTE 6: INTERFAZ SIMPLE ============
def interfaz_simple():
    """Interfaz de texto simple"""
    print("\n" + "="*50)
    print("       SISTEMA DE DIAGNÓSTICO DE VIÑAS IA")
    print("="*50)
    
    while True:
        print("\nOPCIONES:")
        print("1. Entrenar modelo desde cero")
        print("2. Probar con imagen existente")
        print("3. Probar con nueva imagen")
        print("4. Salir")
        
        opcion = input("\nElige una opción (1-4): ").strip()
        
        if opcion == "1":
            print("\n" + "-"*50)
            model = entrenar_modelo()
            if model is not None:
                input("\nPresiona Enter para continuar...")
        
        elif opcion == "2":
            if os.path.exists('modelo_entrenado.h5') or os.path.exists('modelo_entrenado.pkl'):
                # Cargar modelo existente
                if usar_tensorflow and os.path.exists('modelo_entrenado.h5'):
                    model = keras.models.load_model('modelo_entrenado.h5')
                elif not usar_tensorflow and os.path.exists('modelo_entrenado.pkl'):
                    model = joblib.load('modelo_entrenado.pkl')
                else:
                    print("❌ Modelo no encontrado. Primero entrena el modelo.")
                    continue
                
                probar_modelo(model)
            else:
                print("❌ Primero necesitas entrenar el modelo (Opción 1)")
        
        elif opcion == "3":
            if os.path.exists('modelo_entrenado.h5') or os.path.exists('modelo_entrenado.pkl'):
                # Cargar modelo
                if usar_tensorflow and os.path.exists('modelo_entrenado.h5'):
                    model = keras.models.load_model('modelo_entrenado.h5')
                elif not usar_tensorflow and os.path.exists('modelo_entrenado.pkl'):
                    model = joblib.load('modelo_entrenado.pkl')
                else:
                    print("❌ Modelo no encontrado.")
                    continue
                
                # Pedir ruta de imagen
                ruta = input("Ruta de la imagen a analizar: ").strip()
                if os.path.exists(ruta):
                    probar_modelo(model, ruta)
                else:
                    print("❌ La imagen no existe")
            else:
                print("❌ Primero necesitas entrenar el modelo (Opción 1)")
        
        elif opcion == "4":
            print("\n👋 ¡Hasta luego!")
            break
        
        else:
            print("❌ Opción inválida")

# ============ PROGRAMA PRINCIPAL ============
if __name__ == "__main__":
    print("\n" + "✨"*50)
    print("✨   BIENVENIDO A LA IA PARA DIAGNÓSTICO DE VIÑAS   ✨")
    print("✨"*50)
    
    print("\n📋 INSTRUCCIONES RÁPIDAS:")
    print("1. Asegúrate de tener la carpeta 'imagenes/'")
    print("2. Dentro, carpetas 'sanas/' y 'enfermas/'")
    print("3. Pon tus 30 imágenes en las carpetas correspondientes")
    print("4. Ejecuta este programa")
    
    # Verificar estructura
    if not os.path.exists("imagenes/"):
        print("\n⚠️  No encuentro la carpeta 'imagenes/'")
        crear = input("¿Crear estructura de carpetas? (s/n): ")
        if crear.lower() == 's':
            os.makedirs("imagenes/sanas", exist_ok=True)
            os.makedirs("imagenes/enfermas", exist_ok=True)
            print("✅ Carpetas creadas:")
            print("   - imagenes/sanas/")
            print("   - imagenes/enfermas/")
            print("\n⚠️  Ahora pon tus imágenes en esas carpetas y vuelve a ejecutar")
            input("Presiona Enter para salir...")
            exit()
    
    # Iniciar interfaz
    interfaz_simple()