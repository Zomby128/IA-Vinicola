import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import os

class SistemaHibrido:
    def __init__(self):
        # CNN para análisis visual
        self.cnn_model = None
        
        # Sistema experto simbólico
        self.reglas_expertas = {
            'sana': ['color_verde_vivo', 'textura_uniforme', 'sin_manchas'],
            'mildiu': ['manchas_amarillas', 'envés_velloso', 'humedad_alta'],
            'oidio': ['polvo_blanco', 'hojas_retorcidas', 'temperatura_media'],
            'podredumbre': ['manchas_negras', 'bordes_marchitos', 'exceso_humedad']
        }
    
    def construir_cnn(self, num_classes=2):
        """Construye modelo CNN con Transfer Learning"""
        base_model = EfficientNetB0(
            weights='imagenet',
            include_top=False,
            input_shape=(224, 224, 3)
        )
        
        # Congelar capas base
        base_model.trainable = False
        
        model = keras.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
        )
        
        self.cnn_model = model
        return model
    
    def cargar_datos(self, data_dir, batch_size=32):
        """Carga y prepara datos aumentados"""
        datagen = ImageDataGenerator(
            rescale=1./255,
            validation_split=0.2
        )
        
        train_generator = datagen.flow_from_directory(
            data_dir,
            target_size=(224, 224),
            batch_size=batch_size,
            class_mode='categorical',
            subset='training'
        )
        
        val_generator = datagen.flow_from_directory(
            data_dir,
            target_size=(224, 224),
            batch_size=batch_size,
            class_mode='categorical',
            subset='validation'
        )
        
        return train_generator, val_generator
    
    def entrenar_modelo(self, train_gen, val_gen, epochs=50):
        """Entrena el modelo CNN"""
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.2,
                patience=5,
                min_lr=0.00001
            )
        ]
        
        history = self.cnn_model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=epochs,
            callbacks=callbacks
        )
        
        return history
    
    def evaluar_modelo(self, val_gen):
        """Evalúa el modelo entrenado"""
        results = self.cnn_model.evaluate(val_gen)
        print(f"Pérdida: {results[0]:.4f}")
        print(f"Precisión: {results[1]:.4f}")
        
        # Predicciones
        val_gen.reset()
        predictions = self.cnn_model.predict(val_gen)
        y_pred = np.argmax(predictions, axis=1)
        y_true = val_gen.classes
        
        # Reporte de clasificación
        print("\n" + "="*50)
        print("REPORTE DE CLASIFICACIÓN")
        print("="*50)
        
        class_names = list(val_gen.class_indices.keys())
        print(classification_report(y_true, y_pred, target_names=class_names))
        
        # Matriz de confusión
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Matriz de Confusión')
        plt.xlabel('Predicción')
        plt.ylabel('Real')
        plt.tight_layout()
        plt.savefig('matriz_confusion.png')
        plt.show()
    
    def aplicar_reglas_expertas(self, prediccion_cnn, caracteristicas_extra):
        """
        Sistema híbrido: combina CNN con reglas expertas
        """
        # Predicción CNN (probabilidades)
        prob_sana = prediccion_cnn[0]
        prob_enferma = prediccion_cnn[1]
        
        # Aplicar reglas expertas
        confianza_final = {
            'sana': prob_sana,
            'enferma': prob_enferma,
            'diagnostico_final': None,
            'confianza': 0,
            'recomendacion': ''
        }
        
        # Lógica de fusión
        if prob_enferma > 0.7:
            confianza_final['diagnostico_final'] = 'ENFERMA'
            confianza_final['confianza'] = prob_enferma
            
            # Identificar tipo específico basado en características
            if 'manchas_amarillas' in caracteristicas_extra:
                confianza_final['recomendacion'] = 'Posible mildiu. Aplicar fungicida sistémico.'
            elif 'polvo_blanco' in caracteristicas_extra:
                confianza_final['recomendacion'] = 'Posible oídio. Aplicar azufre micronizado.'
            else:
                confianza_final['recomendacion'] = 'Enfermedad detectada. Consultar especialista.'
        
        elif prob_sana > 0.6:
            confianza_final['diagnostico_final'] = 'SANA'
            confianza_final['confianza'] = prob_sana
            confianza_final['recomendacion'] = 'Planta en buen estado. Continuar cuidado preventivo.'
        
        else:
            confianza_final['diagnostico_final'] = 'INDETERMINADO'
            confianza_final['confianza'] = max(prob_sana, prob_enferma)
            confianza_final['recomendacion'] = 'Se necesita análisis adicional. Tomar más imágenes.'
        
        return confianza_final
    
    def guardar_modelo(self, path='modelos/entrenados/modelo_viña.h5'):
        """Guarda el modelo entrenado"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.cnn_model.save(path)
        print(f"Modelo guardado en: {path}")

# Ejecutar entrenamiento
if __name__ == "__main__":
    sistema = SistemaHibrido()
    
    # 1. Construir modelo
    print("Construyendo modelo CNN...")
    sistema.construir_cnn(num_classes=2)
    sistema.cnn_model.summary()
    
    # 2. Cargar datos
    print("\nCargando datos...")
    train_gen, val_gen = sistema.cargar_datos("datos/aumentadas")
    
    # 3. Entrenar
    print("\nEntrenando modelo...")
    history = sistema.entrenar_modelo(train_gen, val_gen, epochs=30)
    
    # 4. Evaluar
    print("\nEvaluando modelo...")
    sistema.evaluar_modelo(val_gen)
    
    # 5. Guardar
    sistema.guardar_modelo()
    
    print("\n✅ Entrenamiento completado!")