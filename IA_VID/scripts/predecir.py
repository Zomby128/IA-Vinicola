import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
import os
from datetime import datetime

class DiagnosticadorViña:
    def __init__(self, model_path='modelos/entrenados/modelo_viña.h5'):
        """Inicializa el sistema de diagnóstico"""
        # Cargar modelo CNN
        self.cnn_model = keras.models.load_model(model_path)
        
        # Sistema experto simbólico
        self.sistema_experto = SistemaExpertoViña()
        
        # Historial de diagnósticos
        self.historial = []
    
    def preprocesar_imagen(self, image_path, target_size=(224, 224)):
        """Preprocesa imagen para predicción"""
        # Cargar imagen
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"No se pudo cargar la imagen: {image_path}")
        
        # Convertir y redimensionar
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, target_size)
        
        # Normalizar
        img = img.astype('float32') / 255.0
        img = np.expand_dims(img, axis=0)
        
        return img
    
    def extraer_caracteristicas_visuales(self, image_path):
        """Extrae características visuales para sistema experto"""
        img = cv2.imread(image_path)
        img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        
        características = {
            'promedio_color': np.mean(img, axis=(0, 1)),
            'desviacion_color': np.std(img, axis=(0, 1)),
            'brillo_promedio': np.mean(img_hsv[:,:,2]),
            'contorno_hoja': self.detectar_contorno(img),
            'manchas_detectadas': self.detectar_manchas(img),
            'textura': self.analizar_textura(img)
        }
        
        return características
    
    def detectar_contorno(self, img):
        """Detección básica de contorno de hoja"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        
        # Encontrar contornos
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Contorno más grande
            largest_contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest_contour)
            return f'area_{int(area)}'
        
        return 'sin_contorno'
    
    def detectar_manchas(self, img):
        """Detección simple de manchas"""
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        
        # Rangos para detectar manchas amarillas (mildiu)
        amarillo_bajo = np.array([20, 100, 100])
        amarillo_alto = np.array([30, 255, 255])
        mask_amarillo = cv2.inRange(hsv, amarillo_bajo, amarillo_alto)
        
        # Rangos para detectar manchas blancas (oidio)
        blanco_bajo = np.array([0, 0, 200])
        blanco_alto = np.array([180, 30, 255])
        mask_blanco = cv2.inRange(hsv, blanco_bajo, blanco_alto)
        
        manchas = []
        if np.sum(mask_amarillo) > 1000:
            manchas.append('manchas_amarillas')
        if np.sum(mask_blanco) > 1000:
            manchas.append('polvo_blanco')
        
        return manchas
    
    def analizar_textura(self, img):
        """Análisis básico de textura"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Calcular varianza como medida de textura
        varianza = np.var(gray)
        
        if varianza < 100:
            return 'textura_lisa'
        elif varianza < 300:
            return 'textura_normal'
        else:
            return 'textura_aspera'
    
    def diagnosticar(self, image_path):
        """Diagnóstico completo con IA híbrida"""
        try:
            # 1. Preprocesar imagen
            img_array = self.preprocesar_imagen(image_path)
            
            # 2. Predicción CNN
            prediccion_cnn = self.cnn_model.predict(img_array, verbose=0)[0]
            
            # 3. Extraer características para sistema experto
            caracteristicas = self.extraer_caracteristicas_visuales(image_path)
            
            # 4. Aplicar sistema híbrido
            diagnostico = self.sistema_experto.combinar_diagnosticos(
                prediccion_cnn, 
                caracteristicas
            )
            
            # 5. Agregar metadatos
            diagnostico['fecha'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            diagnostico['imagen'] = os.path.basename(image_path)
            
            # 6. Guardar en historial
            self.historial.append(diagnostico)
            
            return diagnostico
            
        except Exception as e:
            return {
                'error': str(e),
                'diagnostico_final': 'ERROR',
                'confianza': 0.0,
                'recomendacion': 'Error en procesamiento'
            }

class SistemaExpertoViña:
    """Sistema experto simbólico para viñedos"""
    
    def __init__(self):
        self.reglas = self.inicializar_reglas()
    
    def inicializar_reglas(self):
        """Define reglas expertas para diagnóstico"""
        return {
            'mildiu': {
                'condiciones': ['manchas_amarillas', 'textura_normal', 'area_media'],
                'confianza_base': 0.8,
                'tratamiento': 'Aplicar fungicida sistémico. Reducir humedad.'
            },
            'oidio': {
                'condiciones': ['polvo_blanco', 'textura_aspera'],
                'confianza_base': 0.75,
                'tratamiento': 'Aplicar azufre micronizado. Mejorar circulación aire.'
            },
            'deficiencia_nutricional': {
                'condiciones': ['color_amarillento', 'textura_lisa'],
                'confianza_base': 0.6,
                'tratamiento': 'Aplicar fertilizante balanceado. Revisar pH suelo.'
            },
            'sana': {
                'condiciones': ['color_verde_vivo', 'textura_normal'],
                'confianza_base': 0.9,
                'tratamiento': 'Continuar cuidados preventivos.'
            }
        }
    
    def combinar_diagnosticos(self, prediccion_cnn, caracteristicas):
        """Combina CNN con sistema experto"""
        # CNN da probabilidades [sana, enferma]
        prob_sana = prediccion_cnn[0]
        prob_enferma = prediccion_cnn[1]
        
        # Evaluar reglas expertas
        evaluacion_experto = self.evaluar_reglas(caracteristicas)
        
        # Fusión híbrida (ponderada)
        if prob_enferma > 0.7:
            diagnostico_final = 'ENFERMA'
            confianza_final = prob_enferma * 0.7 + evaluacion_experto['confianza'] * 0.3
            
            # Identificar tipo específico
            if 'manchas_amarillas' in caracteristicas['manchas_detectadas']:
                enfermedad = 'MILDIU'
                tratamiento = self.reglas['mildiu']['tratamiento']
            elif 'polvo_blanco' in caracteristicas['manchas_detectadas']:
                enfermedad = 'OÍDIO'
                tratamiento = self.reglas['oidio']['tratamiento']
            else:
                enfermedad = 'ENFERMEDAD NO ESPECIFICADA'
                tratamiento = 'Consultar con especialista para diagnóstico preciso.'
        
        elif prob_sana > 0.6:
            diagnostico_final = 'SANA'
            confianza_final = prob_sana * 0.6 + evaluacion_experto['confianza'] * 0.4
            enfermedad = 'NINGUNA'
            tratamiento = self.reglas['sana']['tratamiento']
        
        else:
            diagnostico_final = 'INDETERMINADO'
            confianza_final = 0.5
            enfermedad = 'DESCONOCIDO'
            tratamiento = 'Tomar más imágenes con mejor iluminación.'
        
        return {
            'diagnostico_final': diagnostico_final,
            'enfermedad_especifica': enfermedad,
            'confianza': float(confianza_final),
            'recomendacion': tratamiento,
            'probabilidad_sana': float(prob_sana),
            'probabilidad_enferma': float(prob_enferma),
            'caracteristicas_detectadas': caracteristicas['manchas_detectadas']
        }
    
    def evaluar_reglas(self, caracteristicas):
        """Evalúa reglas expertas basadas en características"""
        mejor_coincidencia = {'enfermedad': None, 'confianza': 0}
        
        for enfermedad, regla in self.reglas.items():
            coincidencias = sum(1 for cond in regla['condiciones'] 
                              if self.verificar_condicion(cond, caracteristicas))
            
            if coincidencias > 0:
                confianza = regla['confianza_base'] * (coincidencias / len(regla['condiciones']))
                
                if confianza > mejor_coincidencia['confianza']:
                    mejor_coincidencia = {
                        'enfermedad': enfermedad,
                        'confianza': confianza
                    }
        
        return mejor_coincidencia
    
    def verificar_condicion(self, condicion, caracteristicas):
        """Verifica una condición específica"""
        if condicion == 'manchas_amarillas':
            return 'manchas_amarillas' in caracteristicas['manchas_detectadas']
        elif condicion == 'polvo_blanco':
            return 'polvo_blanco' in caracteristicas['manchas_detectadas']
        elif condicion == 'color_verde_vivo':
            return caracteristicas['promedio_color'][1] > 100  # Canal verde
        else:
            return False

# Función principal para pruebas
if __name__ == "__main__":
    # Inicializar diagnosticador
    diagnosticador = DiagnosticadorViña()
    
    # Probar con una imagen
    test_image = "test_hoja.jpg"  # Cambiar por tu imagen
    if os.path.exists(test_image):
        resultado = diagnosticador.diagnosticar(test_image)
        
        print("\n" + "="*50)
        print("DIAGNÓSTICO INTELIGENTE DE VIÑA")
        print("="*50)
        
        for key, value in resultado.items():
            if key == 'confianza' or 'probabilidad' in key:
                print(f"{key.replace('_', ' ').title()}: {value*100:.1f}%")
            else:
                print(f"{key.replace('_', ' ').title()}: {value}")
        
        print("="*50)
    else:
        print(f"Coloca una imagen llamada '{test_image}' en la carpeta principal")