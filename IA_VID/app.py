import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import threading
from predecir import DiagnosticadorViña
import os

class AppDiagnosticoViña:
    def __init__(self, root):
        self.root = root
        self.root.title("Diagnóstico Inteligente de Viñedos")
        self.root.geometry("600x500")
        
        # Inicializar diagnosticador
        self.diagnosticador = DiagnosticadorViña()
        
        # Configurar interfaz
        self.setup_ui()
    
    def setup_ui(self):
        """Configura la interfaz gráfica"""
        # Título
        title_label = tk.Label(
            self.root,
            text="Sistema de Diagnóstico IA para Viñedos",
            font=("Arial", 16, "bold"),
            fg="green"
        )
        title_label.pack(pady=20)
        
        # Frame para botones
        button_frame = tk.Frame(self.root)
        button_frame.pack(pady=20)
        
        # Botón para cargar imagen
        self.btn_cargar = tk.Button(
            button_frame,
            text="📷 Cargar Imagen",
            command=self.cargar_imagen,
            font=("Arial", 12),
            bg="#4CAF50",
            fg="white",
            padx=20,
            pady=10
        )
        self.btn_cargar.pack(side=tk.LEFT, padx=10)
        
        # Botón para analizar
        self.btn_analizar = tk.Button(
            button_frame,
            text="🔍 Analizar",
            command=self.analizar_imagen,
            font=("Arial", 12),
            bg="#2196F3",
            fg="white",
            padx=20,
            pady=10,
            state=tk.DISABLED
        )
        self.btn_analizar.pack(side=tk.LEFT, padx=10)
        
        # Etiqueta para nombre de archivo
        self.file_label = tk.Label(
            self.root,
            text="No hay imagen cargada",
            font=("Arial", 10),
            fg="gray"
        )
        self.file_label.pack(pady=10)
        
        # Progress bar
        self.progress = ttk.Progressbar(
            self.root,
            mode='indeterminate',
            length=400
        )
        self.progress.pack(pady=10)
        
        # Frame para resultados
        result_frame = tk.LabelFrame(
            self.root,
            text="Resultados del Diagnóstico",
            font=("Arial", 12, "bold"),
            padx=20,
            pady=20
        )
        result_frame.pack(pady=20, padx=20, fill=tk.BOTH, expand=True)
        
        # Texto de resultados
        self.result_text = tk.Text(
            result_frame,
            height=10,
            width=50,
            font=("Courier", 10)
        )
        self.result_text.pack(fill=tk.BOTH, expand=True)
        
        # Configurar scrollbar
        scrollbar = tk.Scrollbar(result_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.result_text.config(yscrollcommand=scrollbar.set)
        scrollbar.config(command=self.result_text.yview)
    
    def cargar_imagen(self):
        """Carga una imagen para análisis"""
        file_path = filedialog.askopenfilename(
            title="Seleccionar imagen",
            filetypes=[
                ("Imágenes", "*.jpg *.jpeg *.png *.bmp"),
                ("Todos los archivos", "*.*")
            ]
        )
        
        if file_path:
            self.current_image = file_path
            self.file_label.config(
                text=f"📁 {os.path.basename(file_path)}",
                fg="blue"
            )
            self.btn_analizar.config(state=tk.NORMAL)
    
    def analizar_imagen(self):
        """Ejecuta el análisis en un hilo separado"""
        if not hasattr(self, 'current_image'):
            messagebox.showwarning("Advertencia", "Primero carga una imagen")
            return
        
        # Iniciar progreso
        self.progress.start()
        self.btn_analizar.config(state=tk.DISABLED)
        self.btn_cargar.config(state=tk.DISABLED)
        
        # Limpiar resultados anteriores
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(tk.END, "Analizando imagen...\nPor favor espera.\n")
        
        # Ejecutar en hilo separado para no bloquear UI
        thread = threading.Thread(target=self.realizar_analisis)
        thread.start()
    
    def realizar_analisis(self):
        """Realiza el análisis de la imagen"""
        try:
            resultado = self.diagnosticador.diagnosticar(self.current_image)
            
            # Actualizar UI en el hilo principal
            self.root.after(0, self.mostrar_resultados, resultado)
            
        except Exception as e:
            error_msg = f"Error en el análisis: {str(e)}"
            self.root.after(0, self.mostrar_error, error_msg)
        
        finally:
            # Detener progreso y habilitar botones
            self.root.after(0, self.finalizar_analisis)
    
    def mostrar_resultados(self, resultado):
        """Muestra los resultados en la interfaz"""
        self.result_text.delete(1.0, tk.END)
        
        # Mostrar resultados formateados
        self.result_text.insert(tk.END, "="*50 + "\n")
        self.result_text.insert(tk.END, "DIAGNÓSTICO INTELIGENTE\n")
        self.result_text.insert(tk.END, "="*50 + "\n\n")
        
        info = [
            f"📋 Diagnóstico Final: {resultado.get('diagnostico_final', 'N/A')}",
            f"🦠 Enfermedad: {resultado.get('enfermedad_especifica', 'N/A')}",
            f"📊 Confianza: {resultado.get('confianza', 0)*100:.1f}%",
            f"💊 Recomendación: {resultado.get('recomendacion', 'N/A')}",
            f"✅ Probabilidad Sana: {resultado.get('probabilidad_sana', 0)*100:.1f}%",
            f"⚠️  Probabilidad Enferma: {resultado.get('probabilidad_enferma', 0)*100:.1f}%",
            f"🔍 Características: {', '.join(resultado.get('caracteristicas_detectadas', []))}",
            f"📅 Fecha: {resultado.get('fecha', 'N/A')}"
        ]
        
        for item in info:
            self.result_text.insert(tk.END, item + "\n")
        
        # Color basado en diagnóstico
        if resultado.get('diagnostico_final') == 'SANA':
            self.result_text.tag_configure("verde", foreground="green")
            self.result_text.insert(tk.END, "\n✅ PLANTA EN BUEN ESTADO\n", "verde")
        elif resultado.get('diagnostico_final') == 'ENFERMA':
            self.result_text.tag_configure("rojo", foreground="red")
            self.result_text.insert(tk.END, "\n⚠️  SE REQUIERE INTERVENCIÓN\n", "rojo")
    
    def mostrar_error(self, error_msg):
        """Muestra un mensaje de error"""
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(tk.END, f"❌ ERROR:\n{error_msg}")
    
    def finalizar_analisis(self):
        """Limpia la UI después del análisis"""
        self.progress.stop()
        self.btn_analizar.config(state=tk.NORMAL)
        self.btn_cargar.config(state=tk.NORMAL)

# Ejecutar aplicación
if __name__ == "__main__":
    root = tk.Tk()
    app = AppDiagnosticoViña(root)
    root.mainloop()