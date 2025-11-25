# Real-Time Video Segmentation with SAM2 (Vibe Coded)

Sistema de segmentación de video en tiempo real usando SAM2 para detectar y segmentar rostros desde una cámara USB con aceleración GPU.

## 🎯 Características

- ✅ **Detección de rostros en tiempo real** usando Haar Cascades de OpenCV
- ✅ **Segmentación precisa con SAM2** (Segment Anything Model 2)
- ✅ **Aceleración GPU** con CUDA para máximo rendimiento
- ✅ **Visualización en tiempo real** con máscaras de segmentación y bounding boxes
- ✅ **Soporte multi-rostro** con colores diferenciados
- ✅ **Contador de FPS** para monitoreo de rendimiento

## 📋 Requisitos del Sistema

- **Python**: 3.10+
- **GPU**: NVIDIA con soporte CUDA (recomendado para tiempo real)
- **Cámara**: Webcam USB o cámara integrada
- **Sistema Operativo**: Linux (probado en Ubuntu)

## 🔧 Instalación

### Opción 1: Usar entorno existente (dog_muffin_env)

Si ya tienes el entorno `dog_muffin_env` configurado:

```bash
conda activate dog_muffin_env
cd /home/brazinger/Documents/sam2_vision
```

### Opción 2: Crear nuevo entorno

```bash
# Crear entorno conda
conda create -n sam2_vision python=3.10 -y
conda activate sam2_vision

# Instalar PyTorch con CUDA
conda install pytorch torchvision pytorch-cuda=12.4 -c pytorch -c nvidia -y

# Instalar dependencias
pip install -r requirements.txt
```

## 🚀 Uso

### Ejecución básica

```bash
conda activate dog_muffin_env
python main.py
```

### Controles

- **ESPACIO**: Pausar/Reanudar
- **Q** o **ESC**: Salir

### Primera ejecución

En la primera ejecución, SAM2 descargará automáticamente el modelo configurado (~40MB para el modelo small). Esto puede tomar unos minutos dependiendo de tu conexión.

## ⚙️ Configuración

Edita `config.py` para personalizar el comportamiento:

### Configuración de Cámara

```python
CAMERA_CONFIG = {
    'device_id': 0,      # Cambiar si tienes múltiples cámaras
    'width': 640,        # Resolución
    'height': 480,
    'fps': 30,
}
```

### Configuración de SAM2

```python
SAM2_CONFIG = {
    'model_cfg': 'sam2_hiera_s.yaml',  # Opciones: _t, _s, _b+, _l
    'use_half_precision': True,         # FP16 para mejor rendimiento
}
```

Modelos disponibles:

- `sam2_hiera_t.yaml`: Tiny (más rápido, menor precisión)
- `sam2_hiera_s.yaml`: Small (balanceado) ⭐ **Recomendado**
- `sam2_hiera_b+.yaml`: Base Plus (más preciso, más lento)
- `sam2_hiera_l.yaml`: Large (máxima precisión, requiere más GPU)

### Configuración de Visualización

```python
VISUALIZATION_CONFIG = {
    'mask_alpha': 0.5,        # Transparencia de máscaras (0-1)
    'bbox_color': (0, 255, 0),  # Color de bounding boxes
    'show_fps': True,         # Mostrar contador FPS
}
```

## 📁 Estructura del Proyecto

```
sam2_vision/
├── main.py              # Aplicación principal
├── config.py            # Configuración centralizada
├── face_detector.py     # Módulo de detección de rostros
├── sam2_segmenter.py    # Wrapper de SAM2
├── visualizer.py        # Utilidades de visualización
├── requirements.txt     # Dependencias
└── README.md           # Esta documentación
```

## 🐛 Troubleshooting

### Error: "No camera detected"

```bash
# Verificar cámaras disponibles
ls /dev/video*

# Probar diferentes IDs en config.py
CAMERA_CONFIG['device_id'] = 0  # Probar 0, 1, 2, etc.
```

### Error: "CUDA out of memory"

Opciones:

1. Usar modelo más pequeño: `sam2_hiera_t.yaml`
2. Reducir resolución de cámara en `config.py`
3. Limitar número de rostros: `PERFORMANCE_CONFIG['max_faces'] = 2`

### Bajo rendimiento (FPS < 10)

1. Verificar que estás usando GPU:

   ```bash
   python -c "import torch; print(torch.cuda.is_available())"
   ```

2. Activar FP16:

   ```python
   SAM2_CONFIG['use_half_precision'] = True
   ```

3. Procesar menos frames:

   ```python
   PERFORMANCE_CONFIG['skip_frames'] = 1  # Procesar 1 de cada 2 frames
   ```

### Error al cargar SAM2

Si SAM2 no puede cargar el modelo:

```bash
# Verificar instalación
conda activate dog_muffin_env
python -c "from sam2.build_sam import build_sam2; print('SAM2 OK')"
```

## 🎨 Personalización

### Cambiar colores de máscaras

Edita `COLOR_PALETTE` en `config.py`:

```python
COLOR_PALETTE = [
    (255, 0, 0),      # Azul
    (0, 255, 0),      # Verde
    (0, 0, 255),      # Rojo
    # Agregar más colores...
]
```

### Usar otro detector de rostros

Puedes reemplazar `FaceDetector` en `face_detector.py` con:

- MediaPipe Face Detection
- MTCNN
- RetinaFace
- YOLO Face

Solo asegúrate de que el método `detect()` retorne bounding boxes en formato `(x, y, w, h)`.

## 📊 Rendimiento Esperado

Con GPU NVIDIA (ej. RTX 3060):

- **Modelo Tiny**: ~40-50 FPS
- **Modelo Small**: ~25-35 FPS
- **Modelo Base+**: ~15-20 FPS
- **Modelo Large**: ~8-12 FPS

Sin GPU (CPU):

- **Modelo Tiny**: ~5-8 FPS
- **Modelo Small**: ~2-4 FPS

## 📝 Licencia

Este proyecto usa:

- **SAM2**: Apache 2.0 License (Meta)
- **OpenCV**: Apache 2.0 License

## 🙏 Créditos

- [SAM2 (Segment Anything Model 2)](https://github.com/facebookresearch/segment-anything-2) por Meta AI
- [OpenCV](https://opencv.org/) para procesamiento de video y detección de rostros
