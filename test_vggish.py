from torchvggish import vggish
import librosa
import numpy as np
import torch

def process_audio_vggish_spec(audio_path):
    """
    Procesa el audio siguiendo las especificaciones exactas de VGGish:
    - Remuestrea a 16 kHz mono
    - Calcula espectrograma con ventana de 25ms, salto de 10ms, ventana Hann
    - Mapea a 64 mel bins (125-7500 Hz)
    - Aplica log: log(mel-spectrum + 0.01)
    - Enmarca en ventanas de 0.96 segundos (64 mel bands x 96 frames)
    """
    
    # 1. Cargar audio y remuestrear a 16 kHz mono
    print("1. Cargando y remuestreando audio a 16 kHz mono...")
    y, sr = librosa.load(audio_path, sr=16000, mono=True)
    print(f"   Audio cargado: {len(y)} samples, {sr} Hz")
    
    # 2. Parámetros para el espectrograma
    # Ventana de 25ms a 16kHz = 25/1000 * 16000 = 400 samples
    # Salto de 10ms a 16kHz = 10/1000 * 16000 = 160 samples
    window_length = int(0.025 * sr)  # 25ms = 400 samples
    hop_length = int(0.010 * sr)     # 10ms = 160 samples
    
    print(f"2. Calculando espectrograma (ventana: {window_length}, salto: {hop_length})...")
    
    # 3. Calcular STFT (Short-Time Fourier Transform)
    stft = librosa.stft(y, 
                       n_fft=512,  # Tamaño de FFT
                       hop_length=hop_length,
                       win_length=window_length,
                       window='hann',
                       center=True,
                       pad_mode='reflect')
    
    # Obtener magnitudes del espectrograma
    magnitude_spectrogram = np.abs(stft)
    print(f"   Espectrograma: {magnitude_spectrogram.shape}")
    
    # 4. Calcular mel spectrogram con 64 mel bins (125-7500 Hz)
    print("3. Calculando mel spectrogram (64 bins, 125-7500 Hz)...")
    mel_spectrogram = librosa.feature.melspectrogram(
        S=magnitude_spectrogram**2,  # Usar el espectrograma de potencia
        sr=sr,
        n_mels=64,
        fmin=125.0,
        fmax=7500.0,
        htk=True  # Usar escala HTK como en VGGish original
    )
    print(f"   Mel spectrogram: {mel_spectrogram.shape}")
    
    # 5. Aplicar log estabilizado: log(mel-spectrum + 0.01)
    print("4. Aplicando log estabilizado...")
    log_mel_spectrogram = np.log(mel_spectrogram + 0.01)
    print(f"   Log mel spectrogram: {log_mel_spectrogram.shape}")
    
    # 6. Enmarcar en ventanas de 0.96 segundos
    # 0.96 segundos = 96 frames de 10ms cada uno
    frames_per_example = 96
    print(f"5. Enmarcando en ejemplos de 0.96s ({frames_per_example} frames)...")
    
    # Número total de frames disponibles
    total_frames = log_mel_spectrogram.shape[1]
    num_examples = total_frames // frames_per_example
    
    if num_examples == 0:
        print(f"   Advertencia: Audio muy corto ({total_frames} frames). Rellenando...")
        # Si el audio es muy corto, repetir hasta tener al menos 96 frames
        while log_mel_spectrogram.shape[1] < frames_per_example:
            log_mel_spectrogram = np.concatenate([log_mel_spectrogram, log_mel_spectrogram], axis=1)
        total_frames = log_mel_spectrogram.shape[1]
        num_examples = total_frames // frames_per_example
    
    # Crear ejemplos de 64 mel bands x 96 frames
    examples = []
    for i in range(num_examples):
        start_frame = i * frames_per_example
        end_frame = start_frame + frames_per_example
        example = log_mel_spectrogram[:, start_frame:end_frame]
        examples.append(example)
    
    print(f"   Generados {len(examples)} ejemplos de {examples[0].shape} cada uno")
    
    # Convertir a tensor de PyTorch con la forma correcta para VGGish
    # VGGish espera: [batch_size, channels=1, height=64, width=96]
    examples_array = np.array(examples)
    examples_tensor = torch.tensor(examples_array, dtype=torch.float32)
    
    # Agregar dimensión de canal (1 canal para escala de grises)
    examples_tensor = examples_tensor.unsqueeze(1)  # [num_examples, 1, 64, 96]
    
    print(f"   Tensor final: {examples_tensor.shape}")
    print(f"   Formato esperado por VGGish: [batch_size, 1, 64, 96]")
    
    return examples_tensor

# Inicializar modelo VGGish
print("Inicializando modelo VGGish...")
embedding_model = vggish()
embedding_model.eval()
print("Modelo inicializado correctamente.\n")

# Ruta del archivo de audio
audio_path = "Original/audio_1_0094.mp3"

print(f"Procesando archivo: {audio_path}")
print("="*50)

# Procesar el archivo de audio con las especificaciones exactas
examples = process_audio_vggish_spec(audio_path)

print("="*50)
print("6. Generando embeddings con VGGish...")
embeddings = embedding_model.forward(examples)

print(f"Embeddings generados con forma: {embeddings.shape}")
print(f"Cada embedding tiene {embeddings.shape[1]} dimensiones")
print("Proceso completado exitosamente.")
