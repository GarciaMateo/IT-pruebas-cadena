from torchvggish import vggish
import librosa
import numpy as np
import torch
import pandas as pd
import os
from pathlib import Path

def process_audio_vggish_simple(audio_path):
    """Versión simplificada del procesamiento VGGish"""
    # Cargar audio a 16kHz mono
    y, sr = librosa.load(audio_path, sr=16000, mono=True)
    
    # Parámetros VGGish
    window_length = int(0.025 * sr)  # 25ms
    hop_length = int(0.010 * sr)     # 10ms
    
    # STFT
    stft = librosa.stft(y, n_fft=512, hop_length=hop_length, 
                       win_length=window_length, window='hann')
    magnitude_spectrogram = np.abs(stft)
    
    # Mel spectrogram
    mel_spectrogram = librosa.feature.melspectrogram(
        S=magnitude_spectrogram**2, sr=sr, n_mels=64, 
        fmin=125.0, fmax=7500.0, htk=True)
    
    # Log estabilizado
    log_mel_spectrogram = np.log(mel_spectrogram + 0.01)
    
    # Enmarcar en ventanas de 0.96s (96 frames)
    frames_per_example = 96
    total_frames = log_mel_spectrogram.shape[1]
    num_examples = total_frames // frames_per_example
    
    if num_examples == 0:
        # Audio muy corto, rellenar
        while log_mel_spectrogram.shape[1] < frames_per_example:
            log_mel_spectrogram = np.concatenate([log_mel_spectrogram, log_mel_spectrogram], axis=1)
        total_frames = log_mel_spectrogram.shape[1]
        num_examples = total_frames // frames_per_example
    
    # Crear ejemplos
    examples = []
    for i in range(num_examples):
        start_frame = i * frames_per_example
        end_frame = start_frame + frames_per_example
        example = log_mel_spectrogram[:, start_frame:end_frame]
        examples.append(example)
    
    # Convertir a tensor con formato correcto
    examples_tensor = torch.tensor(np.array(examples), dtype=torch.float32)
    examples_tensor = examples_tensor.unsqueeze(1)  # [num_examples, 1, 64, 96]
    
    return examples_tensor

def process_audio_batch(audio_files, model, batch_size=5):
    """Procesa un lote de archivos de audio"""
    ventanas_data = []
    mean_data = []
    
    for i, audio_file in enumerate(audio_files):
        print(f"  Procesando {i+1}/{len(audio_files)}: {audio_file.name}")
        
        try:
            # Procesar audio
            examples = process_audio_vggish_simple(str(audio_file))
            
            # Generar embeddings
            with torch.no_grad():
                embeddings = model.forward(examples)
            
            embeddings_np = embeddings.numpy()
            
            # Datos de ventanas temporales
            for j, embedding in enumerate(embeddings_np):
                row = {'archivo': audio_file.name, 'ventana': j}
                for k, val in enumerate(embedding):
                    row[f'emb_{k:03d}'] = val
                ventanas_data.append(row)
            
            # Mean pooling para embedding único del archivo
            mean_embedding = np.mean(embeddings_np, axis=0)
            row_mean = {'archivo': audio_file.name}
            for k, val in enumerate(mean_embedding):
                row_mean[f'emb_{k:03d}'] = val
            mean_data.append(row_mean)
            
        except Exception as e:
            print(f"    Error procesando {audio_file.name}: {e}")
            continue
    
    return ventanas_data, mean_data

def save_to_excel(data, filename, mode='append'):
    """Guarda datos en Excel, agregando si el archivo existe"""
    df = pd.DataFrame(data)
    
    if mode == 'append' and os.path.exists(filename):
        # Agregar al archivo existente
        with pd.ExcelWriter(filename, mode='a', if_sheet_exists='overlay', engine='openpyxl') as writer:
            existing_df = pd.read_excel(filename)
            combined_df = pd.concat([existing_df, df], ignore_index=True)
            combined_df.to_excel(writer, index=False, sheet_name='Sheet1')
    else:
        # Crear archivo nuevo
        df.to_excel(filename, index=False)

def main():
    """Pipeline principal"""
    
    # Configuración
    audio_folder = "Audios Cadena Con Denoising"  # Carpeta con archivos MP3
    batch_size = 5  # Archivos por lote
    
    output_ventanas = "Denoising_embeddings_ventanas.xlsx"
    output_mean = "Denoising_embeddings_mean.xlsx"

    # Eliminar archivos de salida si existen (para empezar limpio)
    for file in [output_ventanas, output_mean]:
        if os.path.exists(file):
            os.remove(file)
            print(f"Archivo anterior eliminado: {file}")
    
    # Inicializar modelo VGGish
    print("Inicializando modelo VGGish...")
    model = vggish()
    model.eval()
    print("Modelo listo.\n")
    
    # Obtener lista de archivos MP3
    audio_path = Path(audio_folder)
    mp3_files = list(audio_path.glob("*.mp3"))
    total_files = len(mp3_files)
    
    print(f"Encontrados {total_files} archivos MP3 en {audio_folder}/")
    print(f"Procesando en lotes de {batch_size} archivos...\n")
    
    # Procesar por lotes
    for i in range(0, total_files, batch_size):
        batch_files = mp3_files[i:i+batch_size]
        batch_num = (i // batch_size) + 1
        total_batches = (total_files + batch_size - 1) // batch_size
        
        print(f"=== LOTE {batch_num}/{total_batches} ===")
        
        # Procesar lote
        ventanas_data, mean_data = process_audio_batch(batch_files, model, batch_size)
        
        # Guardar resultados
        if ventanas_data:
            save_to_excel(ventanas_data, output_ventanas, mode='append')
            print(f"  Guardadas {len(ventanas_data)} ventanas en {output_ventanas}")
        
        if mean_data:
            save_to_excel(mean_data, output_mean, mode='append')
            print(f"  Guardados {len(mean_data)} embeddings mean en {output_mean}")
        
        print(f"  Lote {batch_num} completado.\n")
    
    print("="*50)
    print("PROCESAMIENTO COMPLETADO")
    print(f"Resultados guardados en:")
    print(f"  - {output_ventanas}: Embeddings por ventana temporal")
    print(f"  - {output_mean}: Embeddings mean pooling por archivo")

if __name__ == "__main__":
    main()
