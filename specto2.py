import wave
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import struct

filename = r'ctf\result.wav'

def fix_wav_header(filename, output_filename='fixed.wav'):
    """Fix corrupted WAV header"""
    with open(filename, 'rb') as f:
        data = bytearray(f.read())
    
    sample_rate = struct.unpack('<I', data[24:28])[0]
    block_align = struct.unpack('<H', data[32:34])[0]
    correct_byte_rate = sample_rate * block_align
    
    print(f"Fixing header: byte rate {struct.unpack('<I', data[28:32])[0]} -> {correct_byte_rate}")
    data[28:32] = struct.pack('<I', correct_byte_rate)
    
    with open(output_filename, 'wb') as f:
        f.write(data)
    
    return output_filename

def read_wav_raw(filename):
    """Read WAV file using wave module (more forgiving)"""
    try:
        with wave.open(filename, 'rb') as wav:
            framerate = wav.getframerate()
            n_frames = wav.getnframes()
            n_channels = wav.getnchannels()
            sample_width = wav.getsampwidth()
            
            print(f"\n=== WAV FILE INFO ===")
            print(f"Channels: {n_channels}")
            print(f"Sample rate: {framerate} Hz")
            print(f"Sample width: {sample_width} bytes")
            print(f"Duration: {n_frames/framerate:.2f} seconds")
            print(f"Total frames: {n_frames}")
            
            frames = wav.readframes(n_frames)
            
            if sample_width == 2:
                audio_data = np.frombuffer(frames, dtype=np.int16)
            else:
                audio_data = np.frombuffer(frames, dtype=np.uint8)
            
            if n_channels == 2:
                audio_data = audio_data.reshape(-1, 2).mean(axis=1)
            
            return framerate, audio_data.astype(np.float32), n_channels
    except Exception as e:
        print(f"Error reading WAV: {e}")
        return None, None, None

def generate_spectrograms(sample_rate, data):
    """Generate multiple spectrogram views"""
    print(f"\n=== GENERATING SPECTROGRAMS ===")
    
    fig, axes = plt.subplots(3, 2, figsize=(16, 12))
    
    params = [
        {'nperseg': 256, 'noverlap': 128},
        {'nperseg': 512, 'noverlap': 256},
        {'nperseg': 1024, 'noverlap': 512},
        {'nperseg': 2048, 'noverlap': 1024},
        {'nperseg': 4096, 'noverlap': 2048},
        {'nperseg': 8192, 'noverlap': 4096},
    ]
    
    for idx, (ax, param) in enumerate(zip(axes.flat, params)):
        f, t, Sxx = signal.spectrogram(data, sample_rate, **param)
        
        im = ax.pcolormesh(t, f, 10 * np.log10(Sxx + 1e-10), 
                           shading='auto', cmap='hot')
        ax.set_ylabel('Frequency [Hz]')
        ax.set_xlabel('Time [sec]')
        ax.set_title(f'nperseg={param["nperseg"]}')
        ax.set_ylim([0, 20000])
    
    plt.tight_layout()
    plt.savefig('spectrograms_multiple.png', dpi=300, bbox_inches='tight')
    print("✓ Spectrograms saved as 'spectrograms_multiple.png'")
    
    # Also save a single high-quality version
    plt.figure(figsize=(16, 8))
    f, t, Sxx = signal.spectrogram(data, sample_rate, nperseg=2048, noverlap=1024)
    plt.pcolormesh(t, f, 10 * np.log10(Sxx + 1e-10), shading='auto', cmap='hot')
    plt.ylabel('Frequency [Hz]')
    plt.xlabel('Time [sec]')
    plt.title('Spectrogram - Look for hidden text!')
    plt.colorbar(label='Power [dB]')
    plt.ylim([0, 20000])
    plt.savefig('spectrogram_main.png', dpi=300, bbox_inches='tight')
    print("✓ Main spectrogram saved as 'spectrogram_main.png'")

def extract_lsb(filename):
    """Extract LSB data from audio"""
    print(f"\n=== EXTRACTING LSB DATA ===")
    
    with wave.open(filename, 'rb') as wav:
        frames = wav.readframes(wav.getnframes())
        audio_bytes = np.frombuffer(frames, dtype=np.uint8)
    
    print(f"Total audio bytes: {len(audio_bytes)}")
    
    # Extract LSB from each byte
    bits = []
    for byte in audio_bytes:
        bits.append(str(byte & 1))
    
    binary_string = ''.join(bits)
    
    # Convert to bytes
    result = []
    for i in range(0, len(binary_string), 8):
        if i + 8 <= len(binary_string):
            byte_str = binary_string[i:i+8]
            result.append(int(byte_str, 2))
    
    extracted = bytes(result)
    
    # Save to file
    with open('lsb_extracted.bin', 'wb') as f:
        f.write(extracted)
    print(f"✓ LSB data saved as 'lsb_extracted.bin' ({len(extracted)} bytes)")
    
    # Try to decode as text
    try:
        text = extracted.decode('utf-8', errors='ignore')
        
        # Search for flag patterns
        flag_patterns = ['flag{', 'FLAG{', 'ctf{', 'CTF{', 'flag:', 'FLAG:']
        found_flag = False
        
        for pattern in flag_patterns:
            if pattern in text:
                found_flag = True
                idx = text.index(pattern)
                print(f"\n🚩 FOUND FLAG PATTERN '{pattern}':")
                print(text[max(0, idx-20):min(len(text), idx+150)])
        
        if not found_flag:
            print("\nFirst 500 chars of extracted text:")
            print(text[:500])
            
            # Show any interesting strings
            if len(text.strip()) > 0:
                print("\nLast 200 chars:")
                print(text[-200:])
        
    except Exception as e:
        print(f"Could not decode as UTF-8: {e}")
    
    # Check for file signatures
    signatures = {
        b'PK\x03\x04': 'ZIP file',
        b'\x89PNG': 'PNG image',
        b'\xff\xd8\xff': 'JPEG image',
        b'GIF8': 'GIF image',
        b'%PDF': 'PDF file',
        b'RIFF': 'WAV/AVI file'
    }
    
    for sig, desc in signatures.items():
        if sig in extracted[:100]:
            print(f"✓ Found {desc} signature in LSB data!")
    
    return extracted

def analyze_file_bytes(filename):
    """Analyze raw file bytes"""
    print(f"\n=== ANALYZING RAW FILE BYTES ===")
    
    with open(filename, 'rb') as f:
        data = f.read()
    
    print(f"Total file size: {len(data)} bytes")
    
    # Check end of file for appended data
    print("\nLast 200 bytes (hex):")
    print(data[-200:].hex())
    
    print("\nLast 200 bytes (attempting text decode):")
    print(data[-200:].decode('utf-8', errors='ignore'))
    
    # Search for strings
    strings_found = []
    current_string = []
    
    for byte in data:
        if 32 <= byte <= 126:
            current_string.append(chr(byte))
        else:
            if len(current_string) > 4:
                strings_found.append(''.join(current_string))
            current_string = []
    
    # Show interesting strings
    print("\nSearching for interesting strings...")
    keywords = ['flag', 'ctf', 'key', 'password', 'secret', 'hint', 'clue']
    found_interesting = False
    
    for s in strings_found:
        if any(keyword in s.lower() for keyword in keywords):
            print(f"  🔍 {s}")
            found_interesting = True
    
    if not found_interesting:
        print("  No obvious keywords found")
    
    print(f"\nAll strings > 15 characters:")
    for s in strings_found:
        if len(s) > 15:
            print(f"  {s}")

def check_stereo_channels(filename):
    """Check stereo channel differences"""
    print(f"\n=== CHECKING STEREO CHANNELS ===")
    
    with wave.open(filename, 'rb') as wav:
        if wav.getnchannels() != 2:
            print("Not a stereo file, skipping")
            return
        
        frames = wav.readframes(wav.getnframes())
        audio = np.frombuffer(frames, dtype=np.int16)
        audio = audio.reshape(-1, 2)
        
        left = audio[:, 0]
        right = audio[:, 1]
        diff = left - right
        
        print(f"Max difference: {np.max(np.abs(diff))}")
        print(f"Non-zero differences: {np.count_nonzero(diff)}")
        
        if np.count_nonzero(diff) > 0:
            plt.figure(figsize=(12, 4))
            plt.plot(diff[:10000])
            plt.title('Left - Right Channel Difference')
            plt.ylabel('Amplitude Difference')
            plt.xlabel('Sample')
            plt.savefig('stereo_diff.png')
            print("✓ Stereo difference plot saved as 'stereo_diff.png'")

def main():
    filename = input("Enter WAV filename (or press Enter for 'audio.wav'): ").strip()
    if not filename:
        filename = 'audio.wav'
    
    print(f"\n{'='*60}")
    print(f"COMPLETE WAV STEGANOGRAPHY ANALYSIS")
    print(f"{'='*60}")
    
    # Try to fix header if needed
    try:
        fixed_file = fix_wav_header(filename)
        filename = fixed_file
    except Exception as e:
        print(f"Header appears valid or couldn't fix: {e}")
    
    # Read WAV file
    sample_rate, data, n_channels = read_wav_raw(filename)
    
    if data is None:
        print("Failed to read WAV file!")
        return
    
    # Run all analyses
    try:
        generate_spectrograms(sample_rate, data)
    except Exception as e:
        print(f"Error generating spectrograms: {e}")
    
    try:
        extract_lsb(filename)
    except Exception as e:
        print(f"Error extracting LSB: {e}")
    
    try:
        analyze_file_bytes(filename)
    except Exception as e:
        print(f"Error analyzing bytes: {e}")
    
    try:
        check_stereo_channels(filename)
    except Exception as e:
        print(f"Error checking stereo: {e}")
    
    print(f"\n{'='*60}")
    print("ANALYSIS COMPLETE!")
    print("Check the generated images and output above for clues.")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    main()