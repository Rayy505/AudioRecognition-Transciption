from pathlib import Path
import re

import librosa
import numpy as np
import soundfile as sf


SAMPLE_RATE = 16_000
FRAME_LENGTH = 512
HOP_LENGTH = 128
RECORD_DURATION = 4
TRAINING_ROOT = Path("training")


def preprocess(audio_path):
    """Load mono audio at a shared sample rate. Returns (audio, sample_rate)."""
    audio, sr = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
    if audio.size == 0:
        raise ValueError(f"Audio file is empty: {audio_path}")
    return audio, sr


def save_audio(audio, sr, path):
    """Write mono floating-point samples as a WAV file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = np.asarray(audio, dtype=np.float32)
    sf.write(path, audio, sr)
    return str(path)


def denoise(audio, sr, noise_seconds=0.25, strength=1.0):
    """
    Simple spectral subtraction.

    Assumption: the first `noise_seconds` contain mostly background noise.
    Returns the denoised audio.
    """
    if audio.size < FRAME_LENGTH:
        raise ValueError("Audio is too short for the denoising frame size.")

    stft = librosa.stft(
        audio, n_fft=FRAME_LENGTH, hop_length=HOP_LENGTH
    )
    magnitude, phase = np.abs(stft), np.angle(stft)

    noise_frames = max(1, int(noise_seconds * sr / HOP_LENGTH))
    noise_spectrum = np.mean(magnitude[:, :noise_frames], axis=1, keepdims=True)

    cleaned_magnitude = np.maximum(
        magnitude - strength * noise_spectrum, 0.05 * magnitude
    )
    cleaned_stft = cleaned_magnitude * np.exp(1j * phase)
    return librosa.istft(
        cleaned_stft, hop_length=HOP_LENGTH, length=len(audio)
    )


def enhance(audio, target_rms=0.1):
    """Normalize average loudness while limiting peaks to avoid clipping."""
    rms = np.sqrt(np.mean(np.square(audio)) + 1e-12)
    if rms == 0:
        return audio.copy()

    gain = target_rms / rms
    enhanced = audio * gain
    peak = np.max(np.abs(enhanced))
    if peak > 0.98:
        enhanced *= 0.98 / peak
    return enhanced


def features(audio, sr):
    """One fixed-length feature vector: mean and spread of 13 MFCCs."""
    mfcc = librosa.feature.mfcc(
        y=audio, sr=sr, n_mfcc=13, n_fft=FRAME_LENGTH,
        hop_length=HOP_LENGTH
    )
    return np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])


def train_regression_model(example_folders, learning_rate=0.03, epochs=1500):
    """
    Fit linear regression with gradient descent.

    `example_folders` maps label names to folders of WAV examples.
    """
    x_rows, labels = [], []

    for label, folder in example_folders.items():
        paths = sorted(Path(folder).glob("*.wav"))
        if not paths:
            raise ValueError(f"No WAV examples found in {folder}")
        for path in paths:
            audio, sr = preprocess(path)
            x_rows.append(features(audio, sr))
            labels.append(label)

    x = np.asarray(x_rows, dtype=np.float64)
    classes = sorted(set(labels))
    if len(classes) < 2:
        raise ValueError("Regression training needs at least two labels.")

    # Standardization keeps feature magnitudes on comparable scales.
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0] = 1.0
    x = (x - mean) / scale

    # Each class is a target column; correct class has target 1, others 0.
    class_index = {label: i for i, label in enumerate(classes)}
    y = np.zeros((len(labels), len(classes)))
    for row, label in enumerate(labels):
        y[row, class_index[label]] = 1.0

    # Add a bias feature, then minimize mean squared prediction error.
    x = np.column_stack([x, np.ones(len(x))])
    weights = np.zeros((x.shape[1], y.shape[1]))
    for _ in range(epochs):
        gradient = (2 / len(x)) * x.T @ (x @ weights - y)
        weights -= learning_rate * gradient

    return {"classes": classes, "mean": mean, "scale": scale, "weights": weights}


def predict_regression(audio, sr, model):
    """Return the class whose regression score is highest."""
    x = (features(audio, sr) - model["mean"]) / model["scale"]
    x = np.append(x, 1.0)
    scores = x @ model["weights"]
    return model["classes"][int(np.argmax(scores))]


def process_voice(input_path, training_root="training", output_root="processed"):
    """
    Return saved audio paths for pre, stage 1, and stage 2,
    plus predicted speaker and phrase.
    """
    root = Path(training_root)
    output = Path(output_root)

    # Each model is trained from examples in its own labeled folders.
    speaker_folders = {
        folder.name: folder for folder in (root / "speakers").iterdir()
        if folder.is_dir()
    }
    phrase_folders = {
        folder.name: folder for folder in (root / "phrases").iterdir()
        if folder.is_dir()
    }
    speaker_model = train_regression_model(speaker_folders)
    phrase_model = train_regression_model(phrase_folders)

    audio, sr = preprocess(input_path)
    files = {}

    files["pre"] = save_audio(audio, sr, output / "pre.wav")

    stage1 = denoise(audio, sr)
    files["stage1_denoised"] = save_audio(
        stage1, sr, output / "stage1_denoised.wav"
    )

    stage2 = enhance(stage1)
    files["stage2_enhanced"] = save_audio(
        stage2, sr, output / "stage2_enhanced.wav"
    )

    # These stages analyze audio; they don't alter it.
    speaker = predict_regression(stage2, sr, speaker_model)
    files["stage3_speaker_audio"] = save_audio(
        stage2, sr, output / "stage3_speaker.wav"
    )

    transcript = predict_regression(stage2, sr, phrase_model)
    files["stage4_transcription_audio"] = save_audio(
        stage2, sr, output / "stage4_transcription.wav"
    )

    return {
        "audio_files": files,
        "speaker": speaker,
        "transcript": transcript.replace("_", " "),
    }


def get_next_sample_number(folder):
    """Return the next number without overwriting samples if numbering has gaps."""
    folder.mkdir(parents=True, exist_ok=True)
    numbers = [
        int(match.group(1))
        for path in folder.glob("sample_*.wav")
        if (match := re.fullmatch(r"sample_(\d+)\.wav", path.name))
    ]
    return max(numbers, default=0) + 1


def record_sample(speaker_name, phrase_name):
    """Record one utterance and save identical copies in both labeled datasets."""
    import sounddevice as sd

    for value, label in ((speaker_name, "speaker"), (phrase_name, "phrase")):
        if not re.fullmatch(r"[a-z0-9_-]+", value):
            raise ValueError(f"{label.title()} name must use letters, digits, _ or -.")

    speaker_folder = TRAINING_ROOT / "speakers" / speaker_name
    phrase_folder = TRAINING_ROOT / "phrases" / phrase_name
    speaker_number = get_next_sample_number(speaker_folder)
    phrase_number = get_next_sample_number(phrase_folder)

    print(f"\n================================\nSpeaker: {speaker_name}\n"
          f"Phrase: {phrase_name.replace('_', ' ')}\n================================")
    input("Press ENTER when ready...")
    print("Recording... Keep the first 0.25 seconds silent, then speak!")
    audio = sd.rec(
        int(RECORD_DURATION * SAMPLE_RATE), samplerate=SAMPLE_RATE,
        channels=1, dtype="float32"
    )
    sd.wait()

    speaker_path = speaker_folder / f"sample_{speaker_number:03d}.wav"
    phrase_path = phrase_folder / f"sample_{phrase_number:03d}.wav"
    sf.write(speaker_path, audio, SAMPLE_RATE)
    sf.write(phrase_path, audio, SAMPLE_RATE)
    print(f"\nSample saved!\nSpeaker dataset: {speaker_path}\nPhrase dataset: {phrase_path}")


def collect_training_data():
    """Interactively record labeled examples for the two regression models."""
    print("=== AUDIO TRAINING DATA COLLECTOR ===")
    while True:
        speaker = input("\nSpeaker name (or 'exit'): ").strip().lower()
        if speaker == "exit":
            break
        phrase = input("Phrase spoken: ").strip().lower().replace(" ", "_")
        if not speaker or not phrase:
            print("Speaker and phrase cannot be empty.")
            continue
        try:
            record_sample(speaker, phrase)
        except ValueError as error:
            print(error)
            continue
        if input("\nRecord another sample? (y/n): ").strip().lower() != "y":
            break
    print("\nDataset collection finished!")


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 2 and sys.argv[1] == "record":
        collect_training_data()
        raise SystemExit(0)
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python audioProcessing.py input.wav | record")

    result = process_voice(sys.argv[1])
    for stage, path in result["audio_files"].items():
        print(f"{stage}: {path}")
    print("Speaker:", result["speaker"])
    print("Transcript:", result["transcript"])
