import os
import warnings

import librosa
import numpy as np
import torch
from torch.utils.data import Dataset


class GenreDataset(Dataset):
    def __init__(self, data_path, genres):
        self.data_path = data_path
        self.genres = genres
        self.file_list = []

        # Genre -> Integer mapping
        self.genre_to_idx = {genre: idx for idx, genre in enumerate(genres)}

        print("Scanning dataset...")

        skipped = 0

        for genre in genres:
            genre_dir = os.path.join(data_path, genre)

            for file in sorted(os.listdir(genre_dir)):
                if not file.endswith(".wav"):
                    continue

                file_path = os.path.join(genre_dir, file)

                try:
                    # Quick validation
                    librosa.load(file_path, sr=22050, duration=1)

                    self.file_list.append((file_path, genre))

                except Exception:
                    skipped += 1
                    print(f"Skipping corrupted file: {file}")

        print(f"\nDataset ready.")
        print(f"Valid files : {len(self.file_list)}")
        print(f"Skipped files: {skipped}")

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):

        file_path, genre = self.file_list[idx]

        # Load audio
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            y, sr = librosa.load(
                file_path,
                sr=22050,
                duration=30,
            )

        # Mel Spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=y,
            sr=sr,
            n_mels=128,
        )

        # Convert to dB
        mel_spec_db = librosa.power_to_db(
            mel_spec,
            ref=np.max,
        )

        # Make every spectrogram the same width
        TARGET_FRAMES = 1292

        current_frames = mel_spec_db.shape[1]

        if current_frames < TARGET_FRAMES:
            pad_width = TARGET_FRAMES - current_frames
            mel_spec_db = np.pad(
                mel_spec_db,
                ((0, 0), (0, pad_width)),
                mode="constant"
            )

        elif current_frames > TARGET_FRAMES:
            mel_spec_db = mel_spec_db[:, :TARGET_FRAMES]

        # Normalize
        eps = 1e-8
        mel_spec_db = (
            mel_spec_db - mel_spec_db.min()
        ) / (
            mel_spec_db.max() - mel_spec_db.min() + eps
        )

        # Convert to Tensor
        tensor = torch.tensor(
            mel_spec_db,
            dtype=torch.float32,
        ).unsqueeze(0)

        label = self.genre_to_idx[genre]

        return tensor, label