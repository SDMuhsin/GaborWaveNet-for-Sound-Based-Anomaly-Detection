import glob
import itertools
import os
import hashlib
import pickle
from pathlib import Path

import numpy as np
import torch
import torchaudio
from tqdm import tqdm


class Wave2Mel(object):
    def __init__(self, sr=16000,
                 n_fft=2048,
                 n_mels=128,
                 win_length=2048,
                 hop_length=512,
                 power=2.0,
                 cache_dir=None
                 ):
        self.mel_transform = torchaudio.transforms.MelSpectrogram(sample_rate=sr,
                                                                  win_length=win_length,
                                                                  hop_length=hop_length,
                                                                  n_fft=n_fft,
                                                                  n_mels=n_mels,
                                                                  power=power,
                                                                  pad_mode='constant',
                                                                  norm='slaney',
                                                                  mel_scale='slaney'
                                                                  )
        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB(stype='power')

        # Setup caching
        self.cache_dir = cache_dir
        if self.cache_dir:
            Path(self.cache_dir).mkdir(parents=True, exist_ok=True)

    def _get_cache_path(self, file_path):
        """Generate cache path for a given file"""
        if not self.cache_dir:
            return None
        file_hash = hashlib.md5(str(file_path).encode()).hexdigest()
        return os.path.join(self.cache_dir, f"{file_hash}.pkl")

    def __call__(self, x, cache_key=None):
        # Try to load from cache first
        if cache_key and self.cache_dir:
            cache_path = self._get_cache_path(cache_key)
            if os.path.exists(cache_path):
                try:
                    with open(cache_path, 'rb') as f:
                        return pickle.load(f)
                except:
                    pass  # Fall through to computation if cache load fails

        # Compute spectrogram
        result = self.amplitude_to_db(self.mel_transform(x))

        # Save to cache
        if cache_key and self.cache_dir:
            cache_path = self._get_cache_path(cache_key)
            try:
                with open(cache_path, 'wb') as f:
                    pickle.dump(result, f)
            except:
                pass  # Don't fail if caching fails

        return result


class test_dataset(torch.utils.data.Dataset):
    def __init__(self, root_path, test_name, name_list, cfg):
        dataset_dir = os.path.join(root_path, test_name, 'test')
        normal_files = sorted(glob.glob('{dir}/normal_*'.format(dir=dataset_dir)))
        anomaly_files = sorted(glob.glob('{dir}/anomaly_*'.format(dir=dataset_dir)))

        self.test_files = np.concatenate((normal_files, anomaly_files), axis=0)
        self.cfg = cfg

        # Disable caching to avoid disk space issues
        self.Logmel = Wave2Mel(cache_dir=None)

        normal_labels = np.zeros(len(normal_files))
        anomaly_labels = np.ones(len(anomaly_files))
        self.y_true = torch.LongTensor(np.concatenate((normal_labels, anomaly_labels), axis=0))

        target_idx = name_list.index(test_name)

        label_init_num = 0
        for i, name in enumerate(name_list):
            if i == target_idx:
                break
            label_init_num += len(self._get_label_list(name))

        self.labels = []
        self.id_labels = []
        label_list = self._get_label_list(test_name)
        for file_name in self.test_files:
            for idx, label_idx in enumerate(label_list):
                if label_idx in file_name:
                    self.labels.append(idx + label_init_num)
                    self.id_labels.append(label_idx)

        self.labels = torch.LongTensor(self.labels)

        # LAZY LOADING: Don't preload all data into memory
        # Instead, load files on-demand in __getitem__
        print(f'{test_name} test dataset initialized with {len(self.test_files)} files (lazy loading enabled)')

    def __getitem__(self, idx):
        anomal_label = self.y_true[idx]
        label = self.labels[idx]
        id_label = self.id_labels[idx]

        # Lazy loading: load audio and compute spectrogram on-demand
        file_path = self.test_files[idx]
        y, sr = self._file_load(file_path)
        y_specgram = self.Logmel(y)  # No caching to avoid disk space issues

        return y, y_specgram, label, anomal_label, id_label

    def __len__(self):
        return len(self.test_files)

    def _file_load(self, file_name):
        try:
            # Use default backend to avoid issues
            y, sr = torchaudio.load(file_name)
            # Ensure we get exactly 10 seconds, pad with zeros if shorter
            target_length = sr * 10
            if y.shape[-1] < target_length:
                y = torch.nn.functional.pad(y, (0, target_length - y.shape[-1]))
            else:
                y = y[..., :target_length]
            return y.contiguous(), sr  # Ensure contiguous for better performance
        except Exception as e:
            print(f"Error loading file {file_name}: {e}")
            # Return silence instead of crashing
            return torch.zeros((1, 16000 * 10)), 16000

    def _get_label_list(self, name):
        if name == 'ToyConveyor':
            label_list = ['id_01', 'id_02', 'id_03', 'id_04', 'id_05', 'id_06']

        elif name == 'ToyCar':
            label_list = ['id_01', 'id_02', 'id_03', 'id_04', 'id_05', 'id_06', 'id_07']

        else:
            label_list = ['id_00', 'id_01', 'id_02', 'id_03', 'id_04', 'id_05', 'id_06']

        return label_list


class train_dataset(torch.utils.data.Dataset):
    def __init__(self, root_path, name_list, cfg):
        data_path = [os.path.join(root_path, name, 'train') for name in name_list]
        files_list = [self._file_list_generator(target_path) for target_path in data_path]

        self.labels = []
        self.cfg = cfg

        # Disable caching to avoid disk space issues
        self.Logmel = Wave2Mel(cache_dir=None)

        maximum = 0
        for i, files in enumerate(files_list):
            label_list = self._get_label_list(name_list[i])
            for file_name in files:
                for idx, label_idx in enumerate(label_list):
                    if label_idx in file_name:
                        self.labels.append(idx + maximum)
            maximum = max(self.labels) + 1

        self.unrolled_files_list = list(itertools.chain.from_iterable(files_list))

        unique_labels = set(self.labels)

        num_unique_labels = len(unique_labels)

        print(f"class :{num_unique_labels}")

        self.labels = torch.LongTensor(self.labels)

    def __getitem__(self, idx):
        file_path = self.unrolled_files_list[idx]
        y, sr = self._file_load(file_path)
        y_specgram = self.Logmel(y)  # No caching to avoid disk space issues
        return y, y_specgram, self.labels[idx]

    def __len__(self):
        return len(self.unrolled_files_list)

    def _get_label_list(self, name):
        if name == 'ToyConveyor':
            label_list = ['id_01', 'id_02', 'id_03', 'id_04', 'id_05', 'id_06']

        elif name == 'ToyCar':
            label_list = ['id_01', 'id_02', 'id_03', 'id_04', 'id_05', 'id_06', 'id_07']

        else:
            label_list = ['id_00', 'id_01', 'id_02', 'id_03', 'id_04', 'id_05', 'id_06']

        return label_list

    def _file_list_generator(self, target_dir):
        training_list_path = os.path.abspath('{dir}/*.wav'.format(dir=target_dir))
        files = sorted(glob.glob(training_list_path))
        if len(files) == 0:
            print('no_wav_file!!')
        return files

    def _file_load(self, file_name):
        try:
            # Use default backend to avoid issues
            y, sr = torchaudio.load(file_name)
            # Ensure we get exactly 10 seconds, pad with zeros if shorter
            target_length = sr * 10
            if y.shape[-1] < target_length:
                y = torch.nn.functional.pad(y, (0, target_length - y.shape[-1]))
            else:
                y = y[..., :target_length]
            return y.contiguous(), sr  # Ensure contiguous for better performance
        except Exception as e:
            print(f"Error loading file {file_name}: {e}")
            # Return silence instead of crashing
            return torch.zeros((1, 16000 * 10)), 16000
