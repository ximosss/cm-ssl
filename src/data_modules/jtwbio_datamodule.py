import lightning as L
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
from einops import rearrange


class SingleSequenceDataset(Dataset):
    def __init__(self, data_array, num_patches_Nt, patch_size_t, stride_between_sequences_raw):
        super().__init__()
        self.data_array = torch.from_numpy(data_array).float()  # (N, C=2, T)

        self.num_patches_Nt = num_patches_Nt
        self.patch_size_t = patch_size_t
        self.one_sample_raw_length = num_patches_Nt * patch_size_t

        self.sequences = []  # sample tensors of shape (N_t, channel=2, t_patch)
        num_orig_recordings, _, original_time_length_of_recording = self.data_array.shape

        if self.one_sample_raw_length > original_time_length_of_recording:
            print(
                f"Warning: Required sequence length ({self.one_sample_raw_length}) is greater than "
                f"original recording length ({original_time_length_of_recording})."
            )
            return

        for i in range(num_orig_recordings):
            original_recording_sample = self.data_array[i]
            start_indices_raw = np.arange(
                0,
                original_time_length_of_recording - self.one_sample_raw_length + 1,
                stride_between_sequences_raw,
            )

            for start_raw in start_indices_raw:
                raw_segment = original_recording_sample[:, start_raw : start_raw + self.one_sample_raw_length]
                if raw_segment.shape[1] == self.one_sample_raw_length:
                    model_ready_sample = rearrange(
                        raw_segment,
                        'c (nt t_patch) -> nt c t_patch',
                        nt=self.num_patches_Nt,
                        t_patch=self.patch_size_t,
                    )
                    self.sequences.append(model_ready_sample)

        if not self.sequences:
            print(f"Warning: No sequences were created from data with original shape {data_array.shape}")
        else:
            print(f"Total samples of shape ({num_patches_Nt}, 2, {patch_size_t}) created: {len(self.sequences)}")

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx]


def _split_by_subject_ids(data_np: np.ndarray, subject_ids: np.ndarray, ratios: list, seed: int):
    """Split recordings by unique subject ID to prevent cross-split subject leakage."""
    unique_subjects = np.unique(subject_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_subjects)

    n_subj = len(unique_subjects)
    if n_subj < 3:
        raise ValueError(f"Need at least 3 unique subjects for train/val/test split, found {n_subj}.")

    train_end = max(1, int(round(ratios[0] * n_subj)))
    val_end = max(train_end + 1, train_end + max(1, int(round(ratios[1] * n_subj))))
    if val_end >= n_subj:
        val_end = n_subj - 1
        train_end = min(train_end, val_end - 1)

    train_subjs = set(unique_subjects[:train_end].tolist())
    val_subjs = set(unique_subjects[train_end:val_end].tolist())
    test_subjs = set(unique_subjects[val_end:].tolist())

    train_mask = np.isin(subject_ids, list(train_subjs))
    val_mask = np.isin(subject_ids, list(val_subjs))
    test_mask = np.isin(subject_ids, list(test_subjs))

    return data_np[train_mask], data_np[val_mask], data_np[test_mask]


class ECGPPGDataModule(L.LightningDataModule):
    def __init__(
        self,
        train_npy_file: str = None,
        val_npy_file: str = None,
        test_npy_file: str = None,
        subject_ids_npy_file: str = None,
        batch_size: int = 64,
        num_workers: int = 8,
        pin_memory: bool = True,
        model_input_num_patches_Nt: int = 10,
        model_input_patch_size_t: int = 125,
        stride_for_sequences_raw: int = 1250,
        val_split_ratio: float = 0.1,
        test_split_ratio: float = 0.1,
        split_from_train_ratios: list = None,
        seed: int = 42,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.dataset_train = None
        self.dataset_val = None
        self.dataset_test = None

    def setup(self, stage: str = None):
        train_data = np.load(self.hparams.train_npy_file)

        def _create_seq_dataset(data_np):
            if data_np is None or len(data_np) == 0:
                return None
            return SingleSequenceDataset(
                data_array=data_np,
                num_patches_Nt=self.hparams.model_input_num_patches_Nt,
                patch_size_t=self.hparams.model_input_patch_size_t,
                stride_between_sequences_raw=self.hparams.stride_for_sequences_raw,
            )

        if (
            self.hparams.split_from_train_ratios
            and not self.hparams.val_npy_file
            and not self.hparams.test_npy_file
        ):
            if (
                self.dataset_train is not None
                and self.dataset_val is not None
                and self.dataset_test is not None
                and stage != "fit"
            ):
                return

            ratios = self.hparams.split_from_train_ratios

            if self.hparams.subject_ids_npy_file:
                print("Setup: Subject-level splitting from `train_npy_file` using `subject_ids_npy_file`.")
                subject_ids = np.load(self.hparams.subject_ids_npy_file)
                if len(subject_ids) != len(train_data):
                    raise ValueError(
                        f"Length mismatch: train_data ({len(train_data)}) vs subject_ids ({len(subject_ids)})."
                    )
                train_np, val_np, test_np = _split_by_subject_ids(
                    train_data, subject_ids, ratios, self.hparams.seed
                )
                self.dataset_train = _create_seq_dataset(train_np)
                self.dataset_val = _create_seq_dataset(val_np)
                self.dataset_test = _create_seq_dataset(test_np)
            else:
                print(
                    "Setup: Splitting train/val/test from `train_npy_file`. "
                    "Tip: provide `subject_ids_npy_file` for strict subject-level splitting."
                )
                full_dataset = _create_seq_dataset(train_data)
                if full_dataset is None:
                    raise ValueError("Primary dataset from `train_npy_file` is empty after processing.")

                num_total_samples = len(full_dataset)
                train_s = int(ratios[0] * num_total_samples)
                val_s = int(ratios[1] * num_total_samples)
                test_s = num_total_samples - train_s - val_s

                self.dataset_train, self.dataset_val, self.dataset_test = random_split(
                    full_dataset,
                    [train_s, val_s, test_s],
                    generator=torch.Generator().manual_seed(self.hparams.seed),
                )
        else:
            print("Setup: Loading datasets from separate train/val/test files.")
            if stage == "fit" or stage is None:
                dataset_from_train_files = _create_seq_dataset(train_data)

                if self.hparams.val_npy_file:
                    self.dataset_train = dataset_from_train_files
                    val_data_np = np.load(self.hparams.val_npy_file)
                    self.dataset_val = _create_seq_dataset(val_data_np)
                else:
                    num_total_train_samples = len(dataset_from_train_files)
                    val_size = int(self.hparams.val_split_ratio * num_total_train_samples)
                    train_size = num_total_train_samples - val_size

                    if val_size > 0:
                        self.dataset_train, self.dataset_val = random_split(
                            dataset_from_train_files,
                            [train_size, val_size],
                            generator=torch.Generator().manual_seed(self.hparams.seed),
                        )
                    else:
                        self.dataset_train = dataset_from_train_files
                        self.dataset_val = None

            if stage == "test" or stage is None:
                if self.hparams.test_npy_file:
                    test_data_np = np.load(self.hparams.test_npy_file)
                    self.dataset_test = _create_seq_dataset(test_data_np)
                else:
                    if not self.dataset_val and (stage is None or stage == "fit"):
                        self.setup("fit")
                    self.dataset_test = self.dataset_val

        print(f"Training samples: {len(self.dataset_train) if self.dataset_train else 0}")
        print(f"Validation samples: {len(self.dataset_val) if self.dataset_val else 0}")
        print(f"Test samples: {len(self.dataset_test) if self.dataset_test else 0}")

    def train_dataloader(self):
        if not self.dataset_train:
            raise RuntimeError("Training dataset not initialized")
        return DataLoader(
            self.dataset_train,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=True,
            drop_last=len(self.dataset_train) >= self.hparams.batch_size,
        )

    def val_dataloader(self):
        if not self.dataset_val:
            return None
        return DataLoader(
            self.dataset_val,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            drop_last=False,
        )

    def test_dataloader(self):
        if not self.dataset_test:
            return None
        return DataLoader(
            self.dataset_test,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            drop_last=False,
        )
