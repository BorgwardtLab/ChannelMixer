# Portions adapted from MorphEm, Copyright (c) 2023 Broad Institute (MIT).
# See licenses/MorphEm-MIT.txt. Modified for ChannelMixer dataset loading.
"""BSCCM dataset loader for cell microscopy analysis."""

import gc
import json
import os
import pickle
import warnings
import zarr
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split as sklearn_split

from channel_mixer.datasets.cell_dataset import CellDataset, write_json_atomic


########################################################
# Dataset class adapted from
# https://github.com/broadinstitute/MorphEm/blob/a5c3f38045d7d0b33404a1225bb1dc181edb4d73/morphem/folded_dataset.py#L50C7-L50C24
#
# Memory optimization based on:
# https://ppwwyyxx.com/blog/2022/Demystify-RAM-Usage-in-Multiprocess-DataLoader/
# https://github.com/pytorch/pytorch/issues/13246
########################################################


class TensorSerializedList:
    """Memory-efficient list that stores data in a torch.Tensor.

    This avoids the "copy-on-read" problem with Python lists when using
    multiprocessing DataLoaders. By storing data in a torch.Tensor, PyTorch's
    ForkingPickler will move the data to shared memory (/dev/shm) instead of
    copying it to each worker process.

    This works correctly with all multiprocessing start methods:
    'fork', 'spawn', and 'forkserver'.

    Based on: https://ppwwyyxx.com/blog/2022/Demystify-RAM-Usage-in-Multiprocess-DataLoader/

    Parameters
    ----------
    lst : list
        List of items to serialize. Items must be picklable.

    Attributes
    ----------
    _addr : torch.Tensor
        Cumulative byte addresses for indexing.
    _data : torch.Tensor
        Serialized data as byte tensor.
    """

    def __init__(self, lst: List[Any]) -> None:
        # Serialize each item to bytes
        serialized = [pickle.dumps(x, protocol=pickle.HIGHEST_PROTOCOL) for x in lst]

        # Store cumulative addresses for indexing
        lengths = [len(s) for s in serialized]
        self._addr = torch.tensor(np.cumsum(lengths, dtype=np.int64), dtype=torch.int64)

        # Concatenate all serialized bytes into a single tensor
        # Using torch.ByteTensor for shared memory support
        concatenated = b"".join(serialized)
        self._data = torch.frombuffer(
            bytearray(concatenated), dtype=torch.uint8
        ).clone()  # Clone to own the memory

        # Clear intermediate data
        del serialized, concatenated

    def __len__(self) -> int:
        return len(self._addr)

    def __getitem__(self, idx: int) -> Any:
        start = 0 if idx == 0 else int(self._addr[idx - 1])
        end = int(self._addr[idx])
        # Copy this item's bytes out of the shared tensor and unpickle them
        data_bytes = self._data[start:end].numpy().tobytes()
        return pickle.loads(data_bytes)


class BSCCM:
    """Berkeley Single Cell Computational Microscopy dataset handler.

    This implementation stores frequently-accessed data in torch.Tensors to
    avoid the "copy-on-read" memory issue when using DataLoader with
    num_workers > 0.

    Key optimizations:
    - Index DataFrame columns used for lookups are stored as torch.Tensors.
    - Data paths are stored in a TensorSerializedList.
    - Channel name lookups use tensor-based indexing.

    This allows safe use with any multiprocessing start method ('fork',
    'spawn', 'forkserver') without memory explosion.

    Parameters
    ----------
    data_root : str
        Path to the top-level BSCCM directory.
    cache_index : bool, optional
        Load the full index into memory. Set to True for increased
        performance at the expense of memory usage. Default is False.
    load_zarr : bool, optional
        If True, load the zarr image store. Set to False when using only
        cached/processed data to skip loading the zarr file. Default is True.

    Attributes
    ----------
    data_root : str
        Root directory path.
    global_metadata : dict
        Global metadata from the dataset.
    zarr_dataset : zarr.Group or None
        Zarr dataset handle.
    size : int
        Number of samples in the dataset.
    fluor_channel_names : list
        Names of fluorescence channels.
    led_array_channel_names : list
        Names of LED array channels.
    data_types : list
        Available data types.

    Examples
    --------
    >>> with BSCCM("/path/to/data") as dataset:
    ...     indices = dataset.get_indices()
    ...     image, path = dataset.read_image(indices[0], "Fluor_690-")
    """

    def __init__(
        self, data_root: str, cache_index: bool = False, load_zarr: bool = True
    ) -> None:
        self._closed = False

        if data_root[-1] != os.sep:
            data_root += os.sep
        if not os.path.exists(data_root):
            raise ValueError("Data root {} does not exist".format(data_root))

        self.data_root = data_root

        # Load global metadata
        with open(data_root + "BSCCM_global_metadata.json", "r") as f:
            self.global_metadata = json.load(f)

        # Open zarr store explicitly for proper resource management (optional)
        if load_zarr:
            zarr_path = data_root + "BSCCM_images.zarr"
            self._zarr_store = zarr.DirectoryStore(zarr_path)
            self.zarr_dataset = zarr.open(self._zarr_store, mode="r")
        else:
            self._zarr_store = None
            self.zarr_dataset = None

        # Load index dataframe temporarily to extract data
        index_df = pd.read_csv(
            data_root + "BSCCM_index.csv",
            low_memory=not cache_index,
            index_col="global_index",
        )

        self.size = len(index_df)

        # Store channel names as both list (for compatibility) and tensor-based lookup
        self.fluor_channel_names = self.global_metadata["fluorescence"]["channel_names"]
        self.led_array_channel_names = self.global_metadata["led_array"][
            "channel_names"
        ]
        self.data_types = ["fluorescence", "histology", "led_array"]

        # Create tensor-based lookups for channel indices
        self._fluor_channel_to_idx = {
            name: i for i, name in enumerate(self.fluor_channel_names)
        }
        self._led_channel_to_idx = {
            name: i for i, name in enumerate(self.led_array_channel_names)
        }

        # Convert critical DataFrame data to tensors for shared memory support
        self._create_tensor_index(index_df)

        # Keep a reference to the original DataFrame for methods that need it
        # but mark it as "not for worker access"
        self._index_dataframe_for_main_process = index_df

        # Lazy load optional data
        self._surface_marker_dataframe: Optional[pd.DataFrame] = None
        self._has_surface_markers = "BSCCM_surface_markers.csv" in os.listdir(data_root)

        self._backgrounds_store: Optional[zarr.DirectoryStore] = None
        self._backgrounds_and_shading: Optional[zarr.Group] = None
        self._has_backgrounds = "BSCCM_backgrounds.zarr" in os.listdir(data_root)

    def _create_tensor_index(self, df: pd.DataFrame) -> None:
        """
        Convert DataFrame index data to tensor-based structures.

        This avoids copy-on-read when workers access the index.
        """
        # Get all global indices
        all_indices = df.index.to_numpy().astype(np.int64)
        self._all_indices_set = set(all_indices.tolist())

        # Create mapping from global_index to row position
        max_idx = int(all_indices.max()) + 1
        self._idx_to_row = torch.full((max_idx,), -1, dtype=torch.int64)
        row_positions = torch.arange(len(all_indices), dtype=torch.int64)
        self._idx_to_row[torch.from_numpy(all_indices)] = row_positions

        # Store data_path as serialized list
        data_paths = df["data_path"].tolist()
        self._data_paths = TensorSerializedList(data_paths)

        # Store batch info as tensor
        if "batch" in df.columns:
            self._batch = torch.from_numpy(df["batch"].to_numpy().astype(np.int32))
        else:
            self._batch = None

        # Store slide_replicate as tensor
        if "slide_replicate" in df.columns:
            self._slide_replicate = torch.from_numpy(
                df["slide_replicate"].to_numpy().astype(np.int32)
            )
        else:
            self._slide_replicate = None

        # Store antibodies as serialized list (strings)
        if "antibodies" in df.columns:
            self._antibodies = TensorSerializedList(df["antibodies"].tolist())
        else:
            self._antibodies = None

        # Store has_matched_histology as tensor
        if "has_matched_histology_cell" in df.columns:
            self._has_matched_histology = torch.from_numpy(
                df["has_matched_histology_cell"].to_numpy().astype(np.bool_)
            )
        else:
            self._has_matched_histology = None

        # Store position info for get_background
        if "position_in_fov_x_pix" in df.columns:
            self._position_x = torch.from_numpy(
                df["position_in_fov_x_pix"].to_numpy().astype(np.float32)
            )
            self._position_y = torch.from_numpy(
                df["position_in_fov_y_pix"].to_numpy().astype(np.float32)
            )
        else:
            self._position_x = None
            self._position_y = None

        # Store all indices as tensor
        self._all_indices = torch.from_numpy(all_indices)

    @property
    def index_dataframe(self) -> pd.DataFrame:
        """
        Access the index DataFrame.

        Warning: This should only be accessed from the main process, not from
        DataLoader workers. Worker processes should use the tensor-based methods.
        """
        return self._index_dataframe_for_main_process

    @property
    def surface_marker_dataframe(self) -> pd.DataFrame:
        """Lazy-loaded surface marker dataframe."""
        if self._surface_marker_dataframe is None:
            if self._has_surface_markers:
                self._surface_marker_dataframe = pd.read_csv(
                    self.data_root + "BSCCM_surface_markers.csv",
                    index_col="global_index",
                )
            else:
                raise ValueError("Surface marker data not available in this dataset")
        return self._surface_marker_dataframe

    @property
    def backgrounds_and_shading(self) -> zarr.Group:
        """Lazy-loaded backgrounds zarr store."""
        if self._backgrounds_and_shading is None:
            if self._has_backgrounds:
                self._backgrounds_store = zarr.DirectoryStore(
                    self.data_root + "BSCCM_backgrounds.zarr"
                )
                self._backgrounds_and_shading = zarr.open(self._backgrounds_store, "r")
            else:
                raise ValueError("Backgrounds data not available in this dataset")
        return self._backgrounds_and_shading

    def __str__(self) -> str:
        return self.global_metadata["name"]

    def __repr__(self) -> str:
        return f"BSCCM({self.global_metadata['name']}, size={self.size}, closed={self._closed})"

    def __enter__(self) -> "BSCCM":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.close()
        return False

    def __del__(self):
        self.close()

    def close(self) -> None:
        """
        Release all resources held by this dataset.
        """
        if self._closed:
            return

        self._closed = True

        # Close zarr stores
        if hasattr(self, "_zarr_store") and self._zarr_store is not None:
            if hasattr(self._zarr_store, "close"):
                try:
                    self._zarr_store.close()
                except Exception:
                    pass
            self._zarr_store = None

        if hasattr(self, "_backgrounds_store") and self._backgrounds_store is not None:
            if hasattr(self._backgrounds_store, "close"):
                try:
                    self._backgrounds_store.close()
                except Exception:
                    pass
            self._backgrounds_store = None

        self.zarr_dataset = None
        self._backgrounds_and_shading = None

        # Clear dataframes
        if hasattr(self, "_index_dataframe_for_main_process"):
            del self._index_dataframe_for_main_process
            self._index_dataframe_for_main_process = None

        if (
            hasattr(self, "_surface_marker_dataframe")
            and self._surface_marker_dataframe is not None
        ):
            del self._surface_marker_dataframe
            self._surface_marker_dataframe = None

        # Clear tensor structures
        tensor_attrs = [
            "_idx_to_row",
            "_batch",
            "_slide_replicate",
            "_has_matched_histology",
            "_position_x",
            "_position_y",
            "_all_indices",
            "_data_paths",
            "_antibodies",
        ]
        for attr in tensor_attrs:
            if hasattr(self, attr):
                setattr(self, attr, None)

        gc.collect()

    def _check_closed(self) -> None:
        if self._closed:
            raise RuntimeError("Cannot use BSCCM dataset after it has been closed")

    def _get_row_for_index(self, index: int) -> int:
        """Get the row position for a global index using tensor lookup."""
        index = int(index)
        if index < 0 or index >= len(self._idx_to_row):
            raise ValueError(f"{index} is not a valid index into this dataset")
        row = int(self._idx_to_row[index])
        if row < 0:
            raise ValueError(f"{index} is not a valid index into this dataset")
        return row

    def _get_image_path_and_contrast_type(
        self, index: int, channel: str
    ) -> Tuple[str, str, Optional[int]]:
        """
        Gets the image path and contrast type for a given index and channel.

        Memory-optimized version using tensor-based lookups.
        """
        self._check_closed()

        index = int(index)
        row = self._get_row_for_index(index)

        # Infer contrast type from channel
        if channel in self._led_channel_to_idx:
            contrast_type = "led_array"
            channel_index = self._led_channel_to_idx[channel]
        elif channel in self._fluor_channel_to_idx:
            contrast_type = "fluor"
            channel_index = self._fluor_channel_to_idx[channel]
        elif channel == "histology":
            contrast_type = "histology"
            channel_index = None
        elif channel in ("dpc", "DPC"):
            contrast_type = "dpc"
            channel_index = None
        else:
            raise ValueError(f"unrecognized channel: {channel}")

        # Get data_path from tensor-serialized list
        base_path = self._data_paths[row] + "/"

        if contrast_type in ("led_array", "fluor"):
            base_path += contrast_type
        elif contrast_type == "dpc":
            base_path += "dpc"
        elif contrast_type == "histology":
            base_path += "histology"

        image_path = base_path + f"/cell_{index}"
        return image_path, contrast_type, channel_index

    def read_image(
        self,
        index: int,
        channel: str,
        copy: bool = False,
        convert_histology_rgb32: bool = True,
    ) -> Tuple[np.ndarray, str]:
        """
        Reads an image from the dataset.

        Memory-optimized version that avoids DataFrame access in workers.
        """
        self._check_closed()

        index = int(index)
        self._get_row_for_index(index)  # Validate index

        (
            image_path,
            contrast_type,
            channel_index,
        ) = self._get_image_path_and_contrast_type(index, channel)

        if self.zarr_dataset is None:
            raise RuntimeError(
                "Cannot read image: zarr dataset not loaded. "
                "Either load with load_zarr=True or use cached processed data."
            )
        image = self.zarr_dataset[image_path]

        if channel_index is not None:
            image = image[channel_index]

        if (
            contrast_type == "histology"
            and convert_histology_rgb32
            and "MNIST" not in self.global_metadata["name"]
        ):
            image = np.array(image) / (2**12)

        image = np.squeeze(image)
        if copy:
            image = np.array(image)
        return image, image_path

    def read_image_stacked_channels(
        self,
        index: int,
        channels: Optional[List[str]] = None,
        copy: bool = False,
        convert_histology_rgb32: bool = True,
        return_img_path: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, List[str]]]:
        """
        Read and stack multiple channels into a single image array.

        Optimized version that reads all channels in bulk (2 zarr calls)
        instead of one call per channel.
        """
        self._check_closed()

        index = int(index)
        row = self._get_row_for_index(index)
        base_path = self._data_paths[row]

        # Determine which channels to use
        if channels is None:
            used_channels = []
            for d in self.data_types:
                if d != "histology":
                    used_channels.extend(self.global_metadata[d]["channel_names"])
        else:
            used_channels = []
            for channel in channels:
                if channel in self.global_metadata and channel != "histology":
                    used_channels.extend(self.global_metadata[channel]["channel_names"])
                else:
                    used_channels.append(channel)

        if not used_channels:
            raise ValueError("No valid channels specified")

        # Check if histology is needed (requires special handling)
        has_histology = "histology" in used_channels
        if has_histology:
            return self._read_image_stacked_with_histology(
                index, used_channels, copy, convert_histology_rgb32, return_img_path
            )

        # Determine which data types we need
        need_fluor = any(ch in self._fluor_channel_to_idx for ch in used_channels)
        need_led = any(ch in self._led_channel_to_idx for ch in used_channels)

        # Bulk read: 2 zarr calls instead of N
        fluor_data = None
        led_data = None

        if (need_fluor or need_led) and self.zarr_dataset is None:
            raise RuntimeError(
                "Cannot read image: zarr dataset not loaded. "
                "Either load with load_zarr=True or use cached processed data."
            )

        if need_fluor:
            fluor_path = f"{base_path}/fluor/cell_{index}"
            fluor_data = self.zarr_dataset[fluor_path][:]

        if need_led:
            led_path = f"{base_path}/led_array/cell_{index}"
            led_data = self.zarr_dataset[led_path][:]

        # Select channels and stack
        selected_channels = []
        paths = [] if return_img_path else None

        for ch in used_channels:
            if ch in self._fluor_channel_to_idx:
                idx = self._fluor_channel_to_idx[ch]
                selected_channels.append(fluor_data[idx])
                if return_img_path:
                    paths.append(f"{base_path}/fluor/cell_{index}")
            elif ch in self._led_channel_to_idx:
                idx = self._led_channel_to_idx[ch]
                selected_channels.append(led_data[idx])
                if return_img_path:
                    paths.append(f"{base_path}/led_array/cell_{index}")

        # Stack into (H, W, C) format
        image = np.stack(selected_channels, axis=-1)

        if copy:
            image = np.ascontiguousarray(image)

        if return_img_path:
            return image, paths
        return image

    def _read_image_stacked_with_histology(
        self,
        index: int,
        used_channels: List[str],
        copy: bool,
        convert_histology_rgb32: bool,
        return_img_path: bool,
    ) -> Union[np.ndarray, Tuple[np.ndarray, List[str]]]:
        """Helper for stacking when histology (RGB) channels are included."""
        image_channels = []
        paths = []

        for channel_name in used_channels:
            img_i, image_path = self.read_image(
                index,
                channel=channel_name,
                copy=copy,
                convert_histology_rgb32=convert_histology_rgb32,
            )
            if channel_name != "histology":
                img_i = img_i[:, :, np.newaxis]
            image_channels.append(img_i)
            paths.append(image_path)

        image = np.concatenate(image_channels, axis=-1)
        del image_channels

        if return_img_path:
            return image, paths
        return image

    def get_indices(
        self,
        batch: Optional[int] = None,
        slide_replicate: Optional[int] = None,
        antibodies: Optional[Union[str, List[str]]] = None,
        has_matched_histology: bool = False,
        shuffle: bool = False,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """
        Returns an array of indices matching the specified criteria.

        Memory-optimized version using tensor-based filtering.
        """
        self._check_closed()

        # Start with all indices
        mask = torch.ones(self.size, dtype=torch.bool)

        if batch is not None and self._batch is not None:
            mask &= self._batch == batch

        if slide_replicate is not None and self._slide_replicate is not None:
            mask &= self._slide_replicate == slide_replicate

        if has_matched_histology and self._has_matched_histology is not None:
            mask &= self._has_matched_histology

        # For antibodies, we need to check each value (less efficient but necessary)
        if antibodies is not None and self._antibodies is not None:
            if isinstance(antibodies, str):
                antibodies = [antibodies]
            antibodies_set = set(antibodies)

            antibody_mask = torch.zeros(self.size, dtype=torch.bool)
            for i in range(self.size):
                if self._antibodies[i] in antibodies_set:
                    antibody_mask[i] = True
            mask &= antibody_mask

        # Get filtered indices
        indices = self._all_indices[mask].numpy()

        if shuffle:
            if seed is not None:
                np.random.seed(seed)
            np.random.shuffle(indices)

        return indices

    def get_corrected_fluor(self, indices: np.ndarray) -> np.ndarray:
        """Return the shading-corrected fluorescence images for given cell indices."""
        self._check_closed()

        names = [
            "Fluor_690-_shading_corrected",
            "Fluor_627-673_shading_corrected",
            "Fluor_585-625_shading_corrected",
            "Fluor_550-570_shading_corrected",
            "Fluor_500-550_shading_corrected",
            "Fluor_426-446_shading_corrected",
        ]
        return self.surface_marker_dataframe.loc[indices][names].to_numpy()

    def get_surface_marker_data(
        self, indices: np.ndarray
    ) -> Tuple[List[str], Optional[np.ndarray], List[str], np.ndarray]:
        """Return the surface marker data (demixed fluorescence spectra)."""
        self._check_closed()

        four_spectra_model_names = [
            "CD123/HLA-DR/CD14_full_model_unmixed",
            "CD3/CD19/CD56_full_model_unmixed",
            "CD45_full_model_unmixed",
            "CD16_full_model_unmixed",
        ]

        two_spectra_model_names = [
            "CD45_single_antibody_model_unmixed",
            "autofluor_single_antibody_model_unmixed",
            "CD123_single_antibody_model_unmixed",
            "CD19_single_antibody_model_unmixed",
            "CD56_single_antibody_model_unmixed",
            "CD14_single_antibody_model_unmixed",
            "CD16_single_antibody_model_unmixed",
            "HLA-DR_single_antibody_model_unmixed",
            "CD3_single_antibody_model_unmixed",
        ]

        four_spectra_data = self.surface_marker_dataframe.loc[indices][
            four_spectra_model_names
        ].to_numpy()

        if two_spectra_model_names[0] in self.surface_marker_dataframe.columns:
            two_spectra_data = self.surface_marker_dataframe.loc[indices][
                two_spectra_model_names
            ].to_numpy()
        else:
            two_spectra_data = None

        return (
            two_spectra_model_names,
            two_spectra_data,
            four_spectra_model_names,
            four_spectra_data,
        )

    def get_background(
        self,
        index: int,
        channel: str = "Brightfield",
        percentile: int = 50,
        dim: int = 128,
    ) -> np.ndarray:
        """
        Return a pixel-wise percentile background image.

        Memory-optimized version using tensor-based position lookup.
        """
        self._check_closed()

        if "MNIST" in str(self) or "tiny" in str(self):
            warnings.warn(f"Backgrounds not included in {self}")

        if percentile not in [5, 10, 20, 40, 50]:
            raise ValueError("percentile must be one of: [5, 10, 20, 40, 50]")

        image = self.backgrounds_and_shading[channel][f"{percentile}_percentile"]

        # Use tensor-based position lookup
        row = self._get_row_for_index(index)
        x = float(self._position_x[row])
        y = float(self._position_y[row])

        cropped = image[
            ...,
            int(y) - dim // 2 : int(y) + dim // 2,
            int(x) - dim // 2 : int(x) + dim // 2,
        ]
        return cropped

    def get_cell_type_classification_data(
        self, ten_class_version: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get data for cell type classification.

        Note: This method accesses the surface_marker_dataframe and should
        only be called from the main process, not from DataLoader workers.
        """
        self._check_closed()

        marked_names = [
            name
            for name in self.surface_marker_dataframe.columns
            if "selection_gated" in name
        ]
        cluster_indices = {}
        for i, col in enumerate(marked_names):
            indices = self.surface_marker_dataframe[
                self.surface_marker_dataframe[col]
            ].index.tolist()
            cluster_indices[i] = indices

        global_indices = np.concatenate(list(cluster_indices.values()))
        cluster_labels = np.concatenate(
            [
                np.ones(len(indices), dtype=np.int32) * i
                for i, indices in cluster_indices.items()
            ]
        )

        if ten_class_version:
            return global_indices, cluster_labels
        else:
            new_labels = np.empty(len(cluster_labels), dtype=np.int32)

            for idx, label in enumerate(cluster_labels):
                if label == 0:
                    new_labels[idx] = 0
                elif label in (1, 2, 3):
                    new_labels[idx] = 1
                elif label in (7, 8, 9):
                    new_labels[idx] = 2
                else:
                    new_labels[idx] = -1

            mask = new_labels != -1
            return global_indices[mask], new_labels[mask]


class BsccmDataset(CellDataset):
    """Dataset for handling BSCCM multichannel image data.

    This dataset class handles loading and preprocessing of BSCCM multichannel
    image data with support for both fluorescence and LED array imaging
    modalities. It extends CellDataset to support BSCCM-specific data
    structures and cell type classification tasks.

    This implementation uses torch.Tensor-based serialization to avoid the
    "copy-on-read" memory issue when using DataLoader with num_workers > 0.
    All large data structures (samples, indices, labels) are stored in
    torch.Tensors which are automatically moved to shared memory by PyTorch's
    ForkingPickler.

    Based on the Berkeley Single Cell Computational Microscopy (BSCCM) dataset:

    - GitHub: https://github.com/Waller-Lab/BSCCM/tree/main
    - Paper: Pinkard, Henry, et al. "The berkeley single cell computational
      microscopy (bsccm) dataset." arXiv preprint arXiv:2402.06191 (2024).

    Parameters
    ----------
    image_path : str
        Path to the image data directory.
    cache_path : str, optional
        Path to cache directory. If None, no cache is read or written.
    transform : callable, optional
        Transform to apply to images.
    target_transform : callable, optional
        Transform to apply to targets.
    selected_channels : list of int or list of str, optional
        List of selected channel indices (int) or data type names (str).
        If str, can include 'fluorescence' and/or 'led_array'.
    center_crop : bool, optional
        Whether to apply center cropping. Default is False.
    fraction_for_mean_std : float, optional
        Fraction of data to use for computing mean and std. Default is 0.1.
    include_labels : bool or str, optional
        Controls whether and how to include labels in the dataset:
        - False: No labels included.
        - "three_classes" or True: Three-class cell type classification.
        - "ten_classes": Ten-class cell type classification (default).
    device : str, optional
        Device to use for computations. Default is "cpu".
    intensity_normalization_target : str, optional
        Target for intensity normalization.
    cache_data : bool, optional
        Whether to cache processed data to disk. Default is False.

    Attributes
    ----------
    dataset : BSCCM
        The underlying BSCCM data handler.
    used_channels : list
        List of channel names used.
    N : int
        Number of samples in the dataset.

    Examples
    --------
    >>> with BsccmDataset("/path/to/data") as dataset:
    ...     dataloader = DataLoader(dataset, batch_size=32, num_workers=4)
    ...     for batch in dataloader:
    ...         pass  # process batch
    """

    def __init__(
        self,
        image_path: str,
        cache_path: Optional[str] = None,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        selected_channels: Optional[Union[List[int], List[str]]] = None,
        center_crop: bool = False,
        fraction_for_mean_std: float = 0.1,
        include_labels: Union[bool, str] = "ten_classes",
        device: str = "cpu",
        intensity_normalization_target: Optional[str] = "image",
        cache_data: bool = False,
        pretrain_split_cache: Optional[str] = None,
        exclude_labeled: bool = False,
        supervised_split_file: Optional[str] = None,
        label_map_file: Optional[str] = None,
        **kwargs,
    ) -> None:
        """
        Notes
        -----
        exclude_labeled : bool, optional
            If True (and include_labels is False), exclude samples that have
            cell-type annotations (~2.5% of BSCCM) from the dataset. Use this
            for self-supervised pretraining when the labeled subset must be
            held out for downstream supervised evaluation. Default is False
            (use all valid samples). Has no effect when include_labels is
            truthy (supervised mode already filters to labeled samples).
        """
        self._closed = False
        self.image_path = image_path

        # Normalize include_labels parameter
        if include_labels is True:
            include_labels = "ten_classes"
        elif include_labels not in ["three_classes", "ten_classes", False]:
            raise ValueError(
                f"include_labels must be False, 'three_classes', or 'ten_classes', got {include_labels}"
            )

        self.include_labels = include_labels
        self.exclude_labeled = exclude_labeled

        # Check if processed cache exists to skip zarr loading
        process_path = Path(self.image_path) / "processed"
        skip_zarr = (
            cache_data and process_path.exists() and any(process_path.glob("data_*.pt"))
        )

        # Use cache_index=False to avoid loading full index into memory
        # Skip zarr loading if we have cached processed data
        self.dataset = BSCCM(
            self.image_path, cache_index=False, load_zarr=not skip_zarr
        )

        # Store valid_indices as torch.Tensor for shared memory support
        valid_indices_np = self.dataset.get_indices(has_matched_histology=False)
        self._valid_indices = torch.from_numpy(valid_indices_np.astype(np.int64))

        # Pretraining-only: exclude labeled samples so they remain held out
        # for downstream supervised evaluation. Uses the union of 10-class
        # and 3-class labeled sets to ensure no labeled sample leaks into
        # pretraining regardless of which classification head is used later.
        if self.exclude_labeled and not self.include_labels:
            labeled_10, _ = self.dataset.get_cell_type_classification_data(
                ten_class_version=True
            )
            labeled_3, _ = self.dataset.get_cell_type_classification_data(
                ten_class_version=False
            )
            labeled_all = set(labeled_10.tolist()) | set(labeled_3.tolist())
            valid_set = set(self._valid_indices.tolist())
            keep = sorted(valid_set - labeled_all)
            print(
                f"BSCCM exclude_labeled=True: filtered to {len(keep)} unlabeled "
                f"samples (removed {len(valid_set) - len(keep)} labeled, "
                f"from {len(valid_set)} total)"
            )
            self._valid_indices = torch.tensor(keep, dtype=torch.int64)

        # Filter to labeled-only samples for supervised training
        if self.include_labels:
            if supervised_split_file is not None:
                # Use an externally provided split file with original BSCCM
                # indices (keys: train_idx, val_idx, test_idx) and a separate
                # cellid_to_label mapping for labels.
                with open(supervised_split_file) as f:
                    ext_split = json.load(f)

                all_orig_indices = sorted(
                    set(ext_split["train_idx"])
                    | set(ext_split["val_idx"])
                    | set(ext_split["test_idx"])
                )
                self._valid_indices = torch.tensor(all_orig_indices, dtype=torch.int64)

                # Build index mapping: original BSCCM index -> sequential index
                orig_to_seq = {orig: seq for seq, orig in enumerate(all_orig_indices)}
                train_seq = sorted(orig_to_seq[i] for i in ext_split["train_idx"])
                val_seq = sorted(orig_to_seq[i] for i in ext_split["val_idx"])
                test_seq = sorted(orig_to_seq[i] for i in ext_split["test_idx"])

                print(
                    f"BSCCM supervised split (from {supervised_split_file}): "
                    f"{len(train_seq)} train, {len(val_seq)} val, "
                    f"{len(test_seq)} test (from {len(all_orig_indices)} labeled total)"
                )
                if len(val_seq) == 0:
                    print(
                        "  FULL-TRAIN MODE: val is empty, all non-test data used for training"
                    )

                # Load external label mapping (cellid -> label)
                if label_map_file is None:
                    raise ValueError(
                        "label_map_file is required when supervised_split_file is provided"
                    )
                with open(label_map_file) as f:
                    cellid_to_label = json.load(f)

                # Build label lookup tensor from external mapping
                max_idx = max(all_orig_indices) + 1
                self._label_lookup = torch.full((max_idx,), -1, dtype=torch.int32)
                for cid, label in cellid_to_label.items():
                    # cell_id format: "bsccm_{index}"
                    orig_idx = int(cid.split("_")[1])
                    if orig_idx < max_idx:
                        self._label_lookup[orig_idx] = label
                self._external_label_lookup = True

                # Validate all split indices have valid labels
                missing_labels = [
                    idx for idx in all_orig_indices if self._label_lookup[idx] == -1
                ]
                if missing_labels:
                    raise ValueError(
                        f"{len(missing_labels)} samples in split have no label "
                        f"in {label_map_file}. First 5: {missing_labels[:5]}"
                    )

                # Write CellDatamodule-compatible split cache: the datamodule reads the
                # split from there, so without a cache path it would be ignored.
                if cache_path is None:
                    raise ValueError(
                        "supervised_split_file requires a cache_path: the split is "
                        "handed to the datamodule through its split cache."
                    )
                os.makedirs(cache_path, exist_ok=True)
                cache_name = os.path.basename(cache_path)
                split_file = os.path.join(cache_path, f"{cache_name}_splits.json")
                write_json_atomic(
                    split_file, {"train": train_seq, "val": val_seq, "test": test_seq}
                )
                print(f"Wrote supervised split cache: {split_file}")

            else:
                # Default path: use get_cell_type_classification_data
                ten_class = self.include_labels == "ten_classes"
                labeled_indices, _ = self.dataset.get_cell_type_classification_data(
                    ten_class_version=ten_class
                )
                labeled_set = set(labeled_indices.tolist())
                valid_set = set(self._valid_indices.tolist())
                keep = sorted(valid_set & labeled_set)
                self._valid_indices = torch.tensor(keep, dtype=torch.int64)
                self._external_label_lookup = False

                # If a pretraining split cache is provided, pre-create a
                # deterministic supervised split based on the pretraining splits
                if pretrain_split_cache is not None:
                    with open(pretrain_split_cache) as f:
                        pretrain_splits = json.load(f)
                    pretrain_train_set = set(int(i) for i in pretrain_splits["train"])
                    pretrain_val_set = set(int(i) for i in pretrain_splits["val"])

                    keep_list = keep
                    train_seq, pretrain_val_seq = [], []
                    for seq_idx, orig_idx in enumerate(keep_list):
                        if orig_idx in pretrain_train_set:
                            train_seq.append(seq_idx)
                        elif orig_idx in pretrain_val_set:
                            pretrain_val_seq.append(seq_idx)

                    val_seq, test_seq = sklearn_split(
                        pretrain_val_seq, test_size=0.5, random_state=42
                    )

                    print(
                        f"BSCCM supervised split (from pretraining splits): "
                        f"{len(train_seq)} train, {len(val_seq)} val, "
                        f"{len(test_seq)} test (from {len(keep)} labeled total)"
                    )

                    if cache_path is not None:
                        os.makedirs(cache_path, exist_ok=True)
                        cache_name = os.path.basename(cache_path)
                        split_file = os.path.join(
                            cache_path, f"{cache_name}_splits.json"
                        )
                        write_json_atomic(
                            split_file,
                            {
                                "train": train_seq,
                                "val": sorted(val_seq),
                                "test": sorted(test_seq),
                            },
                        )
                        print(f"Wrote supervised split cache: {split_file}")
                else:
                    print(
                        f"BSCCM supervised mode: filtered to {len(keep)} labeled samples "
                        f"(from {len(valid_indices_np)} total)"
                    )

        self.N = len(self._valid_indices)

        # Build available channels list
        self.available_channels = []
        for d in self.dataset.data_types:
            if d != "histology":
                self.available_channels.extend(
                    self.dataset.global_metadata[d]["channel_names"]
                )

        # Determine used channels
        self.used_channels = []
        if selected_channels is None:
            self.used_channels = list(self.available_channels)
        else:
            if isinstance(selected_channels[0], int):
                self.used_channels = [
                    self.available_channels[i] for i in selected_channels
                ]
            elif isinstance(selected_channels[0], str):
                for d in selected_channels:
                    if d != "histology":
                        self.used_channels.extend(
                            self.dataset.global_metadata[d]["channel_names"]
                        )
                # Convert to list of ints for compatibility with parent class
                selected_channels = list(range(len(self.used_channels)))
            else:
                raise ValueError(
                    "selected_channels should be either list of ints or list of str ('fluorescence' or 'led_array')"
                )

        self.include_labels = include_labels

        # Create optimized data structures for multi-worker DataLoader
        self._create_optimized_samples()

        # Create self.samples for compatibility with parent class
        # This is a lightweight reference that won't be used in workers
        self.samples = self._create_samples_list()

        # Set up cache path BEFORE super().__init__() so it's available when
        # _read_data is called during parent initialization
        self.cache_data = cache_data
        if cache_data:
            self.process_path = Path(self.image_path) / "processed"
            self.process_path.mkdir(parents=True, exist_ok=True)
        else:
            self.process_path = None

        super().__init__(
            data_path=image_path,
            cache_path=cache_path,
            transform=transform,
            target_transform=target_transform,
            selected_channels=selected_channels,
            center_crop=center_crop,
            fraction_for_mean_std=fraction_for_mean_std,
            include_labels=include_labels,
            device=device,
            intensity_normalization_target=intensity_normalization_target,
        )

        # Restore samples after parent class __init__ may have overwritten them
        self.samples = self._create_samples_list()

    def _create_optimized_samples(self) -> None:
        """
        Create memory-optimized data structures for multi-worker DataLoader.

        This stores paths and labels in torch.Tensors to avoid copy-on-read
        issues when using multiprocessing.
        """
        # Create label lookup tensor
        # Skip if already built from external split file (supervised_split_file path)
        if getattr(self, "_external_label_lookup", False):
            pass  # _label_lookup already set by __init__
        elif self.include_labels:
            ten_class_version = self.include_labels == "ten_classes"
            (
                indices_for_labeled_imgs,
                labels,
            ) = self.dataset.get_cell_type_classification_data(
                ten_class_version=ten_class_version
            )

            max_idx = (
                max(int(self._valid_indices.max()), int(indices_for_labeled_imgs.max()))
                + 1
            )
            self._label_lookup = torch.full((max_idx,), -1, dtype=torch.int32)
            label_indices = torch.from_numpy(indices_for_labeled_imgs.astype(np.int64))
            label_values = torch.from_numpy(labels.astype(np.int32))
            self._label_lookup[label_indices] = label_values
        else:
            self._label_lookup = None

        # Create serialized paths list using TensorSerializedList
        paths = []
        for valid_idx in self._valid_indices.tolist():
            path_i, _, _ = self.dataset._get_image_path_and_contrast_type(
                valid_idx, channel="Fluor_690-"
            )
            paths.append(path_i)

        self._paths = TensorSerializedList(paths)

        # Clear intermediate data
        del paths

    def _create_samples_list(self) -> List[Tuple[str, Optional[int]]]:
        """
        Create a samples list for compatibility with parent class.

        Note: This list is only used for compatibility and should not be
        accessed in worker processes. The actual data access uses the
        optimized tensor-based structures.

        Returns
        -------
        List[Tuple[str, Optional[int]]]
            List of (path, label) tuples
        """
        samples = []
        for idx in range(self.N):
            valid_idx = int(self._valid_indices[idx])
            path = self._paths[idx]
            if self.include_labels:
                label = int(self._label_lookup[valid_idx])
                samples.append((path, label))
            else:
                samples.append((path, None))
        return samples

    def __len__(self) -> int:
        return self.N

    def __enter__(self) -> "BsccmDataset":
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        """Context manager exit with cleanup."""
        self.close()
        return False

    def __del__(self):
        """Destructor to ensure resources are released."""
        self.close()

    def close(self) -> None:
        """
        Release all resources held by this dataset.

        This method is idempotent - calling it multiple times is safe.
        After closing, the dataset should not be used.
        """
        if self._closed:
            return

        self._closed = True

        # Close the underlying BSCCM dataset
        if hasattr(self, "dataset") and self.dataset is not None:
            try:
                self.dataset.close()
            except Exception:
                pass  # Ignore errors during cleanup
            self.dataset = None

        # Clear tensor-based structures
        if hasattr(self, "_valid_indices"):
            self._valid_indices = None
        if hasattr(self, "_label_lookup"):
            self._label_lookup = None
        if hasattr(self, "_paths"):
            self._paths = None

        # Clear sample lists
        if hasattr(self, "samples"):
            self.samples = None

        # Suggest garbage collection
        gc.collect()

    def _check_closed(self) -> None:
        """Raise an error if the dataset has been closed."""
        if self._closed:
            raise RuntimeError("Cannot use BsccmDataset after it has been closed")

    @staticmethod
    def make_dataset(
        directory: Union[str, Path],
        class_to_idx: dict[str, int],
        extensions: Optional[tuple[str, ...]] = None,
        is_valid_file: Optional[Callable[[str], bool]] = None,
        allow_empty: bool = False,
    ) -> list[tuple[str, int]]:
        """Placeholder to satisfy parent class requirements."""
        return ["empty1", "empty2"]

    def _read_data(self, idx: int) -> Tuple[torch.Tensor, Optional[int], str, int]:
        """Read and preprocess image data for a given index.

        This method loads the image file from the BSCCM dataset, stacks the
        selected channels, and extracts labels if available for cell type
        classification.

        Memory Optimization
        -------------------
        This method uses tensor-based lookups instead of Python dictionaries
        and lists to avoid copy-on-read issues in worker processes.

        Parameters
        ----------
        idx : int
            Index of the sample to read

        Returns
        -------
        Tuple[torch.Tensor, Optional[int], str, int]
            A tuple containing:
            - img_tensor : torch.Tensor
                Processed image tensor with shape (H, W, C) containing stacked channels
            - labels : int or None
                Label for the image if include_labels is True, None otherwise
            - cell_id : str
                Unique cell identifier
            - current_channels : int
                Number of channels in the image (without any padding)
        """
        self._check_closed()

        # Get valid index from tensor (no Python object access)
        # Must happen before cache lookup since cache is keyed by valid_index
        valid_index = int(self._valid_indices[idx])

        # Check if cached data exists - load from cache to avoid zarr access
        # Use _bsccm_process_path (set by __getitem__) or fall back to process_path
        cache_dir = getattr(self, "_bsccm_process_path", None) or self.process_path
        if cache_dir is not None:
            cache_file = cache_dir / f"data_{valid_index}.pt"
            if cache_file.exists():
                try:
                    cached = torch.load(cache_file, weights_only=False)
                    # Override cached label with _label_lookup (cache may have
                    # been created during pretraining with include_labels=False)
                    if self.include_labels and self._label_lookup is not None:
                        label = int(self._label_lookup[valid_index])
                    elif len(cached) >= 4:
                        label = cached[1]
                    else:
                        label = cached[1]
                    if len(cached) >= 4:
                        return cached[0], label, cached[2], cached[3]
                    elif len(cached) >= 3:
                        return cached[0], label, cached[2], cached[0].shape[-1]
                except Exception:
                    pass  # Fall through to read from source

        # Read image data
        # Note: read_image_stacked_channels returns a list of paths when return_img_path=True
        # We only need a single cell identifier, not the full list
        image_np = self.dataset.read_image_stacked_channels(
            valid_index, channels=self.used_channels, return_img_path=False
        )
        # Use the valid_index as a unique cell identifier
        cell_id = f"bsccm_{valid_index}"

        # Get label from tensor lookup (no Python dict access)
        if self.include_labels and self._label_lookup is not None:
            labels = int(self._label_lookup[valid_index])
        else:
            labels = None

        # Convert to tensor efficiently
        image_np = np.ascontiguousarray(image_np)
        img_tensor = torch.from_numpy(image_np).half()
        current_channels = img_tensor.shape[-1]

        # Free numpy array
        del image_np

        return img_tensor, labels, cell_id, current_channels

    def __getitem__(self, idx: int) -> Any:
        """
        Get a sample from the dataset.

        Temporarily disables the parent class's process_path cache so that
        _read_data is called directly. This is necessary because the parent
        cache keys by sequential idx, but BsccmDataset's _read_data cache
        keys by valid_index (the actual BSCCM sample index). The _read_data
        cache also applies the correct label from _label_lookup.
        """
        self._check_closed()
        # Save process_path for _read_data's own cache, but hide it from
        # the parent __getitem__ which would use idx-based caching.
        saved = self.process_path
        self._bsccm_process_path = saved
        self.process_path = None
        try:
            return super().__getitem__(idx)
        finally:
            self.process_path = saved
            self._bsccm_process_path = None
