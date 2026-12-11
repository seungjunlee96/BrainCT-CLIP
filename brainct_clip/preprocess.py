"""DICOM to model-ready tensor: the preprocessing pipeline of the Methods.

Applied in this order, which is the order the Methods states:

1. DICOM to NIfTI with dcm2niix, reoriented to radiological convention;
2. voxel intensities clipped to the Hounsfield range [-1024, 3071];
3. trilinear resampling to 0.4 x 0.4 x 5 mm;
4. axial slices center-cropped and resized to 224 x 224.

The fixed 32-slice input is assembled later, by ``brainct_clip.prepare_volume``:
it clamps to [-1000, 3072] HU, reverses the slice order, keeps the first 32
slices, and zero-pads a shorter volume.

The learnable CT-windowing module and BiomedCLIP's channel normalization are
applied inside the model, not here, because the window level and width are
trained parameters (see ``brainct_clip/windowing.py``).

    python -m brainct_clip.preprocess \
        --dicom-root /path/to/dicom --output-root /path/to/tensors
"""

import argparse
import itertools
import logging
import pickle
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
import pydicom
import torch
import torch.nn.functional as F
from p_tqdm import p_map
from pydra.tasks.dcm2niix import Dcm2Niix

logging.getLogger("pydicom").setLevel(logging.ERROR)


def save_pkl(data: object, path: str | Path) -> None:
    with Path(path).open("wb") as f:
        pickle.dump(data, f)


def load_pkl(path: str | Path) -> object:
    with Path(path).open("rb") as f:
        return pickle.load(f)


def worker_preprocess(args: Tuple[str, Path, Path]) -> Tuple[list[dict], list[dict]]:
    """
    Worker function that runs in a separate process.
    It creates its own DICOMPreprocessor instance to avoid deadlocks.
    """
    patient_id, dcm_dir, preprocessed_data_dir = args
    preprocessor = DICOMPreprocessor()
    return preprocessor.preprocess(patient_id, dcm_dir, preprocessed_data_dir)


class DICOMPreprocessor:
    def __init__(
        self,
        target_size: Tuple[int, int] = (224, 224),
        target_spacing: Tuple[float, float, float] = (5.0, 0.4, 0.4),
        num_cpus: Optional[int] = None,
    ) -> None:
        self.target_size = target_size
        self.target_spacing = target_spacing
        self.num_cpus = num_cpus

    def preprocess_all(
        self,
        patient_ids: List[str],
        dcm_dirs: List[Path],
        preprocessed_data_dirs: List[Path],
    ) -> Tuple[List[List[dict]], List[List[dict]]]:
        assert len(patient_ids) == len(dcm_dirs) == len(preprocessed_data_dirs), (
            "Length of patient_ids, dcm_dirs, and preprocessed_data_dirs must be the same."
        )

        args_list = list(zip(patient_ids, dcm_dirs, preprocessed_data_dirs, strict=True))

        results = p_map(
            worker_preprocess,
            args_list,
            num_cpus=self.num_cpus,
            desc="Processing DICOM files",
        )

        series_infos = [result[0] for result in results]
        failed_series_infos = [result[1] for result in results]
        return series_infos, failed_series_infos

    def preprocess(
        self,
        patient_id: str,
        dcm_dir: Path,
        preprocessed_data_dir: Path,
    ) -> Tuple[List[dict], List[dict]]:
        series_infos: List[dict] = []
        failed_series_info: List[dict] = []

        def failure(series_uid, message):
            return {
                "patient_id": patient_id,
                "dcm_dir": dcm_dir,
                "series_uid": series_uid,
                "error_msg": message,
            }

        try:
            dcms_by_series_uid = self.load_dcms_by_series_uid(dcm_dir, sort=True)
        except Exception as e:
            logging.exception(f"Could not read the DICOM files in {dcm_dir}")
            failed_series_info.append(failure(None, f"Could not read the DICOM files: {e!r}"))
            return series_infos, failed_series_info

        if not dcms_by_series_uid:
            failed_series_info.append(failure(None, "No DICOM series found."))
            return series_infos, failed_series_info

        # Each series succeeds or is recorded as failed on its own, so an error
        # in one never drops the examination's other series from both tables.
        for series_uid, dcm_series in dcms_by_series_uid.items():
            try:
                info, failed = self._preprocess_series(
                    patient_id, dcm_dir, preprocessed_data_dir, series_uid, dcm_series
                )
            except Exception as e:
                logging.exception(
                    f"An error occurred while processing {dcm_dir} / {series_uid}"
                )
                info, failed = None, failure(series_uid, f"Unexpected error: {e!r}")
            if info is not None:
                series_infos.append(info)
            if failed is not None:
                failed_series_info.append(failed)
        return series_infos, failed_series_info

    def _preprocess_series(
        self,
        patient_id: str,
        dcm_dir: Path,
        preprocessed_data_dir: Path,
        series_uid: str,
        dcm_series: dict,
    ) -> Tuple[Optional[dict], Optional[dict]]:
        """One series: ``(series_info, None)`` on success, ``(None, failure)`` otherwise."""
        series_dir = Path(preprocessed_data_dir) / series_uid
        series_info_path = series_dir / "series_info.pkl"

        if series_info_path.exists():
            series_info = load_pkl(series_info_path)
            return series_info, None

        compatible, error_msg = self.is_compatible(dcm_series)
        if not compatible:
            logging.warning(f"No valid DICOM files found in {dcm_dir}...")
            shutil.rmtree(series_dir, ignore_errors=True)
            return None, {
                "patient_id": patient_id,
                "dcm_dir": dcm_dir,
                "series_uid": series_uid,
                "error_msg": error_msg,
            }

        dicom_series_dir = series_dir / "DICOM"
        dicom_series_dir.mkdir(exist_ok=True, parents=True)
        for dcm_filepath in dcm_series:
            shutil.copyfile(dcm_filepath, dicom_series_dir / dcm_filepath.name)

        output_dir = series_dir / "NIfTI"
        nii_file = self.convert_dicom_to_nifti(dicom_series_dir, output_dir)
        nii_file = self.winsorization(nii_file)

        zooms = nib.load(nii_file).header.get_zooms()
        slice_thickness = zooms[2]
        pixel_spacing = zooms[:2]

        volume = self.preprocess_nii(nii_file)
        compatible, error_msg = self.volume_sanity_check(volume)
        if not compatible:
            logging.warning(f"Volume sanity check failed for {dcm_dir}: {error_msg}")
            shutil.rmtree(series_dir, ignore_errors=True)
            return None, {
                "patient_id": patient_id,
                "dcm_dir": dcm_dir,
                "series_uid": series_uid,
                "error_msg": error_msg,
            }

        tensor_dir = series_dir / "TENSOR"
        tensor_dir.mkdir(exist_ok=True, parents=True)
        torch.save({"volume": volume}, tensor_dir / "data.pt")

        series_info = {
            "SeriesInstanceUID": series_uid,
            "PatientID": patient_id,
            "SeriesPath": str(series_dir),
            "SeriesCount": volume.shape[0],
            "TensorPath": str(tensor_dir / "data.pt"),
            "DCMCount": len(dcm_series),
            "SliceThickness": slice_thickness,
            "PixelSpacing": pixel_spacing,
        }
        save_pkl(series_info, series_dir / "series_info.pkl")
        return series_info, None

    def load_dcms_by_series_uid(
        self, dcm_dir: Path, sort: bool
    ) -> Dict[str, Dict[Path, pydicom.Dataset]]:
        # Every file, not only *.dcm: PACS exports often have no extension
        # (IM0001). Files that are not DICOM fail to read or carry no
        # SeriesInstanceUID, and dcm_sanity_check drops them.
        dcm_series = {}
        for dcm_filepath in sorted(p for p in Path(dcm_dir).rglob("*") if p.is_file()):
            try:
                dcm_series[dcm_filepath] = pydicom.dcmread(dcm_filepath, force=True)
            except Exception as e:
                logging.warning(f"Not read as DICOM: {dcm_filepath} ({e})")
        dcm_series = self.dcm_sanity_check(dcm_series)
        dcms_by_series_uid = self.group_by_series_uid(dcm_series)
        if sort:
            dcms_by_series_uid = self.sort_dcms(dcms_by_series_uid)
        return dcms_by_series_uid

    def dcm_sanity_check(self, dcm_series: dict) -> dict:
        valid_dcm_series = {}
        for dcm_filepath, dcm in dcm_series.items():
            if not hasattr(dcm, "SeriesInstanceUID"):
                logging.warning(f"SeriesInstanceUID not found in {dcm_filepath}. Skipping...")
                continue

            # Remove localizer
            if hasattr(dcm, "ImageType") and "LOCALIZER" in dcm.ImageType:
                logging.warning(f"Localizer found in {dcm_filepath}. Skipping...")
                continue

            valid_dcm_series[dcm_filepath] = dcm

        return valid_dcm_series

    def group_by_series_uid(self, dcm_series):
        dcms_by_series_uid = {}
        for dcm_filepath, dcm in dcm_series.items():
            if not hasattr(dcm, "SeriesInstanceUID"):
                logging.warning(f"SeriesInstanceUID not found in {dcm_filepath}. Skipping...")
                continue
            series_uid = str(dcm.SeriesInstanceUID)

            if series_uid not in dcms_by_series_uid:
                dcms_by_series_uid[series_uid] = {}

            dcms_by_series_uid[series_uid][dcm_filepath] = dcm
        return dcms_by_series_uid

    def sort_dcms(self, dcms_by_series_uid):
        for series_uid, dcm_series in dcms_by_series_uid.items():
            if all(hasattr(dcm, "InstanceNumber") for dcm in dcm_series.values()):
                dcms_by_series_uid[series_uid] = dict(
                    sorted(dcm_series.items(), key=lambda x: int(x[1].InstanceNumber))
                )
            elif all(hasattr(dcm, "SliceLocation") for dcm in dcm_series.values()):
                dcms_by_series_uid[series_uid] = dict(
                    sorted(dcm_series.items(), key=lambda x: x[1].SliceLocation)
                )
            elif all(hasattr(dcm, "ImagePositionPatient") for dcm in dcm_series.values()):
                dcms_by_series_uid[series_uid] = dict(
                    sorted(
                        dcm_series.items(), key=lambda x: float(x[1].ImagePositionPatient[2])
                    )
                )
            else:
                logging.warning(
                    f"Cannot sort DICOM files in series {series_uid} by InstanceNumber or SliceLocation."
                )
                raise ValueError("Cannot sort DICOM files by InstanceNumber or SliceLocation.")
        return dcms_by_series_uid

    def convert_dicom_to_nifti(self, dcm_dir: Path, output_dir: Path):
        """
        Convert DICOM files to NIfTI format using pydra-dcm2niix.

        Parameters:
        dcm_dir (Path): The directory containing DICOM files.
        output_dir (Path): The directory to save the converted NIfTI files.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        task = Dcm2Niix(
            in_dir=str(dcm_dir),
            out_dir=str(output_dir),
            merge="y",
            bids_sidecar="y",
            compress="y",
            overwrite="y",
            single_file="y",
            tilt_correction="y",
            reorient="y",
        )

        result = task()
        if result.errored:
            raise RuntimeError(f"Conversion failed for {dcm_dir}: {result.output.stderr}")

        nii_files = list(output_dir.rglob("*.nii*"))
        for nii_file in nii_files:
            if "_Tilt" in nii_file.name:
                print("Gantry tilt correction applied")
            if "_Eq" in nii_file.name:
                print("Variable slice thickness correction applied")

        return sorted(nii_files, key=lambda x: x.stat().st_mtime)[-1]

    def winsorization(self, nii_file):
        """
        1. Winsorize the data to [-1024, 3071]
        2. Set scl_slope and scl_inter to 1 and 0 respectively
        """
        nii = nib.load(nii_file)
        img = nii.get_fdata()

        # Winsorization of the data to [-1024, 3071]
        img = np.clip(img, -1024, 3071)

        # Set scl_slope and scl_inter to 1 and 0 respectively
        nii.header.set_slope_inter(1, 0)

        # Save the winsorized NIfTI file
        if "nii.gz" in nii_file.name:
            winsorized_nii_file = str(nii_file).replace(".nii.gz", "_winsorized.nii.gz")

        else:
            raise ValueError("Invalid NIfTI file format. Must be .nii.gz")

        nib.save(nib.Nifti1Image(img, nii.affine, nii.header), winsorized_nii_file)

        return winsorized_nii_file

    def is_compatible(self, dcm_series: dict):
        # Check that the DICOM files have the same modality
        if not self.check_modality(dcm_series):
            return (
                False,
                "Incompatible DICOM files: Multiple modalities found or modality is not CT.",
            )

        if len(dcm_series) < 10:
            return False, "Incompatible DICOM files: Less than 10 DICOM files found."

        # Check that the DICOM files have the same pixel spacing
        if not self.check_pixel_spacing(dcm_series):
            return False, "Incompatible DICOM files: Different pixel spacings found."

        # Check that the DICOM files have the same slice thickness. The Methods
        # exclude such series, and the run that built the study's pre-training
        # volumes rejected series with this message; the check was missing from
        # the code committed afterwards.
        if not self.check_slice_thickness(dcm_series):
            return False, "Incompatible DICOM files: Different slice thicknesses found."

        # Check if the DICOM files are axial
        if not self.check_axial(dcm_series):
            return False, "Incompatible DICOM files: ImageOrientationPatient is not axial."

        return True, None

    def check_modality(self, dcm_series: dict) -> bool:
        modality = {dcm.Modality for dcm in dcm_series.values()}
        if len(modality) != 1:
            logging.error(f"Incompatible DICOM files: Multiple modalities found: {modality}")
            return False
        modality = modality.pop()
        if modality != "CT":
            logging.error(f"Incompatible DICOM files: Modality is not CT. Found {modality}.")
            return False
        return True

    def check_pixel_spacing(self, dcm_series: dict) -> bool:
        pixel_spacings = {
            tuple(float(value) for value in dcm.PixelSpacing) for dcm in dcm_series.values()
        }
        if len(pixel_spacings) != 1:
            logging.error(
                f"Incompatible DICOM files: Different pixel spacings with values: {pixel_spacings}"
            )
            return False
        return True

    def check_slice_thickness(self, dcm_series: dict) -> bool:
        thicknesses = {
            float(dcm.SliceThickness)
            if getattr(dcm, "SliceThickness", None) not in (None, "")
            else None
            for dcm in dcm_series.values()
        }
        if len(thicknesses) != 1:
            logging.error(
                f"Incompatible DICOM files: Different slice thicknesses with values: {thicknesses}"
            )
            return False
        return True

    def check_axial(self, dcm_series: dict) -> bool:
        if all(hasattr(dcm, "ImagePositionPatient") for dcm in dcm_series.values()):
            image_orientation = np.array(
                [
                    [float(value) for value in dcm.ImageOrientationPatient]
                    for dcm in dcm_series.values()
                ]
            ).mean(axis=0)
            if not self.is_axial(image_orientation):
                logging.error(
                    f"Incompatible DICOM files: ImageOrientationPatient is not axial: {image_orientation}"
                )
                return False
        return True

    def is_axial(self, image_orientation, threshold=45) -> bool:
        row_cosine = np.array(image_orientation[:3])
        col_cosine = np.array(image_orientation[3:])

        # Calculate the normal vector to the image plane
        normal = np.cross(row_cosine, col_cosine)

        # Calculate the angle between the normal vector and the z-axis
        z_axis = np.array([0, 0, 1])
        cos_angle = np.dot(normal, z_axis) / (np.linalg.norm(normal) * np.linalg.norm(z_axis))
        angle = np.arccos(cos_angle) * (180 / np.pi)  # Convert to degrees

        # Check if the angle is within the threshold to be considered axial
        return abs(angle) < threshold

    def resize(self, volume):
        """
        Resize the batch of volume to the target size.

        Parameters:
        volume (torch.Tensor): The batch of volume to resize with shape [D, H, W].

        Returns:
        resized_volume (torch.Tensor): The resized batch of volume with shape [D, target_H, target_W].
        """
        return F.interpolate(
            volume.unsqueeze(1),  # Add channel dimension
            size=self.target_size,
            mode="bilinear",
            align_corners=False,
            antialias=True,
        ).squeeze(1)  # Remove channel dimension

    def center_crop(self, volume):
        """
        Center crop the volume to the target size.

        Parameters:
        volume (torch.Tensor): The volume to center crop with shape [D, H, W].

        Returns:
        cropped_volume (torch.Tensor): The center cropped volume with shape [D, target_H, target_W].
        """
        _, H, W = volume.shape
        target_H, target_W = min(H, W), min(H, W)

        pad_H = max(target_H - H, 0)
        pad_W = max(target_W - W, 0)

        volume = F.pad(
            volume,
            (pad_W // 2, pad_W - pad_W // 2, pad_H // 2, pad_H - pad_H // 2),
            value=-1024,  # Hounsfield unit for air
        )

        start_H = (volume.shape[1] - target_H) // 2
        start_W = (volume.shape[2] - target_W) // 2

        return volume[:, start_H : start_H + target_H, start_W : start_W + target_W]

    def volume_sanity_check(self, volume):
        """
        Perform a sanity check on the volume.

        Parameters:
        volume (torch.Tensor): The volume to check.

        Returns:
        tuple: (bool, str) indicating whether the volume is compatible and an error message if not.
        """
        if torch.isnan(volume).any():
            return False, "Volume contains NaN values."
        if torch.isinf(volume).any():
            return False, "Volume contains infinite values."
        if volume.ndim != 3:
            return False, f"Volume has invalid number of dimensions: {volume.ndim}"
        if volume.shape[1:] != self.target_size:
            return False, f"Volume has invalid shape: {volume.shape}"
        return True, ""

    # Resample
    def resample(self, nii_file):
        assert len(self.target_spacing) == 3, (
            "Target spacing must have 3 values for 3D resampling."
        )
        nii = nib.load(nii_file)
        # get_zooms() is (x, y, z) for voxel axes (i, j, k); permute(2, 1, 0) below
        # gives (k, j, i) = (D, H, W), so the spacings are taken in that order. (A
        # roll(1) gave (z, x, y), which swaps H and W and is right only for square pixels.)
        zooms = nii.header.get_zooms()[:3]
        original_spacing = torch.tensor([zooms[2], zooms[1], zooms[0]])  # [D, H, W]
        volume = torch.from_numpy(nii.get_fdata()).permute(2, 1, 0)  # Shape: [D, H, W]
        d, h, w = volume.shape
        resize_factor = original_spacing / torch.tensor(self.target_spacing)
        new_shape = torch.round(torch.tensor([d, h, w]) * resize_factor).int().tolist()

        # Convert volume to float32 for interpolation
        volume = volume.unsqueeze(0).unsqueeze(0).float()  # Shape: [1, 1, D, H, W]

        return (
            F.interpolate(volume, size=new_shape, mode="trilinear", align_corners=False)
            .squeeze(0)
            .squeeze(0)
            .to(volume.dtype)
        )

    def reorient(self, volume):
        # Flip XY plane
        return volume.flip(1)

    def preprocess_nii(self, nii_file):
        volume = self.resample(nii_file)
        volume = self.reorient(volume)
        volume = self.center_crop(volume)
        volume = self.resize(volume)
        return volume.to(torch.int16)


def process(
    patient_ids: List[str],
    dcm_dirs: List[Path],
    preprocessed_data_dirs: List[Path],
    preprocessed_data_root: str,
    num_cpus: Optional[int] = None,
):
    # Preprocess all DICOM files
    series_infos, failed_series_infos = DICOMPreprocessor(num_cpus=num_cpus).preprocess_all(
        patient_ids=patient_ids,
        dcm_dirs=dcm_dirs,
        preprocessed_data_dirs=preprocessed_data_dirs,
    )

    # Save preprocessed series info
    series_info_list = list(itertools.chain(*series_infos))
    print(f"Total {len(series_info_list)} series processed successfully.")
    pd.DataFrame(
        series_info_list,
        columns=[
            "SeriesInstanceUID",
            "PatientID",
            "SeriesPath",
            "SeriesCount",
            "TensorPath",
            "DCMCount",
            "SliceThickness",
            "PixelSpacing",
        ],
    ).to_csv(
        Path(preprocessed_data_root) / "preprocessed_series_info.csv",
        index=False,
    )

    # Save failed series info
    failed_series_info_list = list(itertools.chain(*failed_series_infos))
    print(f"Total {len(failed_series_info_list)} series failed to process.")
    pd.DataFrame(
        failed_series_info_list, columns=["patient_id", "dcm_dir", "series_uid", "error_msg"]
    ).to_csv(
        Path(preprocessed_data_root) / "failed_series_info.csv",
        index=False,
    )

    print("Finished Preprocessing...")


def _series_directories(dicom_root: Path) -> tuple[list[str], list[Path], list[Path]]:
    """One study per immediate subdirectory of ``dicom_root``.

    The directory name is taken as the examination identifier, so it is what
    the cohort table's ``data_id`` must match.
    """
    studies = sorted(d for d in dicom_root.iterdir() if d.is_dir())
    if not studies:
        raise SystemExit(f"No study subdirectories under {dicom_root}.")
    return [d.name for d in studies], studies, studies


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--dicom-root",
        type=Path,
        required=True,
        help="directory holding one subdirectory per examination",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="where preprocessed tensors and the series tables are written",
    )
    parser.add_argument(
        "--num-cpus", type=int, default=None, help="worker processes (default: all available)"
    )
    args = parser.parse_args()

    args.output_root.mkdir(parents=True, exist_ok=True)
    patient_ids, dicom_dirs, _ = _series_directories(args.dicom_root)
    output_dirs = [args.output_root / pid for pid in patient_ids]

    process(
        patient_ids=patient_ids,
        dcm_dirs=dicom_dirs,
        preprocessed_data_dirs=output_dirs,
        preprocessed_data_root=str(args.output_root),
        num_cpus=args.num_cpus,
    )


if __name__ == "__main__":
    main()
