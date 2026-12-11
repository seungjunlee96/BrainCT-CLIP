"""DICOM to model-ready tensor: the preprocessing pipeline of the Methods.

Applied in the order reported in the paper:

1. DICOM to NIfTI conversion with ``dcm2niix``, reoriented to radiological convention;
2. voxel intensities winsorized to ``[-1024, 3071]`` HU;
3. trilinear resampling to ``0.4 x 0.4 x 5.0`` mm;
4. axial slices center-cropped to a square and resized to ``224 x 224``.

The fixed 32-slice model input is assembled later by
:func:`brainct_clip.prepare_volume` (clamping to ``[-1000, 3072]`` HU,
cranial-to-caudal ordering, and truncation or zero-padding to 32 slices).
Learnable CT windowing and BiomedCLIP normalization run inside the model
(see :mod:`brainct_clip.windowing`).

Example
-------
    python -m brainct_clip.preprocess \\
        --dicom-root /path/to/dicom --output-root /path/to/tensors
"""

from __future__ import annotations

import argparse
import itertools
import logging
import pickle
import shutil
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
import pydicom
import torch
import torch.nn.functional as F
from p_tqdm import p_map
from pydra.tasks.dcm2niix import Dcm2Niix

logger = logging.getLogger(__name__)
logging.getLogger("pydicom").setLevel(logging.ERROR)

DEFAULT_TARGET_SIZE: tuple[int, int] = (224, 224)
DEFAULT_TARGET_SPACING: tuple[float, float, float] = (5.0, 0.4, 0.4)
HU_CLIP_MIN = -1024
HU_CLIP_MAX = 3071
MIN_SLICES_PER_SERIES = 10
AXIAL_ANGLE_THRESHOLD_DEG = 45.0

SERIES_INFO_COLUMNS: tuple[str, ...] = (
    "SeriesInstanceUID",
    "PatientID",
    "SeriesPath",
    "SeriesCount",
    "TensorPath",
    "DCMCount",
    "SliceThickness",
    "PixelSpacing",
)
FAILED_SERIES_COLUMNS: tuple[str, ...] = (
    "patient_id",
    "dcm_dir",
    "series_uid",
    "error_msg",
)

DicomSeries = dict[Path, pydicom.Dataset]


def save_pkl(data: object, path: str | Path) -> None:
    """Serialize ``data`` to a pickle file at ``path``."""
    with Path(path).open("wb") as f:
        pickle.dump(data, f)


def load_pkl(path: str | Path) -> Any:
    """Load and return a pickled object from ``path``."""
    with Path(path).open("rb") as f:
        return pickle.load(f)


def _failure_record(
    patient_id: str,
    dcm_dir: Path,
    series_uid: str | None,
    error_msg: str,
) -> dict[str, Any]:
    return {
        "patient_id": patient_id,
        "dcm_dir": dcm_dir,
        "series_uid": series_uid,
        "error_msg": error_msg,
    }


def _select_nifti(nii_files: list[Path], dcm_dir: Path) -> Path:
    """Choose the final NIfTI file produced by ``dcm2niix`` deterministically.

    Prefers variable-slice-thickness corrected (``_Eq``), then gantry-tilt
    corrected (``_Tilt``), then plain outputs; breaks ties by filename.
    """
    if not nii_files:
        raise RuntimeError(f"dcm2niix produced no NIfTI file for {dcm_dir}")

    def _priority(path: Path) -> tuple[int, str]:
        if "_Eq" in path.name:
            rank = 2
        elif "_Tilt" in path.name:
            rank = 1
        else:
            rank = 0
        return rank, path.name

    return sorted(nii_files, key=_priority)[-1]


def _sort_series(series_uid: str, dcm_series: DicomSeries) -> DicomSeries:
    """Sort slices in one DICOM series by InstanceNumber, SliceLocation, or z-position."""
    datasets = dcm_series.values()
    if all(hasattr(dcm, "InstanceNumber") for dcm in datasets):
        return dict(sorted(dcm_series.items(), key=lambda item: int(item[1].InstanceNumber)))
    if all(hasattr(dcm, "SliceLocation") for dcm in datasets):
        return dict(sorted(dcm_series.items(), key=lambda item: item[1].SliceLocation))
    if all(hasattr(dcm, "ImagePositionPatient") for dcm in datasets):
        return dict(
            sorted(dcm_series.items(), key=lambda item: float(item[1].ImagePositionPatient[2]))
        )
    logger.warning(
        "Cannot sort DICOM files in series %s by InstanceNumber or SliceLocation.", series_uid
    )
    raise ValueError("Cannot sort DICOM files by InstanceNumber or SliceLocation.")


def worker_preprocess(
    args: tuple[str, Path, Path, tuple[int, int], tuple[float, float, float]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Process one examination in a worker process using the caller's geometry."""
    patient_id, dcm_dir, preprocessed_data_dir, target_size, target_spacing = args
    preprocessor = DICOMPreprocessor(target_size=target_size, target_spacing=target_spacing)
    return preprocessor.preprocess(patient_id, dcm_dir, preprocessed_data_dir)


class DICOMPreprocessor:
    """Convert non-contrast brain CT DICOM series into standardized HU tensors."""

    def __init__(
        self,
        target_size: tuple[int, int] = DEFAULT_TARGET_SIZE,
        target_spacing: tuple[float, float, float] = DEFAULT_TARGET_SPACING,
        num_cpus: int | None = None,
    ) -> None:
        if len(target_size) != 2 or any(dim <= 0 for dim in target_size):
            raise ValueError(f"target_size must be two positive ints, got {target_size!r}")
        if len(target_spacing) != 3 or any(spacing <= 0 for spacing in target_spacing):
            raise ValueError(
                f"target_spacing must be three positive floats (D, H, W), got {target_spacing!r}"
            )
        self.target_size = target_size
        self.target_spacing = target_spacing
        self.num_cpus = num_cpus

    def preprocess_all(
        self,
        patient_ids: list[str],
        dcm_dirs: list[Path],
        preprocessed_data_dirs: list[Path],
    ) -> tuple[list[list[dict[str, Any]]], list[list[dict[str, Any]]]]:
        """Preprocess a batch of examinations in parallel across worker processes."""
        if not (len(patient_ids) == len(dcm_dirs) == len(preprocessed_data_dirs)):
            raise ValueError(
                "patient_ids, dcm_dirs, and preprocessed_data_dirs must have the same length"
            )

        args_list = [
            (patient_id, dcm_dir, out_dir, self.target_size, self.target_spacing)
            for patient_id, dcm_dir, out_dir in zip(
                patient_ids, dcm_dirs, preprocessed_data_dirs, strict=True
            )
        ]
        results = p_map(
            worker_preprocess,
            args_list,
            num_cpus=self.num_cpus,
            desc="Processing DICOM files",
        )
        return [result[0] for result in results], [result[1] for result in results]

    def preprocess(
        self,
        patient_id: str,
        dcm_dir: Path,
        preprocessed_data_dir: Path,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Preprocess every valid CT series found under ``dcm_dir``."""
        series_infos: list[dict[str, Any]] = []
        failed_series: list[dict[str, Any]] = []

        try:
            dcms_by_series_uid = self.load_dcms_by_series_uid(dcm_dir, sort=True)
        except Exception as exc:
            logger.exception("Could not read DICOM files in %s", dcm_dir)
            failed_series.append(
                _failure_record(
                    patient_id, dcm_dir, None, f"Could not read the DICOM files: {exc!r}"
                )
            )
            return series_infos, failed_series

        if not dcms_by_series_uid:
            failed_series.append(
                _failure_record(patient_id, dcm_dir, None, "No DICOM series found.")
            )
            return series_infos, failed_series

        # Isolate per-series errors so one bad series never drops sibling series.
        for series_uid, dcm_series in dcms_by_series_uid.items():
            try:
                info, failed = self._preprocess_series(
                    patient_id, dcm_dir, preprocessed_data_dir, series_uid, dcm_series
                )
            except Exception as exc:
                logger.exception("Error processing %s / %s", dcm_dir, series_uid)
                info = None
                failed = _failure_record(
                    patient_id, dcm_dir, series_uid, f"Unexpected error: {exc!r}"
                )
            if info is not None:
                series_infos.append(info)
            if failed is not None:
                failed_series.append(failed)

        return series_infos, failed_series

    def _preprocess_series(
        self,
        patient_id: str,
        dcm_dir: Path,
        preprocessed_data_dir: Path,
        series_uid: str,
        dcm_series: DicomSeries,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Process one series: ``(series_info, None)`` on success, ``(None, failure)`` otherwise."""
        series_dir = Path(preprocessed_data_dir) / series_uid
        series_info_path = series_dir / "series_info.pkl"

        if series_info_path.exists():
            return load_pkl(series_info_path), None

        compatible, error_msg = self.is_compatible(dcm_series)
        if not compatible:
            logger.warning("Incompatible series %s in %s: %s", series_uid, dcm_dir, error_msg)
            shutil.rmtree(series_dir, ignore_errors=True)
            return None, _failure_record(patient_id, dcm_dir, series_uid, error_msg or "")

        dicom_series_dir = series_dir / "DICOM"
        dicom_series_dir.mkdir(exist_ok=True, parents=True)
        for dcm_filepath in dcm_series:
            shutil.copyfile(dcm_filepath, dicom_series_dir / dcm_filepath.name)

        nii_file = self.convert_dicom_to_nifti(dicom_series_dir, series_dir / "NIfTI")
        nii_file = self.winsorization(nii_file)

        zooms = nib.load(nii_file).header.get_zooms()
        slice_thickness = zooms[2]
        pixel_spacing = zooms[:2]

        volume = self.preprocess_nii(nii_file)
        valid, error_msg = self.volume_sanity_check(volume)
        if not valid:
            logger.warning("Volume sanity check failed for %s: %s", dcm_dir, error_msg)
            shutil.rmtree(series_dir, ignore_errors=True)
            return None, _failure_record(patient_id, dcm_dir, series_uid, error_msg)

        tensor_dir = series_dir / "TENSOR"
        tensor_dir.mkdir(exist_ok=True, parents=True)
        tensor_path = tensor_dir / "data.pt"
        torch.save({"volume": volume}, tensor_path)

        series_info: dict[str, Any] = {
            "SeriesInstanceUID": series_uid,
            "PatientID": patient_id,
            "SeriesPath": str(series_dir),
            "SeriesCount": volume.shape[0],
            "TensorPath": str(tensor_path),
            "DCMCount": len(dcm_series),
            "SliceThickness": slice_thickness,
            "PixelSpacing": pixel_spacing,
        }
        save_pkl(series_info, series_info_path)
        return series_info, None

    def load_dcms_by_series_uid(self, dcm_dir: Path, sort: bool) -> dict[str, DicomSeries]:
        """Read all DICOM files under ``dcm_dir``, filter localizers, and group by series UID."""
        # Scan every file rather than only *.dcm because PACS exports are often extensionless.
        dcm_series: DicomSeries = {}
        for dcm_filepath in sorted(p for p in Path(dcm_dir).rglob("*") if p.is_file()):
            try:
                dcm_series[dcm_filepath] = pydicom.dcmread(dcm_filepath, force=True)
            except Exception as exc:
                logger.warning("Not read as DICOM: %s (%s)", dcm_filepath, exc)

        valid_dcms = self.dcm_sanity_check(dcm_series)
        dcms_by_series_uid = self.group_by_series_uid(valid_dcms)
        if sort:
            dcms_by_series_uid = self.sort_dcms(dcms_by_series_uid)
        return dcms_by_series_uid

    def dcm_sanity_check(self, dcm_series: DicomSeries) -> DicomSeries:
        """Drop non-DICOM files without ``SeriesInstanceUID`` and scout/localizer images."""
        valid: DicomSeries = {}
        for dcm_filepath, dcm in dcm_series.items():
            if not hasattr(dcm, "SeriesInstanceUID"):
                logger.warning("SeriesInstanceUID not found in %s. Skipping...", dcm_filepath)
                continue
            if hasattr(dcm, "ImageType") and "LOCALIZER" in dcm.ImageType:
                logger.warning("Localizer found in %s. Skipping...", dcm_filepath)
                continue
            valid[dcm_filepath] = dcm
        return valid

    def group_by_series_uid(self, dcm_series: DicomSeries) -> dict[str, DicomSeries]:
        """Group DICOM datasets by ``SeriesInstanceUID``."""
        grouped: dict[str, DicomSeries] = {}
        for dcm_filepath, dcm in dcm_series.items():
            if not hasattr(dcm, "SeriesInstanceUID"):
                logger.warning("SeriesInstanceUID not found in %s. Skipping...", dcm_filepath)
                continue
            grouped.setdefault(str(dcm.SeriesInstanceUID), {})[dcm_filepath] = dcm
        return grouped

    def sort_dcms(self, dcms_by_series_uid: dict[str, DicomSeries]) -> dict[str, DicomSeries]:
        """Sort each series' slices in anatomical acquisition order."""
        return {
            series_uid: _sort_series(series_uid, dcm_series)
            for series_uid, dcm_series in dcms_by_series_uid.items()
        }

    def convert_dicom_to_nifti(self, dcm_dir: Path, output_dir: Path) -> Path:
        """Convert a single-series DICOM directory to a compressed NIfTI file via ``dcm2niix``."""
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
                logger.info("Gantry tilt correction applied: %s", nii_file.name)
            if "_Eq" in nii_file.name:
                logger.info("Variable slice thickness correction applied: %s", nii_file.name)
        return _select_nifti(nii_files, dcm_dir)

    def winsorization(self, nii_file: Path) -> Path:
        """Clip voxel intensities to ``[-1024, 3071]`` HU and reset NIfTI slope/intercept."""
        nii_path = Path(nii_file)
        if not nii_path.name.endswith(".nii.gz"):
            raise ValueError(f"Invalid NIfTI file format (expected .nii.gz): {nii_path}")

        nii = nib.load(nii_path)
        img = np.clip(nii.get_fdata(), HU_CLIP_MIN, HU_CLIP_MAX)
        nii.header.set_slope_inter(1, 0)

        winsorized_path = nii_path.with_name(f"{nii_path.name[:-7]}_winsorized.nii.gz")
        nib.save(nib.Nifti1Image(img, nii.affine, nii.header), winsorized_path)
        return winsorized_path

    def is_compatible(self, dcm_series: DicomSeries) -> tuple[bool, str | None]:
        """Check whether a DICOM series satisfies the study's axial non-contrast CT criteria."""
        if not self.check_modality(dcm_series):
            return (
                False,
                "Incompatible DICOM files: Multiple modalities found or modality is not CT.",
            )
        if len(dcm_series) < MIN_SLICES_PER_SERIES:
            return (
                False,
                f"Incompatible DICOM files: Less than {MIN_SLICES_PER_SERIES} DICOM files found.",
            )
        if not self.check_pixel_spacing(dcm_series):
            return False, "Incompatible DICOM files: Different pixel spacings found."
        if not self.check_slice_thickness(dcm_series):
            return False, "Incompatible DICOM files: Different slice thicknesses found."
        if not self.check_axial(dcm_series):
            return False, "Incompatible DICOM files: ImageOrientationPatient is not axial."
        return True, None

    def check_modality(self, dcm_series: DicomSeries) -> bool:
        modalities = {dcm.Modality for dcm in dcm_series.values()}
        if len(modalities) != 1:
            logger.error("Incompatible DICOM files: Multiple modalities found: %s", modalities)
            return False
        modality = next(iter(modalities))
        if modality != "CT":
            logger.error("Incompatible DICOM files: Modality is not CT. Found %s.", modality)
            return False
        return True

    def check_pixel_spacing(self, dcm_series: DicomSeries) -> bool:
        pixel_spacings = {
            tuple(float(value) for value in dcm.PixelSpacing) for dcm in dcm_series.values()
        }
        if len(pixel_spacings) != 1:
            logger.error(
                "Incompatible DICOM files: Different pixel spacings with values: %s",
                pixel_spacings,
            )
            return False
        return True

    def check_slice_thickness(self, dcm_series: DicomSeries) -> bool:
        thicknesses = {
            float(dcm.SliceThickness)
            if getattr(dcm, "SliceThickness", None) not in (None, "")
            else None
            for dcm in dcm_series.values()
        }
        if len(thicknesses) != 1:
            logger.error(
                "Incompatible DICOM files: Different slice thicknesses with values: %s",
                thicknesses,
            )
            return False
        return True

    def check_axial(self, dcm_series: DicomSeries) -> bool:
        if all(hasattr(dcm, "ImagePositionPatient") for dcm in dcm_series.values()):
            orientation = np.array(
                [
                    [float(value) for value in dcm.ImageOrientationPatient]
                    for dcm in dcm_series.values()
                ]
            ).mean(axis=0)
            if not self.is_axial(orientation):
                logger.error(
                    "Incompatible DICOM files: ImageOrientationPatient is not axial: %s",
                    orientation,
                )
                return False
        return True

    def is_axial(
        self,
        image_orientation: np.ndarray,
        threshold: float = AXIAL_ANGLE_THRESHOLD_DEG,
    ) -> bool:
        """Return True if the slice normal lies within ``threshold`` degrees of the z-axis."""
        normal = np.cross(np.asarray(image_orientation[:3]), np.asarray(image_orientation[3:]))
        norm = float(np.linalg.norm(normal))
        if norm == 0.0:
            return False
        cos_angle = float(np.clip(normal[2] / norm, -1.0, 1.0))
        angle_deg = float(np.degrees(np.arccos(cos_angle)))
        return abs(angle_deg) < threshold

    def resize(self, volume: torch.Tensor) -> torch.Tensor:
        """Bilinearly resize axial slices of ``[D, H, W]`` to ``self.target_size``."""
        return F.interpolate(
            volume.unsqueeze(1),
            size=self.target_size,
            mode="bilinear",
            align_corners=False,
            antialias=True,
        ).squeeze(1)

    def center_crop(self, volume: torch.Tensor) -> torch.Tensor:
        """Center-crop each axial slice of ``[D, H, W]`` to a ``min(H, W)`` square."""
        _, height, width = volume.shape
        side = min(height, width)
        start_h = (height - side) // 2
        start_w = (width - side) // 2
        return volume[:, start_h : start_h + side, start_w : start_w + side]

    def volume_sanity_check(self, volume: torch.Tensor) -> tuple[bool, str]:
        """Validate finiteness, dimensionality, and in-plane shape of a preprocessed volume."""
        if torch.isnan(volume).any():
            return False, "Volume contains NaN values."
        if torch.isinf(volume).any():
            return False, "Volume contains infinite values."
        if volume.ndim != 3:
            return False, f"Volume has invalid number of dimensions: {volume.ndim}"
        if volume.shape[1:] != self.target_size:
            return False, f"Volume has invalid shape: {volume.shape}"
        return True, ""

    def resample(self, nii_file: Path) -> torch.Tensor:
        """Trilinearly resample a NIfTI volume to ``self.target_spacing`` ``(D, H, W)`` in mm."""
        nii = nib.load(nii_file)
        # nibabel zooms are ordered (x, y, z); permute(2, 1, 0) yields (D, H, W).
        zooms = nii.header.get_zooms()[:3]
        original_spacing = torch.tensor([zooms[2], zooms[1], zooms[0]])
        volume = torch.from_numpy(nii.get_fdata()).permute(2, 1, 0)
        d, h, w = volume.shape
        resize_factor = original_spacing / torch.tensor(self.target_spacing)
        new_shape = torch.round(torch.tensor([d, h, w]) * resize_factor).int().tolist()

        volume = volume.unsqueeze(0).unsqueeze(0).float()
        return (
            F.interpolate(volume, size=new_shape, mode="trilinear", align_corners=False)
            .squeeze(0)
            .squeeze(0)
        )

    def reorient(self, volume: torch.Tensor) -> torch.Tensor:
        """Flip the anterior-posterior axis to match radiological slice orientation."""
        return volume.flip(1)

    def preprocess_nii(self, nii_file: Path) -> torch.Tensor:
        """Resample, reorient, center-crop, resize, and cast a NIfTI volume to ``int16``."""
        volume = self.resample(nii_file)
        volume = self.reorient(volume)
        volume = self.center_crop(volume)
        volume = self.resize(volume)
        return volume.to(torch.int16)


def process(
    patient_ids: list[str],
    dcm_dirs: list[Path],
    preprocessed_data_dirs: list[Path],
    preprocessed_data_root: str | Path,
    num_cpus: int | None = None,
) -> None:
    """Run batch DICOM preprocessing and write summary CSV tables to ``preprocessed_data_root``."""
    output_root = Path(preprocessed_data_root)
    series_infos, failed_series_infos = DICOMPreprocessor(num_cpus=num_cpus).preprocess_all(
        patient_ids=patient_ids,
        dcm_dirs=dcm_dirs,
        preprocessed_data_dirs=preprocessed_data_dirs,
    )

    series_info_list = list(itertools.chain.from_iterable(series_infos))
    print(f"Total {len(series_info_list)} series processed successfully.")
    pd.DataFrame(series_info_list, columns=list(SERIES_INFO_COLUMNS)).to_csv(
        output_root / "preprocessed_series_info.csv",
        index=False,
    )

    failed_series_list = list(itertools.chain.from_iterable(failed_series_infos))
    print(f"Total {len(failed_series_list)} series failed to process.")
    pd.DataFrame(failed_series_list, columns=list(FAILED_SERIES_COLUMNS)).to_csv(
        output_root / "failed_series_info.csv",
        index=False,
    )

    print("Finished Preprocessing...")


def _series_directories(dicom_root: Path) -> tuple[list[str], list[Path]]:
    """Return sorted ``(study_ids, study_dirs)`` for immediate subdirectories of ``dicom_root``."""
    studies = sorted(d for d in dicom_root.iterdir() if d.is_dir())
    if not studies:
        raise SystemExit(f"No study subdirectories under {dicom_root}.")
    return [d.name for d in studies], studies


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
        "--num-cpus",
        type=int,
        default=None,
        help="worker processes (default: all available)",
    )
    args = parser.parse_args()

    args.output_root.mkdir(parents=True, exist_ok=True)
    patient_ids, dicom_dirs = _series_directories(args.dicom_root)
    output_dirs = [args.output_root / pid for pid in patient_ids]

    process(
        patient_ids=patient_ids,
        dcm_dirs=dicom_dirs,
        preprocessed_data_dirs=output_dirs,
        preprocessed_data_root=args.output_root,
        num_cpus=args.num_cpus,
    )


if __name__ == "__main__":
    main()
