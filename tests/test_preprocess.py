"""DICOM filtering and volume resampling behavior of ``brainct_clip.preprocess``."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pydicom
import pytest
from pydicom.data import get_testdata_file

from brainct_clip.preprocess import (
    DICOMPreprocessor,
    _select_nifti,
    _series_directories,
    worker_preprocess,
)


def _series(thicknesses: list[str]):
    return {
        i: SimpleNamespace(Modality="CT", PixelSpacing=["0.45", "0.45"], SliceThickness=t)
        for i, t in enumerate(thicknesses)
    }


@pytest.fixture
def preprocessor() -> DICOMPreprocessor:
    return DICOMPreprocessor()


def test_uniform_slice_thickness_passes(preprocessor: DICOMPreprocessor):
    assert preprocessor.check_slice_thickness(_series(["5.0"] * 12))
    assert preprocessor.check_slice_thickness(_series(["5"] * 6 + ["5.0"] * 6))


def test_mixed_slice_thickness_is_refused(preprocessor: DICOMPreprocessor):
    assert not preprocessor.check_slice_thickness(_series(["5.0"] * 11 + ["2.5"]))


def test_one_failing_series_does_not_drop_the_others(
    preprocessor: DICOMPreprocessor, tmp_path: Path
):
    preprocessor.load_dcms_by_series_uid = lambda dcm_dir, sort: {"a": {}, "b": {}}

    def one_series(patient_id, dcm_dir, out_dir, series_uid, dcm_series):
        if series_uid == "a":
            raise ValueError("unreadable")
        return {"SeriesInstanceUID": series_uid}, None

    preprocessor._preprocess_series = one_series
    done, failed = preprocessor.preprocess("exam", tmp_path, tmp_path)

    assert [d["SeriesInstanceUID"] for d in done] == ["b"]
    assert [f["series_uid"] for f in failed] == ["a"]
    assert "unreadable" in failed[0]["error_msg"]


def test_an_examination_without_dicom_series_is_recorded(
    preprocessor: DICOMPreprocessor, tmp_path: Path
):
    preprocessor.load_dcms_by_series_uid = lambda dcm_dir, sort: {}
    done, failed = preprocessor.preprocess("exam", tmp_path, tmp_path)
    assert done == []
    assert failed[0]["error_msg"] == "No DICOM series found."


def test_extensionless_dicom_files_are_read(tmp_path: Path):
    source = get_testdata_file("CT_small.dcm")
    (tmp_path / "IM0001").write_bytes(Path(source).read_bytes())
    (tmp_path / "notes.txt").write_text("not DICOM")

    found = DICOMPreprocessor().load_dcms_by_series_uid(tmp_path, sort=False)

    assert sum(len(v) for v in found.values()) == 1
    assert isinstance(next(iter(next(iter(found.values())).values())), pydicom.Dataset)


def test_resampling_keeps_rows_and_columns_with_their_own_spacing(tmp_path: Path):
    path = tmp_path / "v.nii.gz"
    image = nib.Nifti1Image(np.zeros((100, 60, 10), dtype=np.float32), np.eye(4))
    image.header.set_zooms((0.5, 0.8, 5.0))
    nib.save(image, path)

    volume = DICOMPreprocessor(target_spacing=(5.0, 0.4, 0.4)).resample(path)

    assert tuple(volume.shape) == (10, 120, 125)


def test_select_nifti_prefers_eq_then_tilt_then_plain_deterministically(tmp_path: Path):
    plain = tmp_path / "scan.nii.gz"
    tilt = tmp_path / "scan_Tilt.nii.gz"
    eq = tmp_path / "scan_Eq.nii.gz"

    assert _select_nifti([plain, tilt, eq], tmp_path) == eq
    assert _select_nifti([eq, plain, tilt], tmp_path) == eq
    assert _select_nifti([plain, tilt], tmp_path) == tilt
    assert _select_nifti([plain], tmp_path) == plain
    with pytest.raises(RuntimeError, match="no NIfTI file"):
        _select_nifti([], tmp_path)


def test_series_directories_returns_sorted_ids_and_paths(tmp_path: Path):
    (tmp_path / "exam_b").mkdir()
    (tmp_path / "exam_a").mkdir()
    (tmp_path / "readme.txt").write_text("ignored")

    ids, dirs = _series_directories(tmp_path)

    assert ids == ["exam_a", "exam_b"]
    assert dirs == [tmp_path / "exam_a", tmp_path / "exam_b"]


def test_worker_preprocess_honors_custom_geometry(tmp_path: Path, monkeypatch):
    seen: dict[str, object] = {}

    def fake_preprocess(self, patient_id, dcm_dir, out_dir):
        seen["target_size"] = self.target_size
        seen["target_spacing"] = self.target_spacing
        return [], []

    monkeypatch.setattr(DICOMPreprocessor, "preprocess", fake_preprocess)
    worker_preprocess(("p1", tmp_path, tmp_path, (128, 128), (3.0, 0.5, 0.5)))

    assert seen == {"target_size": (128, 128), "target_spacing": (3.0, 0.5, 0.5)}


def test_preprocessor_rejects_invalid_geometry():
    with pytest.raises(ValueError, match="target_size"):
        DICOMPreprocessor(target_size=(224, 0))
    with pytest.raises(ValueError, match="target_spacing"):
        DICOMPreprocessor(target_spacing=(5.0, 0.4))


def test_winsorization_clips_hu_and_returns_path(tmp_path: Path):
    src = tmp_path / "scan.nii.gz"
    data = np.array([[[-2000.0, 40.0, 5000.0]]], dtype=np.float32)
    nib.save(nib.Nifti1Image(data, np.eye(4)), src)

    out = DICOMPreprocessor().winsorization(src)

    assert isinstance(out, Path)
    assert out == tmp_path / "scan_winsorized.nii.gz"
    clipped = nib.load(out).get_fdata()
    assert clipped.min() == pytest.approx(-1024.0)
    assert clipped.max() == pytest.approx(3071.0)


def test_is_axial_handles_floating_point_rounding_and_degenerate_normal():
    pp = DICOMPreprocessor()
    assert pp.is_axial(np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]))
    assert not pp.is_axial(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 1.0]))
    assert not pp.is_axial(np.zeros(6))
