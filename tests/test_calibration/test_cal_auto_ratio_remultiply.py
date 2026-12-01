from pathlib import Path

import importlib_resources
import numpy.testing as npt
import pytest

from pyfhd.calibration.calibration_utils import cal_auto_ratio_remultiply
from pyfhd.io.pyfhd_io import convert_sav_to_dict, load, recarray_to_dict, save
from pyfhd.pyfhd_tools.test_utils import sav_file_vis_arr_swap_axes


@pytest.fixture
def data_dir():
    return importlib_resources.files("pyfhd.resources.test_data").joinpath(
        "calibration", "cal_auto_ratio_remultiply"
    )


@pytest.fixture(
    scope="function", params=["point_zenith", "point_offzenith", "1088716296"]
)
def tag(request):
    return request.param


@pytest.fixture(scope="function", params=["run1", "run3"])
def run(request):
    return request.param


skip_tests = [["1088716296", "run3"]]

# For each combination of tag and run, check if the hdf5 file exists, if not,
# create it and either way return the path
# Tests will fail if the fixture fails, not too worried about exceptions here.


@pytest.fixture()
def before_file(tag, run, data_dir):
    if [tag, run] in skip_tests:
        return None
    before_file = Path(data_dir, f"{tag}_{run}_before_{data_dir.name}.h5")
    # If the h5 file already exists and has been created, return the path to it
    if before_file.exists():
        return before_file

    sav_file = before_file.with_suffix(".sav")

    sav_dict = convert_sav_to_dict(str(sav_file), "faked")

    cal = recarray_to_dict(sav_dict["cal"])

    # super dictionary to save everything in
    h5_save_dict = {}
    h5_save_dict["cal"] = cal
    h5_save_dict["cal"]["gain"] = sav_file_vis_arr_swap_axes(
        h5_save_dict["cal"]["gain"]
    )
    h5_save_dict["auto_tile_i"] = sav_dict["auto_tile_i"]
    h5_save_dict["auto_ratio"] = sav_file_vis_arr_swap_axes(sav_dict["auto_ratio"])
    # Mainly to not have to deal with the ragged arrays for saving to HDF5
    del h5_save_dict["cal"]["mode_params"]

    save(before_file, h5_save_dict, "before_file")

    return before_file


# Same as the before_file fixture, except we're taking the the after files
@pytest.fixture()
def after_file(tag, run, data_dir):
    if [tag, run] in skip_tests:
        return None
    after_file = Path(data_dir, f"{tag}_{run}_after_{data_dir.name}.h5")
    # If the h5 file already exists and has been created, return the path to it
    if after_file.exists():
        return after_file

    sav_file = after_file.with_suffix(".sav")
    sav_dict = convert_sav_to_dict(str(sav_file), "faked")

    cal = recarray_to_dict(sav_dict["cal"])
    cal["gain"] = sav_file_vis_arr_swap_axes(cal["gain"])
    # Mainly to not have to deal with the ragged arrays for saving to HDF5
    del cal["mode_params"]

    save(after_file, cal, "after_file")

    return after_file


@pytest.mark.github_actions
def test_cal_auto_ratio_remultiply(before_file, after_file):
    """
    Runs the test on `cal_auto_ratio_remultiply`. It reads in the data in before_file
    and after_file, and then calls `cal_auto_ratio_remultiply`, checking the
    outputs match expectations
    """
    # TODO: this test should not require any files. Rewrite with arrays.
    if before_file is None or after_file is None:
        pytest.skip(
            "This test has been skipped, likely because we don't have the "
            f"required FHD output. It was listed in the skipped tests: {skip_tests}"
        )

    h5_before = load(before_file)
    expected_cal = load(after_file)

    cal = h5_before["cal"]
    auto_tile_i = h5_before["auto_tile_i"]
    auto_ratio = h5_before["auto_ratio"]

    result_cal = cal_auto_ratio_remultiply(cal, auto_ratio, auto_tile_i)

    atol = 1e-10

    # check the gains have been updated
    npt.assert_allclose(expected_cal["gain"], result_cal["gain"], atol=atol)
