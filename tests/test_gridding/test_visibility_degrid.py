import copy
from os import environ as env
from pathlib import Path

import numpy as np
import numpy.testing as npt
import pytest

from pyfhd.data.datasets import fetch_data
from pyfhd.gridding.visibility_degrid import visibility_degrid
from pyfhd.io.pyfhd_io import load, recarray_to_dict, save
from pyfhd.pyfhd_tools.test_utils import get_savs, sav_file_rearrange_psf


@pytest.fixture
def data_dir():
    return Path(env.get("PYFHD_TEST_PATH"), "gridding/visibility_degrid/")


@pytest.fixture(
    scope="function",
    params=[1, 2],
    #     pytest.param(1, marks=pytest.mark.github_actions),
    #     pytest.param(2, marks=pytest.mark.github_actions),
    #     pytest.param(3, marks=pytest.mark.github_actions),
    # ],
)
def number(request: pytest.FixtureRequest):
    return request.param


@pytest.fixture
def before_degridding(data_dir: Path, number: int, request: pytest.FixtureRequest):
    before_gridding = Path(data_dir, f"test_{number}_before_{data_dir.name}.h5")

    if before_gridding.exists():
        return before_gridding

    if number == 3:
        # This is not currently run. It doesn't work, seems like the data isn't
        # properly set up for beam_per_baseline. But that option is largely abandoned,
        # so not worrying about testing it for now.
        # Note that if beam_per_baseline is False, set 3 is identical to set 1.
        beam_per_baseline = True
    else:
        beam_per_baseline = False

    h5_save_dict = get_savs(data_dir, f"input_{number}.sav")

    # fix the psf to be properly arranged
    h5_save_dict["psf"] = sav_file_rearrange_psf(h5_save_dict["psf"])

    h5_save_dict = recarray_to_dict(h5_save_dict)
    h5_save_dict["obs"]["n_baselines"] = h5_save_dict["obs"]["nbaselines"]
    # Transpose the model if it exists
    h5_save_dict["pyfhd_config"] = {
        "interpolate_kernel": h5_save_dict["psf"]["interpolate_kernel"],
        "psf_dim": h5_save_dict["psf"]["dim"],
        "psf_resolution": h5_save_dict["psf"]["resolution"],
        "beam_mask_threshold": h5_save_dict["psf"]["beam_mask_threshold"],
        "beam_clip_floor": h5_save_dict["extra"]["beam_clip_floor"],
        "beam_per_baseline": beam_per_baseline,
        # need this to be defined (not actually used)
        "image_filter": "filter_uv_uniform",
        # "grid_spectral": (
        #     True
        #     if ("grid_spectral" in h5_save_dict and h5_save_dict["grid_spectral"])
        #     else False
        # ),
    }

    h5_save_dict["vis_weight_ptr"] = h5_save_dict["vis_weight_ptr"].T
    h5_save_dict["image_uv"] = h5_save_dict["image_uv"].T

    h5_save_dict["vis_input"] = None
    h5_save_dict["beam_per_baseline"] = beam_per_baseline

    if h5_save_dict["conserve_memory"] > 1e6:
        h5_save_dict["pyfhd_config"]["memory_threshold"] = h5_save_dict[
            "conserve_memory"
        ]
        h5_save_dict["pyfhd_config"]["conserve_memory"] = True
    elif h5_save_dict["conserve_memory"] > 0:
        h5_save_dict["pyfhd_config"]["memory_threshold"] = 1e8
        h5_save_dict["pyfhd_config"]["conserve_memory"] = True
    else:
        h5_save_dict["pyfhd_config"]["conserve_memory"] = False

    save(before_gridding, h5_save_dict, "before_file")

    return before_gridding


@pytest.fixture
def after_degridding(data_dir: Path, number: int, request: pytest.FixtureRequest):
    after_gridding = Path(data_dir, f"test_{number}_after_{data_dir.name}.h5")

    if after_gridding.exists():
        return after_gridding

    outputs = get_savs(data_dir, f"output_{number}_new.sav")
    outputs = recarray_to_dict(outputs)

    h5_save_dict = {"vis_return": outputs["vis_return"].T}

    save(after_gridding, h5_save_dict, "after_file")

    return after_gridding


def test_visibility_degrid(
    before_degridding: Path, after_degridding: Path, request: pytest.FixtureRequest
):
    # TODO: figure out how to test this with new small files. Need a new psf
    # structure and short baselines (to limit the uv plane size)
    # Consider whether we need the one below (which doesn't have high accuracy
    # because the psfs don't match exactly).
    h5_before = load(before_degridding)
    vis_expected = load(after_degridding)

    vis_return = visibility_degrid(
        image_uv=h5_before["image_uv"],
        vis_weights=h5_before["vis_weight_ptr"],
        obs=h5_before["obs"],
        psf=h5_before["psf"],
        params=h5_before["params"],
        pyfhd_config=h5_before["pyfhd_config"],
        polarization=h5_before["polarization"],
        fill_model_visibilities=h5_before["fill_model_visibilities"],
        vis_input=h5_before["vis_input"],
        spectral_model_uv_arr=h5_before["spectral_model_uv_arr"],
        beam_per_baseline=h5_before["beam_per_baseline"],
    )

    npt.assert_allclose(vis_return, vis_expected, atol=1e-15)


@pytest.mark.github_actions
@pytest.mark.parametrize("pol_i", [0, 1])
def test_vis_degrid_zenith_2013(
    mwa_aee_beam_zenith_2013, zenith_params_2013, model_uv_zenith_2013, pol_i
):
    model_uv_full = model_uv_zenith_2013
    _, psf, obs, pyfhd_config = mwa_aee_beam_zenith_2013
    params = zenith_params_2013

    pyfhd_config_use = copy.deepcopy(pyfhd_config)
    pyfhd_config_use["conserve_memory"] = True
    pyfhd_config_use["memory_threshold"] = 1e10
    vis_model = visibility_degrid(
        image_uv=model_uv_full,
        vis_weights=None,
        obs=obs,
        psf=psf,
        params=params,
        pyfhd_config=pyfhd_config_use,
        polarization=pol_i,
        fill_model_visibilities=True,
    )

    fhd_vis_model_file = fetch_data("2013_zenith_gleam_model_vis_2freq")
    fhd_vis_model_dict = get_savs(fhd_vis_model_file, "")
    fhd_vis_model = (fhd_vis_model_dict["vis_model"].T)[pol_i]

    # These are not super close because the construction of the kernel is
    # different (the decomposition is different)
    # but they aren't wildly different
    diff = vis_model - fhd_vis_model
    abs_diff = np.abs(diff)

    mean_abs = np.mean(np.array([np.abs(vis_model), np.abs(fhd_vis_model)]), axis=0)
    mean_nonzero = np.nonzero(mean_abs > 0)
    rel_diff = np.zeros_like(abs_diff)
    rel_diff[mean_nonzero] = abs_diff[mean_nonzero] / mean_abs[mean_nonzero]

    assert np.abs(diff.mean()) < 0.003
    assert abs_diff.max() < 0.5
    assert rel_diff[mean_nonzero].mean() < 0.1
    assert rel_diff.max() < 2


@pytest.mark.github_actions
@pytest.mark.parametrize("pol_i", [0, 1])
def test_vis_degrid_ones(mwa_aee_beam_zenith_2013, zenith_params_2013, pol_i):
    """Test that degridding a uv plane of all ones gives visibilities close to 1."""
    _, psf, obs, pyfhd_config = mwa_aee_beam_zenith_2013
    params = zenith_params_2013

    pyfhd_config_use = copy.deepcopy(pyfhd_config)
    pyfhd_config_use["conserve_memory"] = True
    pyfhd_config_use["memory_threshold"] = 1e10
    vis_ones = visibility_degrid(
        image_uv=np.ones((obs["dimension"], obs["elements"]), dtype=complex),
        vis_weights=None,
        obs=obs,
        psf=psf,
        params=params,
        pyfhd_config=pyfhd_config_use,
        polarization=pol_i,
        fill_model_visibilities=True,
    )

    # There are some long baseline visibilities which end up as zeros
    wh_nonzero = np.nonzero(vis_ones)

    # np.min(np.abs(vis_ones[wh_nonzero])): np.float64(0.9936304519463216)
    # np.max(np.abs(vis_ones[wh_nonzero])): np.float64(1.003107355148317)
    # np.min(np.abs(vis_ones[wh_nonzero] - 1)): np.float64(0.0007558655791102952)
    # np.max(np.abs(vis_ones[wh_nonzero] -1 )): np.float64(0.006411859080975993)

    # Running the same thing in FHD results in:
    # minmax abs(vis_ones): 0.99631601572369954       1.0022820234298810
    # minmax abs(vis_ones - 1): 2.5749374514175653e-05    0.0036839853799395107

    # I believe the deviation from 1 is due to the discretization and grid
    # offsets. The discrepancy is of a similar magnitude to what is seen in FHD.
    # The normalization is done on the highly overresolved beam in uv space. The
    # kernels are extracted from this highly overresolved uv beam as a set of
    # points spaced on the uv pixel spacing with various sub-uv pixel offsets
    # from the center of the beam. These kernels are saved as a lookup table
    # (the "beam_ptr" in the psf dictionary). These kernels are not individually
    # renormalized so the sum over the kernels is not precisely 1, which I believe
    # leads to the difference from one after degridding. I think this is likely
    # deliberate because renormalizing each kernel independently could lead to
    # jitter in the response of a baseline to a portion of the uv plane as the
    # baseline moves smoothly in frequency or time, but this tradeoff could be
    # investigated further in future.

    npt.assert_allclose(vis_ones[wh_nonzero], 1.0, atol=7e-3, rtol=0)
    npt.assert_allclose(np.abs(vis_ones[wh_nonzero]), 1.0, atol=7e-3, rtol=0)

    fhd_vis_ones_file = fetch_data("2013_zenith_ones_model_vis_2freq")
    fhd_vis_ones_dict = get_savs(fhd_vis_ones_file, "")
    fhd_vis_ones = (fhd_vis_ones_dict["vis_ones"].T)[pol_i]

    # fhd & pyfhd are slighly closer to each other than to exactly one, but they
    # are using somewhat different kernels here, so this level of difference
    # isn't too surprising.
    npt.assert_allclose(vis_ones, fhd_vis_ones, atol=5e-3, rtol=0)
