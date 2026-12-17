import datetime
import pickle

import earthkit.data as ekd
import numpy as np
import pytest
from conftest import sample

xr = pytest.importorskip("xarray")

from earthkit_data_fa.fafile import FAFile  # noqa: E402
from earthkit_data_fa.xarray_backend import FABackendArray, FABackendEntrypoint  # noqa: E402


@pytest.fixture(scope="module")
def forecast_fields():
    return ekd.from_source("fa", sample("forecast")).to_fieldlist()


def reference(fieldlist, name):
    return fieldlist.sel({"metadata.name": name})[0].to_numpy()


def test_open_decodes_nothing(decode_calls):
    dataset = xr.open_dataset(sample("forecast"), engine="fa")
    assert decode_calls == []

    assert dict(dataset.sizes) == {"time": 1, "hybrid": 90, "y": 29, "x": 39}
    assert dataset["TEMPERATURE_ml"].dims == ("time", "hybrid", "y", "x")
    assert dataset["SURFTEMPERATURE"].dims == ("time", "y", "x")
    assert list(dataset["hybrid"].values) == list(range(1, 91))


def test_values_match_the_fieldlist(decode_calls, forecast_fields):
    dataset = xr.open_dataset(sample("forecast"), engine="fa")

    level = dataset["TEMPERATURE_ml"].sel(hybrid=90).values
    assert len(decode_calls) == 1
    assert level.shape == (1, 29, 39)
    assert np.array_equal(level[0], reference(forecast_fields, "S090TEMPERATURE"))

    surface = dataset["SURFPRESSION"].isel(time=0).values
    assert np.array_equal(surface, reference(forecast_fields, "SURFPRESSION"))


def test_indexing(decode_calls, forecast_fields):
    temperature = xr.open_dataset(sample("forecast"), engine="fa")["TEMPERATURE_ml"]

    part = temperature.isel(time=0, hybrid=slice(87, 90), y=5, x=slice(None, None, 2)).values
    assert len(decode_calls) == 3
    expected = np.stack([reference(forecast_fields, f"S{n:03d}TEMPERATURE")[5, ::2] for n in (88, 89, 90)])
    assert np.array_equal(part, expected)

    decoded = len(decode_calls)
    assert temperature.isel(time=slice(0, 0)).values.shape == (0, 90, 29, 39)
    assert temperature.isel(hybrid=[]).values.shape == (1, 0, 29, 39)
    assert len(decode_calls) == decoded


def test_names_and_attributes():
    dataset = xr.open_dataset(sample("forecast"), engine="fa")

    temperature = dataset["TEMPERATURE_ml"]
    assert temperature.attrs["fa_variable"] == "TEMPERATURE"
    assert temperature.attrs["fa_level_type"] == "hybrid"
    assert temperature.attrs["grid_mapping"] == "crs"
    assert "fa_name" not in temperature.attrs
    assert dataset["SURFTEMPERATURE"].attrs["fa_name"] == "SURFTEMPERATURE"

    assert dataset["crs"].attrs["grid_mapping_name"] == "lambert_conformal_conic"
    assert dataset["x"].attrs["units"] == "m"
    assert "institution" not in dataset.attrs


def test_time(forecast_fields):
    dataset = xr.open_dataset(sample("forecast"), engine="fa")
    field = forecast_fields[0]

    assert dataset["step"].values[0] == np.timedelta64(datetime.timedelta(hours=2))
    assert dataset["forecast_reference_time"].values[0] == np.datetime64(field.get("time.base_datetime"))
    assert dataset["time"].values[0] == np.datetime64(field.get("time.valid_datetime"))


@pytest.mark.parametrize("name", ["forecast", "lambert_HN", "regLL_small"])
def test_coordinates(name):
    fieldlist = ekd.from_source("fa", sample(name)).to_fieldlist()
    dataset = xr.open_dataset(sample(name), engine="fa")
    geography = fieldlist[0].geography

    assert np.array_equal(dataset["latitude"].values, geography.latitudes())
    assert np.array_equal(dataset["longitude"].values, geography.longitudes())
    assert "grid_mapping_name" in dataset["crs"].attrs


def test_filters():
    path = sample("forecast")

    assert set(xr.open_dataset(path, engine="fa", variables="TEMPERATURE").data_vars) == {"TEMPERATURE_ml"}
    assert set(xr.open_dataset(path, engine="fa", variables=["TEMPERATURE_ml", "SURFPRESSION"]).data_vars) == {
        "TEMPERATURE_ml",
        "SURFPRESSION",
    }

    hybrid = xr.open_dataset(path, engine="fa", level_type="hybrid")
    assert set(hybrid.data_vars) == {"TEMPERATURE_ml"}

    surface = xr.open_dataset(path, engine="fa", level_type="surface", drop_variables=["SURFPRESSION"])
    assert "SURFPRESSION" not in surface.data_vars
    assert "SURFTEMPERATURE" in surface.data_vars
    assert "hybrid" not in surface.dims


def test_missing_level_is_nan(decode_calls, forecast_fields):
    fafile = FAFile(sample("forecast"))
    record = next(r for r in fafile.records if r.name == "S090TEMPERATURE")
    array = FABackendArray(fafile, [None, record], has_time=True, has_level=True, dtype="float64")
    values = xr.Variable(("time", "hybrid", "y", "x"), xr.core.indexing.LazilyIndexedArray(array)).values

    assert len(decode_calls) == 1
    assert np.isnan(values[0, 0]).all()
    assert np.array_equal(values[0, 1], reference(forecast_fields, "S090TEMPERATURE"))


def test_dtype():
    dataset = xr.open_dataset(sample("forecast"), engine="fa", dtype="float32")
    assert dataset["TEMPERATURE_ml"].dtype == np.float32
    assert dataset["TEMPERATURE_ml"].isel(hybrid=0).values.dtype == np.float32


def test_dask_chunks_one_record_each(decode_calls):
    pytest.importorskip("dask")
    dataset = xr.open_dataset(sample("forecast"), engine="fa", chunks={})
    temperature = dataset["TEMPERATURE_ml"]

    assert temperature.chunks == ((1,), (1,) * 90, (29,), (39,))
    temperature.sel(hybrid=[89, 90]).mean().compute()
    assert len(decode_calls) == 2


def test_open_mfdataset(forecast_fields):
    pytest.importorskip("dask")
    # the second file holds one field of the same run, at the initial time
    dataset = xr.open_mfdataset(
        [sample("VGeometry_hybridP"), sample("forecast")],
        engine="fa",
        variables="TEMPERATURE",
        combine="nested",
        concat_dim="time",
        join="outer",  # the files hold different hybrid levels
    )
    assert dict(dataset.sizes) == {"time": 2, "hybrid": 90, "y": 29, "x": 39}
    assert list(dataset["step"].values) == [np.timedelta64(0, "h"), np.timedelta64(2, "h")]

    temperature = dataset["TEMPERATURE_ml"]
    assert np.isnan(temperature.isel(time=0, hybrid=0)).all()
    assert np.array_equal(temperature.isel(time=1).sel(hybrid=90).values, reference(forecast_fields, "S090TEMPERATURE"))


def test_pickle(forecast_fields):
    dataset = xr.open_dataset(sample("forecast"), engine="fa")
    clone = pickle.loads(pickle.dumps(dataset))
    assert np.array_equal(clone["TEMPERATURE_ml"].sel(hybrid=90).values[0], reference(forecast_fields, "S090TEMPERATURE"))


def test_guess_can_open(tmp_path):
    entrypoint = FABackendEntrypoint()
    assert entrypoint.guess_can_open(sample("forecast"))

    other = tmp_path / "data.nc"
    xr.Dataset({"a": ("x", np.arange(3))}).to_netcdf(other)
    assert not entrypoint.guess_can_open(other)
    assert not entrypoint.guess_can_open(tmp_path)
    assert not entrypoint.guess_can_open(tmp_path / "missing")
    assert xr.backends.plugins.guess_engine(sample("forecast")) == "fa"


def test_file_without_validity(monkeypatch, forecast_fields):
    # climate files carry placeholder dates, which FAFile reads as no base time
    import earthkit_data_fa.xarray_backend as backend

    class Undated(FAFile):
        def __init__(self, path):
            super().__init__(path)
            self.base_datetime = None

    monkeypatch.setattr(backend, "FAFile", Undated)
    dataset = xr.open_dataset(sample("forecast"), engine="fa")

    assert "time" not in dataset.dims
    assert "step" not in dataset.coords
    assert dataset["TEMPERATURE_ml"].dims == ("hybrid", "y", "x")
    assert dataset["SURFTEMPERATURE"].dims == ("y", "x")
    assert np.array_equal(dataset["TEMPERATURE_ml"].sel(hybrid=90).values, reference(forecast_fields, "S090TEMPERATURE"))
    assert dataset["TEMPERATURE_ml"].isel(hybrid=slice(0, 2), y=0).values.shape == (2, 39)
