"""xarray backend for FA files: ``xarray.open_dataset(path, engine="fa")``.

Opening a file reads its index and frame only, as ``FASource`` does. Every data variable is a lazy
array that reads and decodes one record per level, and only for the levels that are indexed. With
``chunks={}`` each record becomes one dask chunk, so a computation decodes the records it needs, in
parallel.

Layout of the dataset:

- one variable per FA variable and level type. A variable on levels is named after its variable
  with a suffix for the level type (``TEMPERATURE_pl``, ``WIND.U.PHYS_ml``), always, so that names
  do not depend on what else a file holds. A field on a single level keeps its FA name
  (``MSLPRESSURE``, ``SFX.T2M``);
- one dimension per level type (``pressure``, ``hybrid``, ...), holding every level of that type
  in the file. A level that a variable does not have reads as NaN, without touching the file;
- ``time`` (the valid time, length 1, so that files concatenate along it) with ``step`` and
  ``forecast_reference_time`` along it. A file without a valid date (climate files carry
  placeholder dates) has no time dimension;
- ``x`` and ``y`` in the projection, the 2-D ``latitude`` and ``longitude``, and a CF grid mapping
  ``crs`` that every variable refers to.
"""

import os

import numpy as np
from xarray import Dataset, Variable
from xarray.backends import BackendArray, BackendEntrypoint
from xarray.core import indexing

from .fafile import FAFile, is_lfi
from .field import FAData, parse_name
from .geography import FAGeography, proj_string

# earthkit level type -> (dimension, suffix of the variable name, attributes of the coordinate)
LEVEL_TYPES = {
    "hybrid": ("hybrid", "ml", {"long_name": "model level number", "positive": "down"}),
    "pressure": (
        "pressure",
        "pl",
        {"standard_name": "air_pressure", "long_name": "pressure", "units": "hPa", "positive": "down"},
    ),
    "height_above_ground_level": (
        "height",
        "hl",
        {"standard_name": "height", "long_name": "height above the ground", "units": "m", "positive": "up"},
    ),
    "potential_vorticity": ("potential_vorticity", "pv", {"long_name": "potential vorticity level, as in the FA name"}),
    "potential_temperature": (
        "potential_temperature",
        "pt",
        {"standard_name": "air_potential_temperature", "long_name": "potential temperature", "units": "K"},
    ),
    "temperature": ("isotherm", "isot", {"long_name": "temperature of the isotherm", "units": "K"}),
}

CRS_NAME = "crs"


def _as_set(value):
    if value is None:
        return None
    return {value} if isinstance(value, str) else set(value)


def _level_type_name(level_type):
    return level_type or "unknown"


def _collect(fafile, variables, level_types, drop_variables):
    """Return {name: (FA variable, level type, {level: record})}, in file order."""
    groups = {}
    for record in fafile.records:
        variable, level, level_type = parse_name(record.name)
        name = f"{variable}_{LEVEL_TYPES[level_type][1]}" if level_type in LEVEL_TYPES else variable
        if variables is not None and variable not in variables and name not in variables:
            continue
        if level_types is not None and _level_type_name(level_type) not in level_types:
            continue
        if name in drop_variables:
            continue
        group = groups.setdefault(name, (variable, level_type, {}))
        if level in group[2]:
            raise ValueError(f"{fafile.path}: two records for {name} at level {level}: {group[2][level].name}, {record.name}")
        group[2][level] = record
    return groups


class FABackendArray(BackendArray):
    """The values of one variable; reads a record per level when indexed.

    The array has the dimensions ``([time,] [level,] y, x)``. ``records`` holds one record per
    level, or None for a level the variable does not have.
    """

    def __init__(self, fafile, records, has_time, has_level, dtype):
        self.fafile = fafile
        self.records = records
        self.has_time = has_time
        self.has_level = has_level
        self.dtype = np.dtype(dtype)
        frame = fafile.frame
        self._plane = (frame.ny, frame.nx)
        self.shape = (1,) * has_time + (len(records),) * has_level + self._plane

    def __getitem__(self, key):
        return indexing.explicit_indexing_adapter(key, self.shape, indexing.IndexingSupport.BASIC, self._getitem)

    def _read(self, i):
        record = self.records[i]
        if record is None:
            return np.full(self._plane, np.nan, self.dtype)
        return FAData(self.fafile, record).get_values(self.dtype)

    def _getitem(self, key):
        key = tuple(key)
        time_key, key = (key[0], key[1:]) if self.has_time else (None, key)
        level_key, (y_key, x_key) = (key[0], key[1:]) if self.has_level else (0, key)

        levels = range(len(self.records))[level_key]
        chosen = [levels] if isinstance(levels, int) else list(levels)
        times = 1 if not isinstance(time_key, slice) else len(range(1)[time_key])
        plane = np.empty(self._plane, dtype=bool)[y_key, x_key].shape

        stack = np.empty((len(chosen),) + plane, self.dtype)
        if times and stack.size:
            for k, i in enumerate(chosen):
                stack[k] = self._read(i)[y_key, x_key]
        out = stack[0] if isinstance(levels, int) else stack
        if isinstance(time_key, slice):
            out = out[None][:times]
        return out


def _coordinates(fafile):
    frame = fafile.frame
    geography = FAGeography(frame)
    x, y = geography._axes
    lon, lat = geography._lonlat
    if frame.projection == "regular_ll":
        x_attrs = {"standard_name": "longitude", "units": "degrees_east"}
        y_attrs = {"standard_name": "latitude", "units": "degrees_north"}
    else:
        x_attrs = {"standard_name": "projection_x_coordinate", "units": "m"}
        y_attrs = {"standard_name": "projection_y_coordinate", "units": "m"}

    import pyproj

    crs = pyproj.CRS(proj_string(frame))
    crs_attrs = crs.to_cf()
    crs_attrs["proj4"] = proj_string(frame)

    coords = {
        "x": Variable("x", np.array(x), x_attrs),
        "y": Variable("y", np.array(y), y_attrs),
        "latitude": Variable(("y", "x"), np.array(lat), {"standard_name": "latitude", "units": "degrees_north"}),
        "longitude": Variable(("y", "x"), np.array(lon), {"standard_name": "longitude", "units": "degrees_east"}),
        CRS_NAME: Variable((), np.int32(0), crs_attrs),
    }

    if fafile.base_datetime is not None and fafile.step is not None:
        base = np.datetime64(fafile.base_datetime, "ns")
        step = np.timedelta64(fafile.step, "ns")
        coords["time"] = Variable("time", [base + step], {"standard_name": "time", "long_name": "valid time"})
        coords["step"] = Variable("time", [step], {"standard_name": "forecast_period", "long_name": "time since the start of the forecast"})
        coords["forecast_reference_time"] = Variable(
            "time", [base], {"standard_name": "forecast_reference_time", "long_name": "start of the forecast"}
        )
    return coords


def open_fa_dataset(path, *, variables=None, level_type=None, drop_variables=None, dtype="float64"):
    """Open one FA file as a lazy xarray Dataset; see the module docstring for the layout."""
    fafile = FAFile(path)
    groups = _collect(fafile, _as_set(variables), _as_set(level_type), _as_set(drop_variables) or set())

    coords = _coordinates(fafile)
    has_time = "time" in coords
    lead = ("time",) if has_time else ()

    # every level of each level type among the selected variables, in ascending order
    levels = {}
    for _, level_type, by_level in groups.values():
        if level_type in LEVEL_TYPES:
            levels.setdefault(level_type, set()).update(by_level)
    for level_type, values in levels.items():
        dim, _, attrs = LEVEL_TYPES[level_type]
        values = sorted(values)
        levels[level_type] = values
        coords[dim] = Variable(dim, np.array(values), attrs)

    frame = fafile.frame
    data_vars = {}
    for name, (variable, level_type, by_level) in groups.items():
        attrs = {"fa_variable": variable, "fa_level_type": _level_type_name(level_type), "grid_mapping": CRS_NAME}
        encoding = {"source": fafile.path, "dtype": np.dtype(dtype)}
        if level_type in LEVEL_TYPES:
            dim = LEVEL_TYPES[level_type][0]
            records = [by_level.get(level) for level in levels[level_type]]
            dims = lead + (dim, "y", "x")
            encoding["preferred_chunks"] = dict(zip(dims, (1,) * len(lead) + (1, frame.ny, frame.nx)))
        else:
            (record,) = by_level.values()
            records = [record]
            attrs["fa_name"] = record.name
            dims = lead + ("y", "x")
            encoding["preferred_chunks"] = dict(zip(dims, (1,) * len(lead) + (frame.ny, frame.nx)))
        array = FABackendArray(fafile, records, has_time, level_type in LEVEL_TYPES, dtype)
        data_vars[name] = Variable(dims, indexing.LazilyIndexedArray(array), attrs, encoding)

    attrs = {"Conventions": "CF-1.8", "source": "FA file, read by earthkit-data-fa", "fa_projection": frame.projection}
    dataset = Dataset(data_vars, coords, attrs)
    dataset.set_close(fafile.close)
    return dataset


class FABackendEntrypoint(BackendEntrypoint):
    description = "Open FA files (ALADIN/ARPEGE/AROME/ALARO) lazily, with earthkit-data-fa"
    url = "https://github.com/mpvginde/earthkit-data-fa"
    open_dataset_parameters = ("filename_or_obj", "drop_variables", "variables", "level_type", "dtype")

    def open_dataset(self, filename_or_obj, *, drop_variables=None, variables=None, level_type=None, dtype="float64"):
        if not isinstance(filename_or_obj, (str, os.PathLike)):
            raise TypeError(f"the fa engine opens a path, not {type(filename_or_obj).__name__}")
        return open_fa_dataset(
            filename_or_obj, variables=variables, level_type=level_type, drop_variables=drop_variables, dtype=dtype
        )

    def guess_can_open(self, filename_or_obj):
        try:
            path = os.fspath(filename_or_obj)
        except TypeError:
            return False
        return os.path.isfile(path) and is_lfi(path)
