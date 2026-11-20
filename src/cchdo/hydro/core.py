"""Core operations on a CCHDO CF/netCDF file."""

from collections.abc import Hashable
from enum import StrEnum, auto
from typing import Literal

import numpy as np
import numpy.typing as npt
import xarray as xr

from cchdo.hydro.checks import check_ancillary_variables
from cchdo.hydro.consts import (
    COORDS,
    CTDPRS,
    DIMS,
    FILLS_MAP,
)
from cchdo.hydro.dt import combine_dt
from cchdo.hydro.flags import (
    ExchangeBottleFlag,
    ExchangeCTDFlag,
    ExchangeFlag,
    ExchangeSampleFlag,
)
from cchdo.hydro.types import FileType
from cchdo.hydro.utils import (
    add_cdom_coordinate,
    add_geometry_var,
    add_profile_type,
    flatten_cdom_coordinate,
    set_axis_attrs,
    set_coordinate_encoding_fill,
)
from cchdo.params import WHPName, WHPNames

dtype_map = {"string": "U", "integer": "float32", "decimal": "float64"}

FLAG_SCHEME: dict[str, type[ExchangeFlag]] = {
    "woce_bottle": ExchangeBottleFlag,
    "woce_discrete": ExchangeSampleFlag,
    "woce_ctd": ExchangeCTDFlag,
}


class ColumnType(StrEnum):
    DATA = auto()
    FLAG = auto()
    ERROR = auto()
    URL = auto()


URL_SHAPE = (
    int
    | tuple[()]
    | tuple[Literal["N_PROF"]]
    | tuple[Literal["N_PROF"], Literal["N_LEVELS"]]
)


def dataarray_factory(
    param: WHPName,
    ctype: ColumnType = ColumnType.DATA,
    N_PROF=0,
    N_LEVELS=0,
    strlen=0,
    url_shape: URL_SHAPE = (),
) -> xr.DataArray:
    dtype = dtype_map[param.dtype]
    if param.dtype == "string":
        dtype = f"U{strlen}"
    fill = FILLS_MAP[param.dtype]
    name = param.nc_varname
    scope = param.scope

    if ctype == ColumnType.FLAG:
        dtype = dtype_map["integer"]
        fill = FILLS_MAP["integer"]
        name = param.as_flag().nc_varname

    if ctype == ColumnType.ERROR:
        name = param.as_error().nc_varname

    if ctype == ColumnType.URL:
        dtype = np.dtypes.StringDType
        fill = FILLS_MAP["string"]
        name = param.as_url().nc_varname

        match url_shape:
            case (int(n),) | int(n):
                scope = n
            case () if param.scope in ("sample", "profile", "cruise"):
                scope = "cruise"
            case ("N_PROF",) | "N_PROF" if param.scope in ("sample", "profile"):
                scope = "profile"
            case ("N_PROF", "N_LEVELS") if param.scope in ("sample"):
                scope = "sample"
            case _:
                raise ValueError

    match scope:
        case "profile":
            arr = np.full((N_PROF), fill_value=fill, dtype=dtype)
            var_da = xr.DataArray(arr, dims=DIMS[: arr.ndim], name=name)
        case "sample":
            arr = np.full((N_PROF, N_LEVELS), fill_value=fill, dtype=dtype)
            var_da = xr.DataArray(arr, dims=DIMS[: arr.ndim], name=name)
        case "cruise":
            arr = np.full((), fill_value=fill, dtype=dtype)
            var_da = xr.DataArray(arr, dims=DIMS[: arr.ndim], name=name)
        case int(n):
            arr = np.full(n, fill_value=fill, dtype=dtype)
            var_da = xr.DataArray(arr, dims=f"N_{name}", name=name)
        case _:
            raise ValueError(f"found unknown scope, got {scope}")

    attrs = param.get_nc_attrs()
    if "C_format" in attrs:
        attrs["C_format_source"] = "database"

    if ctype == ColumnType.ERROR:
        attrs = param.as_error().get_nc_attrs()

    if ctype == ColumnType.FLAG and param.flag_w in FLAG_SCHEME:
        flag_defs = FLAG_SCHEME[param.flag_w]
        flag_values = []
        flag_meanings = []
        for flag in flag_defs:
            flag_values.append(int(flag))
            flag_meanings.append(flag.cf_def)

        odv_conventions_map = {
            "woce_bottle": "WOCESAMPLE - WOCE Quality Codes for the sampling device itself",
            "woce_ctd": "WOCECTD - WOCE Quality Codes for CTD instrument measurements",
            "woce_discrete": "WOCEBOTTLE - WOCE Quality Codes for water sample (bottle) measurements",
        }

        attrs = {
            "standard_name": "status_flag",
            "flag_values": np.array(flag_values, dtype="int8"),
            "flag_meanings": " ".join(flag_meanings),
            "conventions": odv_conventions_map[param.flag_w],
        }
    if ctype == ColumnType.URL:
        attrs = {
            "whp_name": param.as_url().ex_varname,
            "cchdo_role": "data_url",
            "comment": "URLs to external data for this variable or placeholder variable",
        }

    var_da.attrs.update(attrs)

    if param.dtype != "decimal":
        try:
            del var_da.attrs["C_format"]
        except KeyError:
            pass
        try:
            del var_da.attrs["C_format_source"]
        except KeyError:
            pass

    if param.dtype == "string":
        var_da.encoding["dtype"] = "S1"

    if param.dtype == "integer":
        var_da.encoding["dtype"] = "int32"
        var_da.encoding["_FillValue"] = -999  # classic

    if param in COORDS and param != CTDPRS:
        var_da.encoding["_FillValue"] = None
        if param.dtype == "integer":
            var_da = var_da.fillna(-999).astype("int32")

    if ctype == ColumnType.FLAG:
        var_da.encoding["dtype"] = "int8"
        var_da.encoding["_FillValue"] = 9

    var_da.encoding["zlib"] = True

    return var_da


def remove_param(
    ds: xr.Dataset,
    param: WHPName | str,
    *,
    delete_param: bool = False,
    delete_flag: bool = False,
    delete_error: bool = False,
    delete_url: bool = False,
    delete_ancillary=False,
    require_empty: bool = True,
) -> xr.Dataset:
    """Remove a parameter and/or its ancillary variables from a dataset.

    Since this function is rather destructive, by default, it is basically a no-op, you must make a choice when calling to delete the parameter or ancillary variable.

    :param ds: The dataset to remove a param from.
    :param param: A string or ``WHPName`` instance of a parameter, strings are in the form ``"param [unit]"`` or ``"param"`` if unitless, e.g. ``"OXYGEN [UMOL/KG]"`` or ``"EXPOCODE"``
    :param delete_param: If True, delete this parameter and all associated ancillary variables. Defaults to False.
    :param delete_flag: If True, delete this parameters flag, Defaults to False.
    :param delete_error: If True, delete this parameters error variable. Defaults to False.
    :param delete_url: If True, delete this parameters url variable. Defaults to False.
    :param delete_ancillary: Currently a no-op.
    :param require_empty: If True, require that all the variables that will be deleted contain exclusively fill values, defualts to True

    :returns: A new dataset with the requested variables removed, will return a new dataset even if the results of calling this function are no-op
    """
    if isinstance(param, str):
        _param = WHPNames[param]
    else:
        _param = param

    # deleting the primary var requries the delete cascade
    if delete_param is True:
        delete_flag = True
        delete_error = True
        # TODO ancillary
        # delete_ancillary = True

    nc_name = _param.nc_varname
    nc_flag = _param.as_flag().nc_varname
    nc_error = _param.as_error().nc_varname
    nc_url = _param.as_url().nc_varname

    to_delete = []
    if delete_param:
        to_delete.append(nc_name)
    if delete_flag:
        to_delete.append(nc_flag)
    if delete_error:
        to_delete.append(nc_error)
    if delete_url:
        to_delete.append(nc_url)

    if require_empty:
        for _name in to_delete:
            if _name not in ds:
                continue
            data = ds[_name]
            # TODO: handle string arrays
            if not np.isnan(data).all():
                raise ValueError(f"{_name} is not empty")

    ds = ds.copy()
    ds = flatten_cdom_coordinate(ds)
    # TODO: this relies on the param name, should rely on attrs somehow
    base_param = ds[_param.nc_varname]
    ancillary_vars = {
        name: ds[name]
        for name in base_param.attrs.get("ancillary_variables", "").split()
    }

    for _name in to_delete:
        try:
            del ds[_name]
        except KeyError:
            pass
        try:
            del ancillary_vars[_name]
        except KeyError:
            pass

    if nc_name in ds:
        new_ancillary_variables = " ".join(sorted(ancillary_vars))
        if new_ancillary_variables != "":
            ds[nc_name].attrs["ancillary_variables"] = new_ancillary_variables
        else:
            try:
                del ds[nc_name].attrs["ancillary_variables"]
            except KeyError:
                pass

    ds = add_cdom_coordinate(ds)
    check_ancillary_variables(ds)
    return ds


def add_param(
    ds: xr.Dataset,
    param: WHPName | str,
    *,
    with_flag: bool = False,
    with_error: bool = False,
    with_ancillary=None,
    with_url=None,
) -> xr.Dataset:
    """Add a new parameter, and optionally some ancillary associated variables to a dataset.

    This function is idempotent and will not overwrite any existing data or parameters.
    To add a flag or error parameter to an existing parameter is done by setting the `with_flag` or `with_error` arguments to `True`.

    :param ds: Dataset to add a param to
    :param param: A string or ``WHPName`` instance of a parameter, strings are in the form ``"param [unit]"`` or ``"param"`` if unitless, e.g. ``"OXYGEN [UMOL/KG]"`` or ``"EXPOCODE"``
    :param with_flag: If True, also add a quality flag variable, defaults to False
    :param with_error: If True, also add an error variable if one is defined for this parent parameter, defaults to False
    :param with_ancillary: Currently a no-op, hopefully will be used to add ancillary variable for things like analytical temperature
    :return: A new dataset with the requested variables added, will return a new dataset even if the results of calling this function are no-op"""
    if isinstance(param, str):
        _param = WHPNames[param]
    else:
        _param = param

    _ds = ds.copy()
    _ds = flatten_cdom_coordinate(_ds)
    vars_to_add = []

    if _param.nc_varname in _ds:
        var = _ds[_param.nc_varname]
    else:
        var = dataarray_factory(
            _param, N_PROF=ds.sizes["N_PROF"], N_LEVELS=ds.sizes["N_LEVELS"]
        )
        vars_to_add.append(var)

    ancillary: set[str] = set(var.attrs.get("ancillary_variables", "").split())

    if with_flag and _param.as_flag().nc_varname not in _ds:
        flag_var = dataarray_factory(
            _param,
            N_PROF=ds.sizes["N_PROF"],
            N_LEVELS=ds.sizes["N_LEVELS"],
            ctype=ColumnType.FLAG,
        )
        ancillary.add(str(flag_var.name))
        vars_to_add.append(flag_var)

    if with_error and _param.as_error().nc_varname is None:
        raise ValueError(f"{_param} does not have a defined error/uncertainty name")

    if with_error and _param.as_error().nc_varname not in _ds:
        error_var = dataarray_factory(
            _param,
            N_PROF=ds.sizes["N_PROF"],
            N_LEVELS=ds.sizes["N_LEVELS"],
            ctype=ColumnType.ERROR,
        )
        ancillary.add(str(error_var.name))
        vars_to_add.append(error_var)

    if (
        with_url is not None and f"{_param.nc_varname}_url" not in _ds
    ):  # TODO: upstream to cchdo.params
        url_var = dataarray_factory(
            _param,
            N_PROF=ds.sizes["N_PROF"],
            N_LEVELS=ds.sizes["N_LEVELS"],
            ctype=ColumnType.URL,
            url_shape=with_url,
        )
        ancillary.add(str(url_var.name))
        vars_to_add.append(url_var)

    if ancillary:
        var.attrs["ancillary_variables"] = " ".join(sorted(ancillary))

    for add_var in vars_to_add:
        _ds[add_var.name] = add_var

    _ds = add_cdom_coordinate(_ds)
    check_ancillary_variables(_ds)

    return _ds


def add_profile_level(ds: xr.Dataset, idx, levels) -> xr.Dataset:
    return ds


def add_level(ds: xr.Dataset, n_levels=1) -> xr.Dataset:
    """Expand the size of N_LEVELS

    This essentially expands the slots avaialble for data and does not add any actual valid levels to a profile.
    """
    return ds.pad({"N_LEVELS": (0, n_levels)})


def add_profile(
    ds: xr.Dataset,
    expocode: npt.ArrayLike,
    station: npt.ArrayLike,
    cast: npt.ArrayLike,
    time: npt.ArrayLike,
    latitude: npt.ArrayLike,
    longitude: npt.ArrayLike,
    profile_type: npt.ArrayLike,
) -> xr.Dataset:
    """Add one or more profiles to the dataset.

    Arguments maybe be scalar or 1d arrays, all 1d arrays must be of the same size.
    Scalars will be broadcast against any 1d arrays
    """
    old_sizes = ds.sizes

    ds = ds.copy()

    (
        expocode,
        station,
        cast,
        time,
        latitude,
        longitude,
        profile_type,
    ) = np.broadcast_arrays(
        np.atleast_1d(expocode), station, cast, time, latitude, longitude, profile_type
    )

    new_profs: dict[Hashable, npt.NDArray] = {
        "expocode": expocode,
        "station": station,
        "cast": cast,
        "time": time.astype("datetime64[ns]"),  # ensure ns precision for now
        "latitude": latitude,
        "longitude": longitude,
        "profile_type": profile_type,
    }

    ds = ds.pad({"N_PROF": (0, len(expocode))})
    for param, value in new_profs.items():
        ds[param][old_sizes["N_PROF"] :] = value

    # TODO integrity tests?
    # TODO sorting profiles?
    return ds


def create_new() -> xr.Dataset:
    """Create an empty CF Dataset with the minimum required contents."""
    dataarrays = {}
    for param in COORDS:
        dataarrays[param.nc_name] = dataarray_factory(param)
    ds = xr.Dataset(dataarrays)

    ds = set_coordinate_encoding_fill(ds)

    ds = combine_dt(ds)

    ds = ds.set_coords([coord.nc_name for coord in COORDS if coord.nc_name in ds])

    ds = add_profile_type(ds, FileType.BOTTLE)  # just adds the var if no dims > 0
    ds = set_axis_attrs(ds)
    ds = add_geometry_var(ds)
    return ds
