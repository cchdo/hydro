import os
import re
import string
from collections import defaultdict
from collections.abc import KeysView
from datetime import UTC, datetime
from io import BufferedWriter, BytesIO
from typing import Any, Literal, NamedTuple, cast
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import xarray as xr

from cchdo.hydro.checks import check_flags as _check_flags
from cchdo.hydro.core import dataarray_factory
from cchdo.hydro.types import FileType
from cchdo.hydro.utils import (
    all_same,
    extract_numeric_precisions,
    flatten_cdom_coordinate,
)
from cchdo.params import WHPName, WHPNames, to_odv

FLAG_NAME = "cchdo.hydro._qc"
ERROR_NAME = "cchdo.hydro._error"
URL_NAME = "cchdo.hydro._url"

PathType = str | bytes | os.PathLike


def write_or_return(
    data: bytes, path_or_fobj: PathType | BufferedWriter | None = None
) -> bytes | None:
    # assume path_or_fobj is an open filelike
    if path_or_fobj is None:
        return data

    if isinstance(path_or_fobj, BufferedWriter):
        try:
            path_or_fobj.write(data)
        except TypeError as error:
            raise TypeError("File must be open for bytes writing") from error
    else:
        with open(path_or_fobj, "wb") as f:
            f.write(data)

    return None


# maybe temp location for FQ merge machinery
class FQPointKey(NamedTuple):
    expocode: str
    station: str
    cast: int
    sample: str


class FQProfileKey(NamedTuple):
    expocode: str
    station: str
    cast: int


NormalizedFQ = list[dict[str, str | float]]


class WHPIndxer:
    def __init__(self, obj: xr.Dataset) -> None:
        self._obj = obj
        self._cache = {}
        self.n_prof = pd.MultiIndex.from_arrays(
            [
                obj.expocode.data,
                obj.station.data,
                obj.cast.data,
            ],
            names=["expocode", "station", "cast"],
        )
        self.n_level = []
        for _, prof in obj.groupby("N_PROF", squeeze=False):
            data = prof.sample.squeeze("N_PROF").data
            self.n_level.append(pd.Index(data[data != ""]))

    def __getitem__(self, key: FQProfileKey | FQPointKey):
        try:
            return self._cache[key]
        except KeyError:
            pass

        prof_idx = self.n_prof.get_loc((key.expocode, key.station, key.cast))
        if isinstance(key, FQPointKey):
            level_idx = self.n_level[prof_idx].get_loc(key.sample)
        else:
            level_idx = None
        ret = prof_idx, level_idx
        self._cache[key] = ret
        return ret

    def convert_fq(self, fq: NormalizedFQ, check_dupes=True) -> NormalizedFQ:
        """Convert the FQ json to be in terms of dims actually in the dataset"""
        new_fq = []
        for line in fq:
            new_line = line.copy()
            if line.keys() >= {"EXPOCODE", "STNNBR", "CASTNO", "SAMPNO"}:
                key = FQPointKey(
                    str(new_line.pop("EXPOCODE")),
                    str(new_line.pop("STNNBR")),
                    int(new_line.pop("CASTNO")),
                    str(new_line.pop("SAMPNO")),
                )
                prof_n, level_n = self[key]
                new_line["N_PROF"] = prof_n
                new_line["N_LEVELS"] = level_n
            elif line.keys() >= {"EXPOCODE", "STNNBR", "CASTNO"}:
                key = FQProfileKey(
                    str(new_line.pop("EXPOCODE")),
                    str(new_line.pop("STNNBR")),
                    int(new_line.pop("CASTNO")),
                )
                prof_n, _level_n = self[key]
                new_line["N_PROF"] = prof_n
            elif (
                len(dim_keys := line.keys() & self._obj.sizes.keys()) > 0
            ):  # TODO use self._obj.dims once it is a set upstream
                for dim_key in dim_keys:
                    if line[dim_key] not in self._obj[dim_key]:
                        raise KeyError(
                            f"Value `{line[dim_key]!r}` for coordinate {dim_key} not in dataset: {line!r}"
                        )
            new_fq.append(new_line)
        if check_dupes:  # implies normalization, otherwise normalization is not requried for the merge machinery
            normalized_fq = defaultdict(dict)
            for line in new_fq:
                keys = (
                    line.keys() & self._obj.sizes.keys()
                )  # TODO use self._obj.dims once it is a set upstream
                key = tuple(
                    sorted((key, line.pop(key)) for key in keys)
                )  # TODO use a frozen dict once min python is 3.15
                if dups := normalized_fq[key] & line.keys():
                    raise ValueError(
                        f"The same data point is updated more than once: {dups} at {key}."
                        " Note that this is after the EXPOCODE, STNNBR, CASTNO, SAMPNO have been converted into N_LEVELS and N_PROF coordinates"
                    )
                normalized_fq[key].update(line)
            new_fq: NormalizedFQ = [
                dict(key, **value) for key, value in normalized_fq.items()
            ]
        return new_fq


def fq_get_precisions(fq: NormalizedFQ) -> dict[str, int]:
    collect: dict[str, list[str]] = defaultdict(list)
    for value in fq:
        for param, data in value.items():
            if isinstance(data, str):
                collect[param].append(data)

    return {
        param: extract_numeric_precisions(data).item()
        for param, data in collect.items()
    }


FTypeOptions = Literal["cf", "exchange", "coards", "woce"]


@xr.register_dataarray_accessor("cchdo")
class CCHDOAAccessor:
    def __init__(self, xarray_obj: xr.DataArray):
        self._obj = xarray_obj

    @property
    def whpname(self) -> WHPName | None:
        whp_name: str | None = self._obj.attrs.get("whp_name")
        whp_unit: str | None = self._obj.attrs.get("whp_unit")
        return WHPNames.get((whp_name, whp_unit))


@xr.register_dataset_accessor("cchdo")
class CCHDOAccessor:
    def __init__(self, xarray_obj: xr.Dataset):
        self._obj = xarray_obj

    def jsonld(self) -> dict:  # ty:ignore[missing-type-argument]
        # ignoring the type error here becuase the json-ld output is too complicated (also probably going away)
        # we are going to mess with it a little
        obj = self._obj.copy()

        import gsw

        DEPTH = WHPNames["CTDDEPTH [METERS]"]

        base_schema: dict[str, Any] = {
            "@context": {"@vocab": "https://schema.org/"},
            "@id": f"{obj.expocode[0].item()}_{obj.profile_type[0].item()}",  # what would this actually be?
            "@type": "Dataset",
        }
        variableMeasured = []
        NS_TO_S = 1000000000

        # Inject calculated depth if not already present
        if DEPTH.nc_varname not in obj.variables:
            depth_da = dataarray_factory(
                DEPTH, N_PROF=obj.sizes["N_PROF"], N_LEVELS=obj.sizes["N_LEVELS"]
            )
            depth_da.data = -gsw.z_from_p(obj.pressure, obj.latitude)
            obj[DEPTH.nc_varname] = depth_da

        minx, maxx, miny, maxy, maxz = None, None, None, None, None
        for var, da in obj.variables.items():
            if "standard_name" not in da.attrs:
                continue
            standard_name = da.attrs["standard_name"]

            if standard_name == "status_flag":
                continue
            variableMeasuredDict = {
                "@type": "PropertyValue",
                "name": var,
                "propertyID": f"http://vocab.nerc.ac.uk/standard_name/{standard_name}",
            }
            if "units" in da.attrs:
                variableMeasuredDict["unitText"] = da.attrs["units"]

            # min/max calculations
            min_v = np.nanmin(da.values).item()
            max_v = np.nanmax(da.values).item()

            # special case time to make it a unix UNIX timestamp... units are ???
            if standard_name == "time":
                min_v = min_v // NS_TO_S
                max_v = max_v // NS_TO_S

            # special case longitude so that "min" and "max" are always westernmost and easternmost
            if standard_name == "longitude" and max_v - min_v > 180:
                max_v = np.nanmax(da.values, where=da.values < 0, initial=-180)
                min_v = np.nanmin(da.values, where=da.values > 0, initial=180)
            if not np.isnan(min_v):
                variableMeasuredDict["minValue"] = min_v
            if not np.isnan(max_v):
                variableMeasuredDict["maxValue"] = max_v
            # if include_description and (sname := CFStandardNames.get(standard_name)) is not None:
            #    variableMeasuredDict["description"] = sname.description

            if standard_name == "longitude":
                minx = min_v
                maxx = max_v
            if standard_name == "latitude":
                miny = min_v
                maxy = max_v
            if standard_name == "depth":
                maxz = max_v

            variableMeasured.append(variableMeasuredDict)
        if (
            minx is not None
            and maxx is not None
            and miny is not None
            and maxy is not None
            and maxz is not None
        ):
            base_schema["spatialCoverage"] = {
                "@type": "Place",
                "geo": {
                    "@type": "GeoShape",
                    "box": f"{miny} {minx} {maxy} {maxx}",
                    "elevation": -int(maxz),
                },
            }

        dtstart = np.min(obj.time).dt.strftime("%Y-%m-%d").item()
        dtend = np.max(obj.time).dt.strftime("%Y-%m-%d").item()
        base_schema["temporalCoverage"] = f"{dtstart}/{dtend}"

        base_schema["variableMeasured"] = variableMeasured
        return base_schema  # TODO pydantic models?

    def to_coards(self, path=None):
        from .legacy.coards import to_coards

        return write_or_return(to_coards(self._obj), path)

    def to_woce(self, path=None):
        from .legacy.woce import to_woce

        return write_or_return(to_woce(self._obj), path)

    def to_sum(self, path=None):
        """NetCDF to WOCE sumfile maker.

        This is missing some information that is not included anymore (wire out, height above bottom).
        It is especially lacking in including woce parameter IDs
        """
        COMMENTS = "CCHDO SumFile"  # TODO is there a better way?
        SUM_COLUMN_HEADERS_1 = [
            "SHIP/CRS",
            "WOCE",
            "",
            "",
            "CAST",
            "",
            "UTC",
            "EVENT",
            "",
            "POSITION",
            "",
            "UNC",
            "HT ABOVE",
            "WIRE",
            "MAX",
            "NO. OF",
            "",
            "",
        ]
        SUM_COLUMN_HEADERS_2 = [
            "EXPOCODE",
            "SECT",
            "STNNBR",
            "CASTNO",
            "TYPE",
            "DATE",
            "TIME",
            "CODE",
            "LATITUDE",
            "LONGITUDE",
            "NAV",
            "DEPTH",
            "BOTTOM",
            "OUT",
            "PRESS",
            "BOTTLES",
            "PARAMETERS",
            "COMMENTS",
        ]

        SUM_COL_JUSTIFICATION = [  # note that python calls this "align"
            "<",  # expo
            "<",  # woce line
            ">",  # station
            ">",  # cast
            ">",  # type
            "<",  # date
            ">",  # time
            ">",  # EVENT (guess at justification)
            "<",  # position 1
            "<",  # position 2
            "<",  # NAV (guess at justification)
            ">",  # depth
            ">",  # height
            ">",  # wire out
            ">",  # pres
            ">",  # no bottles
            "<",  # params
            "<",  # comments
        ]

        def sum_lat(deg_float):
            deg = abs(int(deg_float))
            if deg_float >= 0:
                hem = "N"
                dec = deg_float % 1
            else:
                hem = "S"
                dec = -(deg_float % -1)

            mins = 60 * dec

            return f"{deg:>2d} {mins:05.2f} {hem}"

        def sum_lon(deg_float):
            deg = abs(int(deg_float))
            if deg_float >= 0:
                hem = "E"
                dec = deg_float % 1
            else:
                hem = "W"
                dec = -(deg_float % -1)

            mins = 60 * dec

            return f"{deg:>3d} {mins:05.2f} {hem}"

        col_widths = [len(s) for s in SUM_COLUMN_HEADERS_1]
        col_widths = [
            max(x, len(s))
            for x, s in zip(col_widths, SUM_COLUMN_HEADERS_2, strict=True)
        ]

        sum_rows = []
        for _, prof in self._obj.groupby("N_PROF", squeeze=False):
            prof = prof.squeeze("N_PROF")
            dt = pd.to_datetime(prof.time.values)

            sect_id = ""
            sect_ids = prof.filter_by_attrs(whp_name="SECT_ID")
            for ids in sect_ids.values():
                sect_id = str(ids.values)
                break

            depth = ""
            depths = prof.filter_by_attrs(whp_name="DEPTH")
            for meters in depths.values():
                depth = f"{meters.values:.0f}"
                if depth == "nan":
                    depth = ""
                break

            no_of_bottles = (
                f"{sum(prof.sample.values != '')}" if prof.profile_type == "B" else ""
            )

            row = [""] * len(col_widths)
            row[0] = str(
                prof.expocode.values
            )  # TODO? Limit to 12 chars as per 3.3.1 of woce manual
            row[1] = sect_id  # TODO? Maybe also limit to 12 chars?
            row[2] = str(prof.station.values)
            row[3] = str(prof.cast.values)
            row[4] = "ROS"
            row[5] = dt.strftime("%m%d%y")
            row[6] = dt.strftime("%H%M")
            row[7] = "BO"
            row[8] = sum_lat(prof.latitude.values)
            row[9] = sum_lon(prof.longitude.values)
            row[10] = "GPS"
            row[11] = depth
            row[12] = ""  # height above "BOTTOM"
            row[13] = ""  # "WIRE" out
            row[14] = f"{max(prof.pressure.values):.0f}"
            row[15] = no_of_bottles
            row[16] = (
                ""  # "PARAMS" we have this info... needs to be calculated on a per profile basis though...
            )
            row[17] = ""  # "COMMENTS"
            sum_rows.append(row)
            col_widths = [max(x, len(s)) for x, s in zip(col_widths, row, strict=True)]

        formats = []
        for width, align in zip(col_widths, SUM_COL_JUSTIFICATION, strict=True):
            formats.append("{: " + align + str(width) + "}")
        format_str = " ".join(formats)

        HEADERS_1 = format_str.format(*SUM_COLUMN_HEADERS_1)
        HEADERS_2 = format_str.format(*SUM_COLUMN_HEADERS_2)
        SEP_LINE = "-" * (sum(col_widths) + len(col_widths))
        SUM_ROWS = [format_str.format(*row) for row in sum_rows]

        sum_file = "\n".join(
            [COMMENTS, HEADERS_1, HEADERS_2, SEP_LINE, *SUM_ROWS]
        ).encode("ascii")
        return write_or_return(sum_file, path)

    @property
    def __geo_interface__(self):
        """The station positions as a MultiPoint geo interface.

        See https://gist.github.com/sgillies/2217756
        """
        ds = self._obj
        coords = np.column_stack((ds.longitude, ds.latitude))

        return {"type": "MultiPoint", "coordinates": coords.tolist()}

    @property
    def track(self):
        """A dict which can be dumped to json which conforms to the expected structure for the CCHDO website."""
        geo = self.__geo_interface__
        if len(geo["coordinates"]) == 1:
            # Website only supports LineString which must contain at least 2 points
            # They can be the same point though
            geo["coordinates"].append(geo["coordinates"][0])

        geo["type"] = "LineString"
        return geo

    @staticmethod
    def _gen_fname(
        expocode: str,
        station: str,
        cast: int,
        profile_type: FileType,
        profile_count: int = 1,
        ftype: FTypeOptions = "cf",
    ) -> str:
        allowed_chars = set(f"._{string.ascii_letters}{string.digits}")

        ctd_one = "ctd.nc"
        ctd_many = "ctd.nc"
        bottle = "bottle.nc"

        if ftype == "exchange":
            ctd_one = "ct1.csv"
            ctd_many = "ct1.zip"
            bottle = "hy1.csv"

        if ftype == "coards":
            # internal zip filenames are done by the legacy writer
            ctd_one = "nc_ctd.zip"
            ctd_many = "nc_ctd.zip"
            bottle = "nc_hyd.zip"

        if ftype == "woce":
            # internal zip filenames are done by the legacy writer
            ctd_one = "ct.txt"
            ctd_many = "ct.zip"
            bottle = "hy.txt"

        if profile_type == FileType.BOTTLE:
            fname = f"{expocode}_{bottle}"
        elif profile_count > 1 or ftype in ("woce", "coards"):
            fname = f"{expocode}_{ctd_many}"
        else:
            fname = f"{expocode}_{station}_{cast:.0f}_{ctd_one}"

        for char in set(fname) - allowed_chars:
            fname = fname.replace(char, "_")

        return fname

    def gen_fname(self, ftype: FTypeOptions = "cf") -> str:
        """Generate a human friendly netCDF (or other output type) filename for this object."""
        expocode = np.atleast_1d(self._obj["expocode"])[0]
        station = np.atleast_1d(self._obj["station"])[0]
        cast = np.atleast_1d(self._obj["cast"])[0]

        profile_type = FileType(np.atleast_1d(self._obj["profile_type"])[0])
        profile_count = len(self._obj.get("N_PROF", []))

        return self._gen_fname(
            expocode, station, cast, profile_type, profile_count, ftype
        )

    def compact_profile(self):
        """Drop the trailing empty data from a profile.

        Because we use the incomplete multidimensional array representation of profiles
        there is often "wasted space" at the end of any profile that is not the longest one.
        This accessor drops that wasted space for xr.Dataset objects containing a single profile
        """
        if self._obj.sizes["N_PROF"] != 1:
            raise NotImplementedError(
                "Cannot compact Dataset with more than one profile"
            )
        return self._obj.isel(N_LEVELS=(self._obj.sample != "")[0])

    date_names = frozenset((WHPNames["DATE"], WHPNames["BTL_DATE"]))
    time_names = frozenset((WHPNames["TIME"], WHPNames["BTL_TIME"]))
    elapsed_time_names = frozenset((WHPNames["CTDETIME [SECONDS]"],))

    @property
    def file_type(self):
        # TODO profile_type is guaranteed to be present
        # TODO profile_type must have C or D as the value
        profile_type = self._obj.profile_type
        if not all_same(profile_type.values):
            raise NotImplementedError(
                "Unable to convert a mix of ctd and bottle (or unknown) dtypes"
            )

        if profile_type[0] == FileType.CTD.value:
            return FileType.CTD
        elif profile_type[0] == FileType.BOTTLE.value:
            return FileType.BOTTLE
        else:
            raise NotImplementedError("Unknown profile type encountered")

    @staticmethod
    def cchdo_c_format_precision(c_format: str) -> int | None:
        if not c_format.endswith("f"):
            return None

        f_format = re.compile(r"\.(\d+)f")
        if (match := f_format.search(c_format)) is not None:
            return int(match.group(1))
        return match

    def _make_params_units_line(
        self,
        params: dict[WHPName, xr.DataArray],
    ):
        plist = []
        ulist = []
        for param, dataarray in sorted(params.items()):
            if self.file_type == FileType.CTD and (
                param.scope != "sample" or param.nc_name == "sample"
            ):
                continue
            plist.append(param.ex_varname)
            unit = param.whp_unit
            if unit is None:
                unit = ""

            ulist.append(unit)

            if (flag := dataarray.attrs.get(FLAG_NAME)) is not None:
                plist.append(flag.attrs["whp_name"])
                ulist.append("")

            if (error := dataarray.attrs.get(ERROR_NAME)) is not None:
                plist.append(error.attrs["whp_name"])
                ulist.append(unit)

            if (url := dataarray.attrs.get(URL_NAME)) is not None:
                plist.append(url.attrs["whp_name"])
                ulist.append("")

        return ",".join(plist), ",".join(ulist)

    @staticmethod
    def _whpname_from_attrs(attrs) -> list[WHPName]:
        params: list[WHPName] = []
        param = attrs["whp_name"]
        unit = attrs.get("whp_unit")
        if isinstance(param, list):
            params.extend(WHPNames[to_odv((combined, unit))] for combined in param)
        else:
            try:
                error = WHPNames[to_odv((param, unit))]
                if error.error_col:
                    return []
            except KeyError:
                pass
            params.append(WHPNames[to_odv((param, unit))])
        return params

    def _make_ctd_headers(self, params) -> list[str]:
        headers = {}
        for param, da in params.items():
            if param.scope != "profile":
                continue

            date_or_time = None
            if param in self.date_names:
                date_or_time = "date"
                value = da.dt.strftime("%Y%m%d").to_numpy()[0]
            elif param in self.time_names:
                date_or_time = "time"
                value = da.dt.round("min").dt.strftime("%H%M").to_numpy()[0]
            else:
                try:
                    data = da.values[0].item()
                except AttributeError:
                    data = da.values[0]

                numeric_precision_override = self.cchdo_c_format_precision(
                    da.attrs.get("C_format", "")
                )
                value = param.strfex(
                    data,
                    date_or_time=date_or_time,
                    numeric_precision_override=numeric_precision_override,
                )
            headers[param.whp_name] = value.strip()
        return [
            f"NUMBER_HEADERS = {len(headers) + 1}",
            *[f"{key} = {value}" for key, value in headers.items()],
        ]

    def _make_data_block(self, params: dict[WHPName, xr.DataArray]) -> list[list[str]]:
        # TODO N_PROF is guaranteed
        valid_levels = params[WHPNames["SAMPNO"]] != ""
        data_block: list[list[str]] = []
        for param, da in sorted(params.items()):
            if self.file_type == FileType.CTD and (
                param.scope != "sample" or param.nc_name == "sample"
            ):
                continue
            date_or_time: Literal["date", "time"] | None = None
            # TODO, deal with missing time in BTL_DATE
            if param in self.date_names:
                date_or_time = "date"
                mask = da[valid_levels].isnull()
                values = da[valid_levels].dt.strftime("%Y%m%d").to_numpy()
                values[mask] = "-999"
                values = values.tolist()
            elif param in self.time_names:
                date_or_time = "time"
                mask = da[valid_levels].isnull()
                values = da[valid_levels].dt.round("min").dt.strftime("%H%M").to_numpy()
                values[mask] = "-999"
                values = values.tolist()
            elif param in self.elapsed_time_names and da.dtype.char == "m":
                nat_mask = np.isnat(da.values[valid_levels])
                scale_factor = np.array(1, dtype=da.dtype) / np.array(
                    1, dtype="timedelta64[s]"
                )
                values = da.values[valid_levels].astype("float64") * scale_factor
                values[nat_mask] = np.nan
                values = values.tolist()
            else:
                if da.dtype.char == "m":
                    nat_mask = np.isnat(da)
                    data_t = da.values.astype("timedelta64[s]").astype("float64")
                    data_t[nat_mask] = np.nan
                    data = np.nditer(data_t)
                else:
                    data = np.nditer(da[valid_levels], flags=["refs_ok"])
                numeric_precision_override = self.cchdo_c_format_precision(
                    da.attrs.get("C_format", "")
                )
                values = [
                    param.strfex(
                        v,
                        date_or_time=date_or_time,
                        numeric_precision_override=numeric_precision_override,
                    )
                    for v in data
                ]

            data_block.append(values)

            if (flags := da.attrs.get(FLAG_NAME)) is not None:
                flag_param = param.as_flag()
                data = np.nditer(flags[valid_levels])
                flag = [flag_param.strfex(v) for v in data]
                data_block.append(flag)

            if (errors := da.attrs.get(ERROR_NAME)) is not None:
                data = np.nditer(errors[valid_levels])
                numeric_precision_override = self.cchdo_c_format_precision(
                    da.attrs.get("C_format", "")
                )
                error = [
                    param.strfex(
                        v,
                        date_or_time=date_or_time,
                        numeric_precision_override=numeric_precision_override,
                    )
                    for v in data
                ]
                data_block.append(error)

            if (urls := da.attrs.get(URL_NAME)) is not None:
                url_param = param.as_url()
                urls = urls.broadcast_like(da)
                if flags is not None:  # from above
                    urls = urls.copy()
                    mask = flags.isnull()
                    urls[mask] = ""
                data = [
                    url_param.strfex(value=d)
                    for d in np.nditer(urls[valid_levels], flags=["refs_ok"])
                ]
                data_block.append(data)

        return data_block

    def _get_comments(self) -> list[str]:
        if len(comments := self._obj.attrs.get("comments", "")) > 0:
            return [f"#{comment_line}" for comment_line in comments.splitlines()]
        return []

    def to_whp_columns(self, compact=False) -> dict[WHPName, xr.DataArray]:
        # collect all the Exchange variables
        # TODO, all things that appear in an exchange file, must have WHP name
        ds = flatten_cdom_coordinate(self._obj)

        ds = ds.reset_coords(
            [
                "expocode",
                "station",
                "cast",
                "sample",
                "time",
                "latitude",
                "longitude",
                "pressure",
            ]
        )

        ds = ds.stack(ex=("N_PROF", "N_LEVELS"))
        if compact:
            ds = ds.isel(ex=(ds.sample != ""))

        exchange_vars = ds.filter_by_attrs(whp_name=lambda name: name is not None)
        params: dict[WHPName, xr.DataArray] = {}
        for var in exchange_vars.values():
            whp_params = self._whpname_from_attrs(var.attrs)
            for param in whp_params:
                params[param] = var

            ancillary_vars_attr = var.attrs.get("ancillary_variables")
            if ancillary_vars_attr is None:
                continue

            # CF says these need to be space seperated
            ancillary_vars = ancillary_vars_attr.split(" ")
            for ancillary_var in ancillary_vars:
                ancillary = ds[ancillary_var]

                standard_name = ancillary.attrs.get("standard_name")
                cchdo_role = ancillary.attrs.get("cchdo_role")
                if (
                    standard_name is None
                    and ancillary.attrs.get("whp_name") is None
                    and cchdo_role is None
                ):
                    # TODO maybe raise...
                    continue

                # currently there are three types of ancillary: flags, errors, and analytical temps (e.g. for pH)
                if standard_name == "temperature_of_analysis_of_sea_water":
                    # this needs to get treated like a param
                    for param in self._whpname_from_attrs(ancillary.attrs):
                        params[param] = ancillary

                elif standard_name == "status_flag":
                    for param in whp_params:
                        ancillary.attrs["whp_name"] = param.as_flag().ex_varname
                        params[param].attrs[FLAG_NAME] = ancillary

                elif cchdo_role == "data_url":
                    for param in whp_params:
                        ancillary.attrs["whp_name"] = param.as_url().ex_varname
                        params[param].attrs[URL_NAME] = ancillary

                # TODO find a way to test this
                try:
                    error_param = WHPNames[
                        to_odv(
                            (
                                ancillary.attrs.get("whp_name", ""),
                                ancillary.attrs.get("whp_unit"),
                            )
                        )
                    ]
                    if error_param.error_col:
                        ancillary.attrs["whp_name"] = error_param.as_error().ex_varname
                        for param in whp_params:
                            params[param].attrs[ERROR_NAME] = ancillary
                except KeyError:
                    pass

        return params

    def to_exchange(self, path=None):
        """Convert a CCHDO CF netCDF dataset to exchange."""
        # all of the todo comments are for documenting/writing validators
        output_files = {}
        if self.file_type == FileType.CTD:
            for _, ds1 in self._obj.groupby("N_PROF", squeeze=False):
                fname = ds1.cchdo.gen_fname(ftype="exchange")

                output = []
                output.append(f"CTD,{datetime.now(UTC):%Y%m%d}CCHHYDRO")
                output.extend(self._get_comments())

                params = ds1.cchdo.to_whp_columns()
                output.extend(self._make_ctd_headers(params))
                output.extend(self._make_params_units_line(params))

                data_block = self._make_data_block(params)
                output.extend(
                    ",".join(str(cell) for cell in row)
                    for row in zip(*data_block, strict=True)
                )

                output.append("END_DATA\n")
                output_files[fname] = "\n".join(output).encode("utf8")

        if self.file_type == FileType.BOTTLE:
            fname = self._obj.cchdo.gen_fname(ftype="exchange")

            output = []
            output.append(f"BOTTLE,{datetime.now(UTC):%Y%m%d}CCHHYDRO")
            output.extend(self._get_comments())
            params = self._obj.cchdo.to_whp_columns()

            # add the params and units line
            output.extend(self._make_params_units_line(params))

            data_block = self._make_data_block(params)

            for row in zip(*data_block, strict=True):
                output.append(",".join(str(cell) for cell in row))

            output.append("END_DATA\n")
            output_files[fname] = "\n".join(output).encode("utf8")

        if len(output_files) == 1:
            return write_or_return(next(iter(output_files.values())), path)
        output_zip = BytesIO()
        with ZipFile(output_zip, "w", compression=ZIP_DEFLATED) as zipfile:
            for fname, data in output_files.items():
                zipfile.writestr(fname, data)

        output_zip.seek(0)
        return write_or_return(output_zip.read(), path)

    # Until I figure out how to use the pandas machinery (or the explict index project of xarray pays off)
    # I will use a "custom" indexer here to index into the variables
    # This will rely on the N_PROF and N_LEVELS (with extra at some point)
    # * N_PROF will be indexed with (expocode, station, cast)
    # * N_LEVELS will be subindexd with (sample)
    def merge_fq(self, fq: list[dict[str, str | float]], *, check_flags=True):
        # TODOs...
        # * (default True) restrict to open "slots" of non flag 9s
        # * Update history attribute...
        now = datetime.now(UTC)
        new_obj = self._obj.copy(deep=True)
        idxer = WHPIndxer(new_obj)

        normalized_fq = idxer.convert_fq(fq)
        input_precisions = fq_get_precisions(normalized_fq)
        # invert keys and indexes?
        inverted: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))  # ty:ignore[missing-type-argument]
        for fq_json in normalized_fq:
            coords = {}
            for coord in cast(KeysView[str], new_obj.sizes.keys()):
                if coord in fq_json:
                    coords[coord] = new_obj[coord].dtype.type(fq_json[coord])
            for param, value in fq_json.items():
                if param in coords:
                    continue
                for coord, coord_value in coords.items():
                    inverted[param][coord].append(coord_value)

                inverted[param]["__values"].append(value)

        for param, values in inverted.items():
            if param in new_obj:
                col_ref = new_obj[param]
                whpname: WHPName | None = col_ref.cchdo.whpname
            else:
                whpname = WHPNames[param]
                if whpname.error_col:
                    col_ref = new_obj[whpname.as_error().nc_varname]
                elif whpname.flag_col:
                    col_ref = new_obj[whpname.as_flag().nc_varname]
                else:
                    col_ref = new_obj[whpname.nc_varname]

            __values = values.pop("__values")
            loc_key = xr.Dataset(
                {
                    key: xr.DataArray(value, dims=["merge"])
                    for key, value in values.items()
                }
            )
            col_ref.loc[loc_key] = __values

            col_ref.attrs["date_modified"] = now.isoformat(timespec="seconds")

            if param in input_precisions and (
                "C_format" in col_ref.attrs
                or (
                    whpname is not None
                    and whpname.dtype == "decimal"
                    and not whpname.flag_col
                )
            ):
                new_c_format = f"%.{input_precisions[param]}f"
                new_c_format_source = "input_file"
                if (
                    col_ref.attrs.get("C_format") != new_c_format
                    or col_ref.attrs.get("C_format_source") != new_c_format_source
                ):
                    col_ref.attrs["C_format"] = new_c_format
                    col_ref.attrs["C_format_source"] = new_c_format_source
                    col_ref.attrs["date_metadata_modified"] = now.isoformat(
                        timespec="seconds"
                    )
        if check_flags:
            _check_flags(new_obj)
        return new_obj
