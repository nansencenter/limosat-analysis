"""Reader for the public LiMOSAT trajectory releases: NetCDF4 files (CF trajectory, contiguous ragged array).

Two releases share the layout: the ORB release (schema 2.x, one file per processing period, with ``is_primary``) and the
EfficientLoFTR release (schema 1.x, one file per window, with ``source_point_index``). The reader takes what a file contains from the
file itself, so each release is read with the same methods.

One file holds one processing period or window. ``trajectory`` and ``obs`` are the two dimensions: ``rowsize`` gives the number
of observations of each trajectory, trajectories are stored in order of their start time (``time_start``) and the
observations of a trajectory in ``point_index`` order. A time window therefore reads as a few contiguous runs and one
trajectory as a single slice. Every column is its own variable, so only the requested columns are read and decompressed.

The reader needs ``netCDF4``. All metadata (schema version, flag names, primary window, descriptions) comes from the file.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from .columns import (CORE_COLUMNS, CORE_DISPLACEMENT_COLUMNS, DISPLACEMENT_COLUMNS, OBSERVATION_COLUMNS, SUPPORTED_MAJOR_VERSIONS,
                      bounds as _bounds, limit as _limit, resolve_columns)

import netCDF4

_SCENE = "scene_index"


def is_point_file(path) -> bool:
    """True if ``path`` is a NetCDF4 file written in the public LiMOSAT format."""
    path = Path(path).expanduser()
    if path.suffix != ".nc" or not path.is_file():
        return False
    try:
        with netCDF4.Dataset(path) as d:
            return "schema_version" in d.ncattrs() and getattr(d, "featureType", "") == "trajectory"
    except OSError:
        return False


class LimosatTrajectories:
    """A public LiMOSAT trajectory file (NetCDF4): the trajectories of one processing period or window."""

    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self.kind = "netcdf_ragged"
        self._index = None
        self._scene_names = None
        # The file is opened for each read and closed again: no handle is kept, so objects need no clean-up.
        with self._dataset() as d:
            attrs = set(d.ncattrs())
            if "schema_version" not in attrs or getattr(d, "featureType", "") != "trajectory":
                raise ValueError("Not a LiMOSAT trajectory file: no schema_version / featureType trajectory attributes")
            if int(d.schema_version.split(".")[0]) not in SUPPORTED_MAJOR_VERSIONS:
                supported = ", ".join(f"{v}.x" for v in SUPPORTED_MAJOR_VERSIONS)
                raise ValueError(f"Unsupported LiMOSAT schema {d.schema_version}; this reader supports {supported}")
            # the observation variables of this file (scene_index is read as ``scene``), in the order of OBSERVATION_COLUMNS
            names = ["scene" if name == _SCENE else name for name, v in d.variables.items() if v.dimensions == ("obs",)]
            self._obs = tuple(sorted(names, key=lambda n: OBSERVATION_COLUMNS.index(n) if n in OBSERVATION_COLUMNS else len(names) + 99))
            core = [name for column in CORE_COLUMNS for name in
                    ((column, "source_point_index") if column == "point_index" else (column,))]
            self._core = tuple(name for name in core if name == "trajectory_id" or name in self._obs)
            flags = d["quality_flags"]
            masks = [int(m) for m in np.atleast_1d(flags.flag_masks)]
            names = flags.flag_meanings.split()
            self.metadata = {
                "schema_version": d.schema_version,
                "product": getattr(d, "product", None),
                "release_id": getattr(d, "release_id", None),
                "period": getattr(d, "period", None),
                "crs": getattr(d["crs"], "epsg_code", None) if "crs" in d.variables else None,
                "flag_bits": {name: int(np.log2(mask)) for name, mask in zip(names, masks)},
                "primary_window": ({"start": d.primary_window_start, "stop_exclusive": d.primary_window_stop_exclusive}
                                   if "primary_window_start" in attrs else None),
                "primary_policy": getattr(d, "primary_rule", None),
                # EfficientLoFTR files: the displacements that end in [start, end) ("none" is open); rows before start are carried in
                "window": {"start": d.window_start, "end": d.window_end} if "window_start" in attrs else None,
                "carried_in_observations": int(d.carried_in_observations) if "carried_in_observations" in attrs else None,
                "rows": int(d.dimensions["obs"].size),
                "trajectories": int(d.dimensions["trajectory"].size),
            }
            self._gap = (d["time"].chunking() or [65_536])[0]

    @contextmanager
    def _dataset(self):
        d = netCDF4.Dataset(self.path)
        d.set_auto_maskandscale(False)
        d.set_auto_chartostring(False)
        try:
            yield d
        finally:
            d.close()

    def __repr__(self):
        return (f"LimosatTrajectories({self.path.name!r}, period={self.metadata['period']!r}, rows={self.metadata['rows']:,}, "
                f"trajectories={self.metadata['trajectories']:,})")

    def close(self):
        """Nothing to close: the file is opened only while a read runs. Kept so that ``with open_limosat(...)`` works."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    # ----------------------------------------------------------------------------------------- helpers

    def describe(self) -> pd.DataFrame:
        """Variable name, type, unit and description, as recorded in the file."""
        rows = []
        with self._dataset() as d:
            for name in ("trajectory_id", *self._obs):
                variable = d[_SCENE if name == "scene" else name]
                is_text = name == "trajectory_id" and variable.dtype.kind == "S"
                rows.append({"column": name, "type": "str" if is_text else str(variable.dtype), "unit": getattr(variable, "units", ""),
                             "description": getattr(d["scene_name"] if name == "scene" else variable, "long_name", "")})
        return pd.DataFrame(rows)

    def _traj(self):
        if self._index is None:
            with self._dataset() as d:
                rowsize = d["rowsize"][:].astype(np.int64)
                ids = d["trajectory_id"][:]
                if ids.dtype.kind == "S":       # a character array (EfficientLoFTR files): one string per trajectory
                    ids = np.asarray(netCDF4.chartostring(ids, encoding="ascii"))
                self._index = dict(ids=ids, rowsize=rowsize, tstart=d["time_start"][:], tend=d["time_end"][:],
                                   offset=np.r_[0, np.cumsum(rowsize)])
        return self._index

    def _names(self):
        if self._scene_names is None:
            with self._dataset() as d:
                self._scene_names = np.array(netCDF4.chartostring(d["scene_name"][:], encoding="ascii").tolist(), dtype=object)
        return self._scene_names

    def _runs(self, selected):
        """Contiguous (first trajectory, last trajectory + 1) groups of the selected trajectory indices, merging small gaps."""
        sel = np.asarray(selected, dtype=np.int64)
        if len(sel) == 0:
            return []
        offset = self._traj()["offset"]
        breaks = np.flatnonzero(offset[sel[1:]] - offset[sel[:-1] + 1] > self._gap)
        firsts = np.r_[sel[0], sel[breaks + 1]]
        lasts = np.r_[sel[breaks], sel[-1]] + 1
        return list(zip(firsts.tolist(), lasts.tolist()))

    def _read(self, selected, names, raw=False, with_ids=True):
        """All observations of the trajectories ``selected`` (sorted indices), as a frame with ``trajectory_id`` and ``names``
        (``raw=True``: a dict of the stored values, undecoded; ``with_ids=False``: without ``trajectory_id``, which is a string per
        row in some files and the largest array of a read that only needs times and indices)."""
        t = self._traj()
        selected = np.asarray(selected, dtype=np.int64)
        names = [n for n in dict.fromkeys(names) if n != "trajectory_id"]
        parts = {n: [] for n in names}
        ids = []
        wanted = np.zeros(len(t["ids"]), dtype=bool)
        wanted[selected] = True
        with self._dataset() as d:
            for a, b in self._runs(selected):
                lo, hi = t["offset"][a], t["offset"][b]
                keep = np.repeat(wanted[a:b], t["rowsize"][a:b])
                everything = bool(keep.all())
                if with_ids:
                    ids.append(np.repeat(t["ids"][a:b], t["rowsize"][a:b])[keep])
                for n in names:
                    values = d[_SCENE if n == "scene" else n][lo:hi]
                    parts[n].append(values if everything else values[keep])
            out = {"trajectory_id": np.concatenate(ids) if ids else t["ids"][:0]} if with_ids else {}
            for n in names:
                out[n] = np.concatenate(parts[n]) if parts[n] else np.empty(0, dtype=d[_SCENE if n == "scene" else n].dtype)
        return out if raw else self._decode(out)

    # Rows read at a time when displacements are looked up: memory depends on this, not on how many trajectories overlap a window.
    _chunk_rows = 4_000_000

    def _chunks(self, selected):
        """``selected`` (sorted trajectory indices) in pieces of about ``_chunk_rows`` observations (at least one trajectory)."""
        cumulative = np.cumsum(self._traj()["rowsize"][selected])
        first = 0
        while first < len(selected):
            done = int(cumulative[first - 1]) if first else 0
            stop = max(int(np.searchsorted(cumulative, done + self._chunk_rows, side="right")), first + 1)
            yield selected[first:stop]
            first = stop

    def _displacement_rows(self, selected, start, stop):
        """File rows where the displacements that start in [start, stop) end and where they start, and their start times (seconds).

        Only the time and the source of each observation of the candidate trajectories are read, a chunk of trajectories at a time."""
        t = self._traj()
        names = ["time", "point_index", *(["source_point_index"] if "source_point_index" in self._obs else [])]
        ends, starts, seconds = [], [], []
        for chunk in self._chunks(selected):
            light = self._read(chunk, names, raw=True, with_ids=False)
            sizes = t["rowsize"][chunk]
            begin = np.cumsum(sizes) - sizes                                        # where each trajectory starts in ``light``
            file_row = np.repeat(t["offset"][chunk] - begin, sizes) + np.arange(int(sizes.sum()))
            if "source_point_index" in light:
                source = light["source_point_index"].astype(np.int64)
            else:
                source = light["point_index"].astype(np.int64) - 1                  # starts at the previous observation
            has_source = source >= 0
            end_at = np.flatnonzero(has_source)
            start_at = (np.repeat(begin, sizes) + source)[has_source]            # source is the point_index of the starting row
            start_seconds = light["time"][start_at]
            wanted = np.ones(len(end_at), dtype=bool)
            if start is not None:
                wanted &= start_seconds >= start.timestamp()
            if stop is not None:
                wanted &= start_seconds < stop.timestamp()
            ends.append(file_row[end_at[wanted]])
            starts.append(file_row[start_at[wanted]])
            seconds.append(start_seconds[wanted])
        join = lambda parts, dtype: np.concatenate(parts) if parts else np.empty(0, dtype=dtype)
        return join(ends, np.int64), join(starts, np.int64), join(seconds, np.float64)

    def _read_rows(self, selected, names, start=None, stop=None, primary_only=False) -> dict:
        """Observations of the candidate trajectories ``selected`` that fall in [start, stop), as raw arrays plus ``trajectory_id``.

        ``time`` (and ``is_primary``) are read first for the whole candidate runs; the other variables are then read only for
        the runs of rows that are wanted, so a window that covers a small part of long trajectories decompresses little.
        """
        t = self._traj()
        selected = np.asarray(selected, dtype=np.int64)
        names = [n for n in dict.fromkeys(names) if n != "trajectory_id"]
        wanted = np.zeros(len(t["ids"]), dtype=bool)
        wanted[selected] = True
        parts = []
        with self._dataset() as d:
            for a, b in self._runs(selected):
                lo, hi = t["offset"][a], t["offset"][b]
                keep = np.repeat(wanted[a:b], t["rowsize"][a:b])
                if start is not None or stop is not None:
                    tt = d["time"][lo:hi]
                    if start is not None:
                        keep &= tt >= start.timestamp()
                    if stop is not None:
                        keep &= tt < stop.timestamp()
                if primary_only:
                    keep &= d["is_primary"][lo:hi] == 1
                parts.append(lo + np.flatnonzero(keep))
            rows = np.concatenate(parts) if parts else np.array([], dtype=np.int64)
        raw = self._take(rows, names)
        raw["trajectory_id"] = t["ids"][np.searchsorted(t["offset"], rows, side="right") - 1]
        return raw

    def _take(self, rows, names) -> dict:
        """The stored values of ``names`` at the observation ``rows`` (file rows in any order, repeats allowed), as raw arrays in
        the order of ``rows``.

        Each distinct row is read once, and rows that lie close together are read as one run, so only the stretches that are
        wanted are decompressed."""
        names = [n for n in dict.fromkeys(names) if n != "trajectory_id"]
        out = {n: [] for n in names}
        rows = np.asarray(rows, dtype=np.int64)
        distinct, inverse = np.unique(rows, return_inverse=True)
        repeated = len(distinct) != len(rows) or bool(np.any(distinct != rows))      # not already sorted and distinct
        with self._dataset() as d:
            if len(distinct):
                breaks = np.flatnonzero(np.diff(distinct) > self._gap)
                first = np.r_[0, breaks + 1]
                last = np.r_[breaks + 1, len(distinct)]
                for i, j in zip(first.tolist(), last.tolist()):
                    lo, hi = int(distinct[i]), int(distinct[j - 1]) + 1
                    contiguous = hi - lo == j - i                                      # distinct rows: no gaps inside
                    local = None if contiguous else distinct[i:j] - lo
                    for n in names:
                        values = d[_SCENE if n == "scene" else n][lo:hi]
                        out[n].append(values if contiguous else values[local])
            result = {n: (np.concatenate(v) if v else np.empty(0, dtype=d[_SCENE if n == "scene" else n].dtype)) for n, v in out.items()}
        return {n: v[inverse] for n, v in result.items()} if repeated else result

    def _decode(self, raw) -> pd.DataFrame:
        frame = {}
        for name, values in raw.items():
            if name == "time":
                frame[name] = pd.to_datetime(np.rint(values * 1e3).astype("int64"), unit="ms", utc=True).astype("datetime64[ns, UTC]")
            elif name == "scene":
                frame[name] = pd.Categorical.from_codes(values, categories=self._names())
            elif name == "interpolated":
                frame[name] = pd.array(np.where(values < 0, 0, values).astype(bool), dtype="boolean")
                frame[name][values < 0] = pd.NA
            elif name == "quality_flags":
                frame[name] = pd.array(np.where(values == 255, 0, values), dtype="UInt8")
                frame[name][values == 255] = pd.NA
            elif name == "source_point_index":
                frame[name] = pd.array(np.where(values < 0, 0, values), dtype="Int32")
                frame[name][values < 0] = pd.NA
            elif name == "is_primary":
                frame[name] = pd.array(values.astype(bool), dtype="boolean")
            else:
                frame[name] = values
        return pd.DataFrame(frame)

    def _candidates(self, start, stop):
        """Indices of trajectories that overlap [start, stop) in time (all of them without bounds)."""
        t = self._traj()
        keep = np.ones(len(t["ids"]), dtype=bool)
        if start is not None:
            keep &= t["tend"] >= start.timestamp()
        if stop is not None:
            keep &= t["tstart"] < stop.timestamp()
        return np.flatnonzero(keep)

    def _index_of(self, trajectory_ids):
        t = self._traj()
        wanted = np.atleast_1d(trajectory_ids)
        if t["ids"].dtype.kind in "US":
            if not all(isinstance(value, str) for value in wanted):
                raise TypeError("The trajectory ids of this file are strings, e.g. '0000f6d0b7357b585831'")
            wanted = wanted.astype(str)
        else:
            wanted = wanted.astype(np.int64)
        return np.flatnonzero(np.isin(t["ids"], wanted))

    def _need_primary(self, primary_only):
        if primary_only and "is_primary" not in self._obs:
            raise ValueError("This file has no is_primary column: every displacement is published in one file only, and a window "
                             "file carries in the observations its displacements start at (see metadata['window']). When stacking "
                             "files keep one row per (trajectory_id, time), the one with a displacement.")

    def _attrs(self, frame):
        frame.attrs.update(self.metadata)
        return frame

    # ----------------------------------------------------------------------------------------- readers

    def read_points(self, *, start=None, stop=None, trajectory_ids=None, columns=None, primary_only=False,
                    max_rows=None) -> pd.DataFrame:
        """Observations with ``start <= time < stop`` (UTC; naive dates are UTC), sorted by time (ties keep the file order: trajectory start time, then ``point_index``).

        ``columns`` is None for the core columns (``CORE_COLUMNS``), ``"all"`` for every variable, or a list of names.
        ``primary_only`` keeps rows in the period's own window. ``trajectory_ids`` are unique within this period only.
        """
        start, stop = _bounds(start, stop)
        _limit(max_rows)
        self._need_primary(primary_only)
        columns = resolve_columns(columns, ("trajectory_id", *self._obs), self._core)
        selected = self._candidates(start, stop)
        if trajectory_ids is not None:
            selected = np.intersect1d(selected, self._index_of(trajectory_ids))
        raw = self._read_rows(selected, [*columns, "time"], start, stop, primary_only)
        order = np.argsort(raw["time"], kind="stable")  # ties keep the file order: trajectory start time, then point_index
        if max_rows is not None:
            order = order[:max_rows]
        frame = self._decode({name: values[order] for name, values in raw.items()})
        return self._attrs(frame[columns].reset_index(drop=True))

    def read_trajectories(self, *, start=None, stop=None, xlim=None, ylim=None, trajectory_ids=None, columns=None,
                          max_rows=None) -> pd.DataFrame:
        """Complete trajectories: every observation of each trajectory that has an observation in the window.

        ``start``/``stop`` select by observation time and ``xlim``/``ylim`` (EPSG:3413 metres) by position; an
        observation inside both makes the whole trajectory part of the result. The result is ordered by trajectory
        start time and ``point_index``, so ``groupby('trajectory_id')`` yields one track at a time. Give
        ``trajectory_ids`` alone to read specific trajectories.
        """
        start, stop = _bounds(start, stop)
        _limit(max_rows)
        columns = resolve_columns(columns, ("trajectory_id", *self._obs), self._core)
        if start is not None or stop is not None or xlim is not None or ylim is not None:
            selected = self._candidates(start, stop)
            if trajectory_ids is not None:
                selected = np.intersect1d(selected, self._index_of(trajectory_ids))
            probe = self._decode(self._read_rows(selected, ["time", "x_m", "y_m"], start, stop))
            hit = np.ones(len(probe), dtype=bool)
            if xlim is not None:
                hit &= ((probe["x_m"] >= xlim[0]) & (probe["x_m"] <= xlim[1])).to_numpy()
            if ylim is not None:
                hit &= ((probe["y_m"] >= ylim[0]) & (probe["y_m"] <= ylim[1])).to_numpy()
            selected = self._index_of(np.unique(probe["trajectory_id"].to_numpy()[hit]))
        elif trajectory_ids is not None:
            selected = self._index_of(trajectory_ids)
        else:
            raise ValueError("Give start/stop, xlim/ylim or trajectory_ids; to read everything use read_points()")
        frame = self._read(selected, [*columns, "point_index"])
        frame = frame[columns]
        return self._attrs(frame.iloc[:max_rows] if max_rows is not None else frame)

    def read_displacements(self, *, start=None, stop=None, trajectory_ids=None, columns=None, primary_only=False,
                           exclude_flags=(), max_rows=None) -> pd.DataFrame:
        """One row per displacement. A displacement starts at the previous observation of its trajectory, or, in files that have
        ``source_point_index`` (EfficientLoFTR), at the observation that number gives (a trajectory is a tree, so that may be an
        earlier one).

        ``start <= start_time < stop`` selects by the time the displacement starts, which is also what ``is_primary`` is
        defined on. Columns: ``trajectory_id``, ``point_index`` (of the end observation), ``start_time``, ``end_time``,
        ``elapsed_seconds``, ``x0_m``, ``y0_m``, ``x1_m``, ``y1_m``, the displacement columns, ``start_scene``/``end_scene``,
        ``is_primary``, ``lon``/``lat`` of the end observation. ``columns`` is None for ``CORE_DISPLACEMENT_COLUMNS``,
        ``"all"`` or a list of names. ``exclude_flags`` names flags (see ``metadata['flag_bits']``) whose displacements
        are dropped.
        """
        start, stop = _bounds(start, stop)
        _limit(max_rows)
        self._need_primary(primary_only)
        if isinstance(exclude_flags, str):
            exclude_flags = (exclude_flags,)
        bits = self.metadata["flag_bits"]
        unknown = set(exclude_flags) - set(bits)
        if unknown:
            raise ValueError(f"Unknown flags: {sorted(unknown)}; this file declares {sorted(bits)}")
        optional = ("source_point_index", *DISPLACEMENT_COLUMNS, "is_primary", "lon", "lat")
        has = lambda names: [name for name in names if name in self._obs]
        available = ("trajectory_id", "point_index", *has(["source_point_index"]), "start_time", "end_time", "elapsed_seconds",
                     "x0_m", "y0_m", "x1_m", "y1_m", *has(DISPLACEMENT_COLUMNS), "start_scene", "end_scene",
                     *has(["is_primary", "lon", "lat"]))
        columns = resolve_columns(columns, available, CORE_DISPLACEMENT_COLUMNS)
        end_names = ["time", "point_index", "x_m", "y_m", *(name for name in columns if name in optional)]
        if "end_scene" in columns:
            end_names.append("scene")
        if primary_only:
            end_names.append("is_primary")
        if exclude_flags:
            end_names.append("quality_flags")
        start_names = ["x_m", "y_m", *(["scene"] if "start_scene" in columns else [])]
        selected = self._candidates(start, stop)
        if trajectory_ids is not None:
            selected = np.intersect1d(selected, self._index_of(trajectory_ids))
        # The other variables are read only for the rows of the displacements that are wanted (a window may cover little of long
        # trajectories); which rows those are is found from the time and source of the candidate trajectories' observations.
        t = self._traj()
        end_rows, start_rows, start_seconds = self._displacement_rows(selected, start, stop)
        # one read of the ends and the starts together: a variable is decompressed once for both, and the sources repeat in a tree
        both = self._take(np.concatenate([end_rows, start_rows]), [*end_names, *start_names])
        raw_end = {name: values[:len(end_rows)] for name, values in both.items() if name in end_names}
        raw_end["trajectory_id"] = t["ids"][np.searchsorted(t["offset"], end_rows, side="right") - 1]
        raw_start = {name: values[len(end_rows):] for name, values in both.items() if name in start_names}
        raw_start["time"] = start_seconds
        end, before = self._decode(raw_end), self._decode(raw_start)
        frame = pd.DataFrame({"trajectory_id": end["trajectory_id"], "point_index": end["point_index"],
                              "start_time": before["time"], "end_time": end["time"],
                              "elapsed_seconds": (end["time"] - before["time"]).dt.total_seconds(),
                              "x0_m": before["x_m"], "y0_m": before["y_m"], "x1_m": end["x_m"], "y1_m": end["y_m"]})
        for name in ("source_point_index", *DISPLACEMENT_COLUMNS, "is_primary", "lon", "lat"):
            if name in end:
                frame[name] = end[name]
        if "scene" in before:
            frame["start_scene"] = before["scene"]
        if "scene" in end:
            frame["end_scene"] = end["scene"]
        keep = pd.Series(True, index=frame.index)
        if start is not None:
            keep &= frame["start_time"] >= start
        if stop is not None:
            keep &= frame["start_time"] < stop
        if primary_only:
            keep &= frame["is_primary"].fillna(False).astype(bool)
        if exclude_flags:
            mask = sum(1 << bits[name] for name in set(exclude_flags))
            keep &= (frame["quality_flags"].fillna(0).astype("int64") & mask) == 0
        frame = frame[keep].sort_values(["start_time", "trajectory_id", "point_index"], kind="stable")
        frame.attrs["excluded_flags"] = sorted(set(exclude_flags))
        if max_rows is not None:
            frame = frame.iloc[:max_rows]
        return self._attrs(frame[columns].reset_index(drop=True))

    def verify(self) -> bool:
        """Check this file's SHA-256 against ``manifest.json`` in the same folder (raises on mismatch)."""
        manifest_path = self.path.with_name("manifest.json")
        if not manifest_path.is_file():
            raise FileNotFoundError(f"No manifest.json beside {self.path.name}")
        entries = [e for e in json.loads(manifest_path.read_text())["files"] if e["file"] == self.path.name]
        if len(entries) != 1:
            raise ValueError(f"{self.path.name} is not listed once in {manifest_path.name}")
        digest = hashlib.sha256()
        with self.path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != entries[0]["sha256"]:
            raise ValueError(f"{self.path.name}: checksum differs from manifest.json")
        return True


def open_limosat(path) -> LimosatTrajectories:
    """Open one file of a public LiMOSAT trajectory release (``limosat_<period>.nc`` or ``limosat_eloftr_<period>.nc``).

    Reads return the core columns (``CORE_COLUMNS``) unless ``columns`` is a list of names or ``"all"``. The methods are
    ``read_points``, ``read_trajectories``, ``read_displacements``, ``describe`` and ``verify``.
    """
    path = Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_dir():
        raise ValueError("Open one period file, limosat_<period>.nc; files are not combined automatically")
    if not is_point_file(path):
        raise ValueError(
            f"{path.name} is not a LiMOSAT trajectory file (NetCDF4 with schema_version and featureType trajectory attributes). "
            "Raw tracking databases, the earlier benchmark Feather files, the internal QC v1 archive and the Parquet versions of "
            "the release are not read by this version; use limosat-analysis 0.2.0 for the Parquet release and commit 6d3694b for "
            "the older sources (pandas.read_feather reads the Feather files)."
        )
    return LimosatTrajectories(path)
