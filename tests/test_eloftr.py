"""The EfficientLoFTR release (schema 1.x): character-array ids, source_point_index, no is_primary, windowed files."""

import hashlib
import json
from datetime import datetime, timezone

import netCDF4
import numpy as np
import pandas as pd
import pytest

from limosat_analysis import open_limosat

FLAGS = {"EXCEEDS_CONFIGURED_SPEED": 0, "LOCAL_NEIGHBOUR_REVIEW": 1}
ID1, ID2 = "0" * 15 + "1" + "abcd", "0" * 15 + "2" + "abcd"
BASE = datetime(2020, 1, 1, tzinfo=timezone.utc).timestamp()


def scene(n):
    return f"S1A_EW_GRDM_1SDH_SCENE{n:02d}"


# id, point_index, source_point_index, hours after 2020-01-01, scene, x, y, dx, dy, quality_flags
ROWS = [
    # trajectory 1 is a tree: R -> a1 -> a2, and R -> b1 (b1 starts at the first observation, not at the previous row a2)
    (ID1, 0, -1, 0, 1, 0.0, 0.0, None, None, None),
    (ID1, 1, 0, 2, 2, 100.0, 0.0, 100.0, 0.0, 0),
    (ID1, 2, 1, 5, 3, 200.0, 50.0, 100.0, 50.0, 1),
    (ID1, 3, 0, 30, 4, 500.0, 60.0, 500.0, 60.0, 2),
    # trajectory 2 continues from before the window: its first row is carried in (no displacement, before window_start)
    (ID2, 0, -1, -5, 5, 10.0, 10.0, None, None, None),
    (ID2, 1, 0, 3, 6, 30.0, 10.0, 20.0, 0.0, 0),
]


def write_eloftr(path, rows=ROWS, version="1.0.0"):
    """The observations in the layout of the EfficientLoFTR release."""
    ids = list(dict.fromkeys(r[0] for r in rows))
    n, sizes = len(rows), [sum(1 for r in rows if r[0] == i) for i in ids]
    scenes = sorted({r[4] for r in rows})
    secs = [BASE + r[3] * 3600.0 for r in rows]
    col = lambda i, dtype="f8": np.array([np.nan if r[i] is None else r[i] for r in rows], dtype=dtype)
    d = netCDF4.Dataset(path, "w", format="NETCDF4")
    d.createDimension("trajectory", len(ids)); d.createDimension("obs", n); d.createDimension("scene", len(scenes))
    d.createDimension("id_strlen", len(ids[0]))
    d.Conventions = "CF-1.8, ACDD-1.3"; d.featureType = "trajectory"; d.schema_version = version; d.product = "LiMOSAT-EfficientLoFTR"
    d.release_id = "test-eloftr"; d.period = "202001_202001"; d.window_start = "2020-01-01T00:00:00Z"; d.window_end = "none"
    d.carried_in_observations = np.int64(1)
    v = d.createVariable("trajectory_id", "S1", ("trajectory", "id_strlen")); v.cf_role = "trajectory_id"; v._Encoding = "ascii"
    v[:] = netCDF4.stringtochar(np.array([i.encode() for i in ids], dtype=f"S{len(ids[0])}"))
    v = d.createVariable("rowsize", "i4", ("trajectory",)); v.sample_dimension = "obs"; v[:] = sizes
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    d.createVariable("time_start", "f8", ("trajectory",))[:] = [secs[i] for i in starts]
    d.createVariable("time_end", "f8", ("trajectory",))[:] = [secs[i + s - 1] for i, s in zip(starts, sizes)]
    v = d.createVariable("time", "f8", ("obs",), chunksizes=(n,)); v.units = "seconds since 1970-01-01 00:00:00"; v[:] = secs
    crs = d.createVariable("crs", "i4"); crs.epsg_code = "EPSG:3413"
    for name, i in (("x_m", 5), ("y_m", 6), ("lon", 5), ("lat", 6)):
        d.createVariable(name, "f8", ("obs",))[:] = col(i)
    d.createVariable("point_index", "i4", ("obs",))[:] = col(1, "i4")
    d.createVariable("source_point_index", "i4", ("obs",), fill_value=np.int32(-1))[:] = col(2, "i4")
    for name, i in (("dx_m", 7), ("dy_m", 8)):
        v = d.createVariable(name, "f8", ("obs",), fill_value=np.nan); v.units = "m"; v[:] = col(i)
    d.createVariable("speed_m_per_day", "f8", ("obs",), fill_value=np.nan)[:] = np.hypot(col(7), col(8))
    for name in ("selected_matches", "support_radius_m", "maximum_residual_m"):
        d.createVariable(name, "f4", ("obs",), fill_value=np.float32(np.nan))[:] = np.where(np.isnan(col(7)), np.nan, 12.0)
    v = d.createVariable("quality_flags", "u1", ("obs",), fill_value=np.uint8(255))
    v.flag_masks = np.array([1, 2], dtype=np.uint8); v.flag_meanings = " ".join(FLAGS)
    v[:] = [255 if r[9] is None else r[9] for r in rows]
    d.createVariable("scene_index", "i4", ("obs",))[:] = [scenes.index(r[4]) for r in rows]
    width = max(len(scene(i)) for i in scenes)
    d.createDimension("scene_strlen", width)
    v = d.createVariable("scene_name", "S1", ("scene", "scene_strlen")); v._Encoding = "ascii"
    v[:] = netCDF4.stringtochar(np.array([scene(i).encode() for i in scenes], dtype=f"S{width}"))
    d.close()


@pytest.fixture
def eloftr(tmp_path):
    p = tmp_path / "limosat_eloftr_202001_202001.nc"
    write_eloftr(p)
    return open_limosat(p)


def test_files_open_with_their_own_metadata(eloftr):
    assert eloftr.metadata["product"] == "LiMOSAT-EfficientLoFTR" and eloftr.metadata["schema_version"] == "1.0.0"
    assert eloftr.metadata["primary_window"] is None and eloftr.metadata["window"] == {"start": "2020-01-01T00:00:00Z", "end": "none"}
    assert eloftr.metadata["carried_in_observations"] == 1 and eloftr.metadata["flag_bits"] == FLAGS
    assert eloftr.metadata["rows"] == 6 and eloftr.metadata["trajectories"] == 2
    description = eloftr.describe().set_index("column")
    assert description.loc["trajectory_id", "type"] == "str" and "is_primary" not in description.index
    assert "source_point_index" in description.index


def test_reads_return_string_ids_and_the_columns_the_file_has(eloftr):
    frame = eloftr.read_points()
    assert tuple(frame) == ("trajectory_id", "point_index", "source_point_index", "time", "x_m", "y_m", "dx_m", "dy_m",
                            "speed_m_per_day")
    assert set(frame.trajectory_id) == {ID1, ID2} and str(frame["source_point_index"].dtype) == "Int32"
    assert frame["time"].is_monotonic_increasing and len(frame) == 6
    # rows without a displacement: the first observation and the carried-in one
    assert frame[frame.source_point_index.isna()][["trajectory_id", "point_index"]].values.tolist() == [[ID2, 0], [ID1, 0]]
    assert list(eloftr.read_points(columns="all"))[:5] == ["trajectory_id", "point_index", "source_point_index", "time", "scene"]
    assert len(eloftr.read_points(trajectory_ids=[ID2])) == 2
    assert len(eloftr.read_points(start="2020-01-01T03:00:00", stop="2020-01-02")) == 2   # d1 at 3 h and a2 at 5 h; b1 is at 30 h
    with pytest.raises(TypeError, match="strings"):
        eloftr.read_points(trajectory_ids=[1])
    tree = eloftr.read_trajectories(trajectory_ids=[ID1])
    assert tree.point_index.tolist() == [0, 1, 2, 3] and set(tree.trajectory_id) == {ID1}
    assert set(eloftr.read_trajectories(start="2020-01-02", stop="2020-01-03").trajectory_id) == {ID1}


def test_displacements_start_where_source_point_index_says(eloftr):
    frame = eloftr.read_displacements(columns="all")
    assert len(frame) == 4                                                        # the first and carried-in rows have none
    b1 = frame[(frame.trajectory_id == ID1) & (frame.point_index == 3)].iloc[0]
    assert (b1.x0_m, b1.y0_m, b1.source_point_index) == (0.0, 0.0, 0)             # starts at R, not at the previous row a2
    assert b1.start_time == pd.Timestamp("2020-01-01", tz="UTC") and b1.elapsed_seconds == 30 * 3600.0
    assert (b1.start_scene, b1.end_scene) == (scene(1), scene(4)) and (b1.x1_m - b1.x0_m, b1.y1_m - b1.y0_m) == (b1.dx_m, b1.dy_m)
    a2 = frame[(frame.trajectory_id == ID1) & (frame.point_index == 2)].iloc[0]
    assert (a2.x0_m, a2.y0_m) == (100.0, 0.0) and a2.quality_flags == 1
    carried = frame[frame.trajectory_id == ID2].iloc[0]                           # starts at the carried-in observation
    assert carried.start_time == pd.Timestamp("2019-12-31T19:00:00", tz="UTC") and (carried.x0_m, carried.y0_m) == (10.0, 10.0)
    assert "is_primary" not in eloftr.read_displacements() and "selected_matches" in frame
    window = eloftr.read_displacements(start="2020-01-01", stop="2020-01-01T03:00:00")
    assert window[["trajectory_id", "point_index"]].values.tolist() == [[ID1, 1], [ID1, 3], [ID1, 2]]   # start times 0 h, 0 h, 2 h
    assert len(eloftr.read_displacements(exclude_flags="LOCAL_NEIGHBOUR_REVIEW")) == 3
    with pytest.raises(ValueError, match="Unknown flags"):
        eloftr.read_displacements(exclude_flags=["FEW_NEIGHBOURS"])


def test_displacements_that_share_a_starting_observation_read_the_right_rows(tmp_path):
    # p and q both start at R (row 0) and u starts at q (row 2): the starting rows are [0, 0, 2], which a reader that takes a run of
    # rows for contiguous because its length matches the span would read as rows 0, 1, 2
    rows = [
        (ID1, 0, -1, 0, 1, 0.0, 0.0, None, None, None),
        (ID1, 1, 0, 1, 2, 10.0, 0.0, 10.0, 0.0, 0),
        (ID1, 2, 0, 2, 3, 20.0, 5.0, 20.0, 5.0, 0),
        (ID1, 3, 2, 3, 4, 30.0, 6.0, 10.0, 1.0, 0),
    ]
    path = tmp_path / "limosat_eloftr_tree.nc"
    write_eloftr(path, rows)
    frame = open_limosat(path).read_displacements(columns="all")
    assert frame[["point_index", "source_point_index"]].values.tolist() == [[1, 0], [2, 0], [3, 2]]
    assert frame[["x0_m", "y0_m"]].values.tolist() == [[0.0, 0.0], [0.0, 0.0], [20.0, 5.0]]
    assert frame["start_scene"].tolist() == [scene(1), scene(1), scene(3)]
    assert frame["elapsed_seconds"].tolist() == [3600.0, 7200.0, 3600.0]


@pytest.mark.parametrize("window", [(None, None), ("2020-01-02", "2020-01-04")])
def test_displacements_of_random_trees_are_the_same_for_every_chunk_size(tmp_path, window):
    # every row after the first starts at a random earlier row of its trajectory; the expectation comes from the input rows
    rng = np.random.default_rng(5)
    rows, expect = [], {}
    for k in range(1, 61):
        tid = f"{k:020x}"
        hours = np.sort(rng.uniform(0, 120, int(rng.integers(2, 12))))
        xs, ys = rng.normal(0, 1e4, len(hours)), rng.normal(0, 1e4, len(hours))
        for i in range(len(hours)):
            src = -1 if i == 0 else int(rng.integers(0, i))
            dx, dy = (None, None) if i == 0 else (xs[i] - xs[src], ys[i] - ys[src])
            rows.append((tid, i, src, float(hours[i]), 1 + i, float(xs[i]), float(ys[i]), dx, dy, None if i == 0 else int(rng.integers(0, 4))))
            if i:
                expect[(tid, i)] = (xs[src], ys[src], BASE + hours[src] * 3600.0, i, src)
    path = tmp_path / "limosat_eloftr_random.nc"
    write_eloftr(path, rows)
    data = open_limosat(path)
    lo, hi = window
    if lo is not None:
        low, high = pd.Timestamp(lo, tz="UTC").timestamp(), pd.Timestamp(hi, tz="UTC").timestamp()
        expect = {key: value for key, value in expect.items() if low <= value[2] < high}
    frames = []
    for chunk_rows in (1, 7, 40, 10**12):                                  # one trajectory per chunk, a few, many, all
        data._chunk_rows = chunk_rows
        frames.append(data.read_displacements(start=lo, stop=hi, columns="all"))
    assert len(expect) > 0
    for frame in frames:
        assert len(frame) == len(expect)
        for row in frame.itertuples():
            x0, y0, t0, index, src = expect[(row.trajectory_id, row.point_index)]
            assert (row.x0_m, row.y0_m, row.source_point_index) == (x0, y0, src)
            assert row.start_time.timestamp() == pytest.approx(t0)
    for frame in frames[1:]:
        pd.testing.assert_frame_equal(frames[0], frame)


def test_files_have_no_primary_window(eloftr):
    for read in (eloftr.read_points, eloftr.read_displacements):
        with pytest.raises(ValueError, match="no is_primary"):
            read(primary_only=True)


def test_files_verify_against_their_manifest(eloftr):
    manifest = eloftr.path.with_name("manifest.json")
    digest = hashlib.sha256(eloftr.path.read_bytes()).hexdigest()
    manifest.write_text(json.dumps({"files": [{"file": eloftr.path.name, "sha256": digest}]}))
    assert eloftr.verify() is True
