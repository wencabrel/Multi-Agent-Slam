"""Tests for core/pipeline/datasets (docs/design/dataset_loaders.md).

Fixtures are tiny files generated in tmp_path; the real datasets are never touched.
"""

import ast
from pathlib import Path

import numpy as np
import pytest
from rosbags.rosbag1 import Writer
from rosbags.typesys import Stores, get_typestore

from core.pipeline.datasets.ntu4dradlm import CHANNELS, NTU4DRadLMLoader
from core.pipeline.datasets.reference import read_gt_odom, read_ntu_gps
from core.pipeline.datasets.tj4dradset import COLUMNS, TJ4DRadSetLoader
from core.types import RadarFrame

TS = get_typestore(Stores.ROS1_NOETIC)
T = TS.types
PC = "sensor_msgs/msg/PointCloud"
FIX = "sensor_msgs/msg/NavSatFix"


# ----------------------------------------------------------------- NTU fixtures


def _cloud(stamp: float, n: int, seed: int, names=CHANNELS):
    rng = np.random.default_rng(seed)
    xyz = rng.uniform(-20, 20, (n, 3)).astype(np.float32)
    ch = rng.uniform(-5, 30, (len(names), n)).astype(np.float32)
    sec = int(stamp)
    msg = T["sensor_msgs/msg/PointCloud"](
        header=T["std_msgs/msg/Header"](
            seq=0,
            stamp=T["builtin_interfaces/msg/Time"](
                sec=sec, nanosec=int(round((stamp - sec) * 1e9))
            ),
            frame_id="base_link",
        ),
        points=[
            T["geometry_msgs/msg/Point32"](x=float(a), y=float(b), z=float(c)) for a, b, c in xyz
        ],
        channels=[
            T["sensor_msgs/msg/ChannelFloat32"](name=nm, values=ch[i]) for i, nm in enumerate(names)
        ],
    )
    return msg, xyz, ch


def _fix(stamp: float, lat: float, lon: float, status: int = 0):
    sec = int(stamp)
    return T[FIX](
        header=T["std_msgs/msg/Header"](
            seq=0,
            stamp=T["builtin_interfaces/msg/Time"](
                sec=sec, nanosec=int(round((stamp - sec) * 1e9))
            ),
            frame_id="gps",
        ),
        status=T["sensor_msgs/msg/NavSatStatus"](status=status, service=1),
        latitude=lat,
        longitude=lon,
        altitude=10.0,
        position_covariance=np.zeros(9),
        position_covariance_type=2,
    )


def _write_bag(path: Path, clouds=(), fixes=(), topic="/radar_enhanced_pcl"):
    with Writer(path) as w:
        if clouds:
            c = w.add_connection(topic, PC, typestore=TS)
            for msg in clouds:
                st = msg.header.stamp
                w.write(c, st.sec * 10**9 + st.nanosec, bytes(TS.serialize_ros1(msg, PC)))
        if fixes:
            g = w.add_connection("/ublox/fix", FIX, typestore=TS)
            for msg in fixes:
                st = msg.header.stamp
                w.write(g, st.sec * 10**9 + st.nanosec, bytes(TS.serialize_ros1(msg, FIX)))


@pytest.fixture
def ntu_root(tmp_path):
    """loop2 split over two bags: 3 frames + 2 frames, increasing stamps."""
    d = tmp_path / "ntu" / "loop2"
    d.mkdir(parents=True)
    a = [_cloud(100.0 + 0.1 * k, 7 + k, k) for k in range(3)]
    b = [_cloud(100.3 + 0.1 * k, 4, 10 + k) for k in range(2)]
    _write_bag(
        d / "loop2_0.bag",
        [m for m, _, _ in a],
        [_fix(100.0, 1.3, 103.6), _fix(100.2, 1.3001, 103.6, -1)],
    )
    _write_bag(d / "loop2_1.bag", [m for m, _, _ in b], [_fix(100.4, 1.3002, 103.6)])
    return tmp_path / "ntu", a + b


def test_ntu_shapes_values_and_extras(ntu_root):
    root, clouds = ntu_root
    frames = list(NTU4DRadLMLoader(root, "loop2"))
    assert len(frames) == 5
    for f, (_, xyz, ch) in zip(frames, clouds):
        assert isinstance(f, RadarFrame) and f.points.dtype == np.float32
        assert f.points.shape == (len(xyz), 5)
        np.testing.assert_array_equal(f.points[:, :3], xyz)
        np.testing.assert_array_equal(f.points[:, 3], ch[CHANNELS.index("Doppler")])
        np.testing.assert_array_equal(f.points[:, 4], ch[CHANNELS.index("Power")])
        for i, nm in enumerate(CHANNELS):
            np.testing.assert_array_equal(f.extras[nm], ch[i])
        assert f.dataset == "ntu4dradlm" and f.session == "loop2"
    assert [f.frame_id for f in frames] == [f"loop2/{i:06d}" for i in range(5)]
    assert frames[0].timestamp == pytest.approx(100.0) and frames[-1].timestamp == pytest.approx(
        100.4
    )


def test_ntu_len_matches_iteration(ntu_root):
    root, _ = ntu_root
    loader = NTU4DRadLMLoader(root, "loop2")
    assert len(loader) == sum(1 for _ in loader) == 5


def test_ntu_pairs_stride(ntu_root):
    root, _ = ntu_root
    pairs = list(NTU4DRadLMLoader(root, "loop2").pairs(stride=2))
    assert [(s.frame_id[-1], t.frame_id[-1]) for s, t in pairs] == [
        ("0", "2"),
        ("1", "3"),
        ("2", "4"),
    ]
    with pytest.raises(ValueError):
        list(NTU4DRadLMLoader(root, "loop2").pairs(stride=0))


def test_ntu_nonmonotone_across_bags_raises(tmp_path):
    d = tmp_path / "loop1"
    d.mkdir()
    _write_bag(d / "a.bag", [_cloud(200.0, 3, 0)[0], _cloud(200.1, 3, 1)[0]])
    _write_bag(d / "b.bag", [_cloud(150.0, 3, 2)[0]])  # earlier than bag a
    with pytest.raises(ValueError, match="not after previous"):
        list(NTU4DRadLMLoader(tmp_path, "loop1"))


def test_ntu_wrong_channels_raise(tmp_path):
    d = tmp_path / "cp"
    d.mkdir()
    _write_bag(
        d / "a.bag", [_cloud(1.0, 3, 0, names=("Doppler", "Range", "Power", "Beta", "Alpha"))[0]]
    )
    with pytest.raises(ValueError, match="channels"):
        list(NTU4DRadLMLoader(tmp_path, "cp"))


def test_ntu_missing_things_raise(tmp_path, ntu_root):
    root, _ = ntu_root
    with pytest.raises(FileNotFoundError, match="download ntu4dradlm first"):
        NTU4DRadLMLoader(tmp_path / "nope", "loop2")
    with pytest.raises(FileNotFoundError, match="download ntu4dradlm first"):
        NTU4DRadLMLoader(root, "loop3")
    with pytest.raises(ValueError, match="unknown NTU4DRadLM trajectory"):
        NTU4DRadLMLoader(root, "smoke_cp")
    with pytest.raises(FileNotFoundError, match="no /radar_pcl topic"):
        NTU4DRadLMLoader(root, "loop2", topic="/radar_pcl")


def test_ntu_gps_reader(ntu_root):
    root, _ = ntu_root
    g = read_ntu_gps(root / "loop2")
    np.testing.assert_allclose(g.t, [100.0, 100.2, 100.4])
    assert g.status.tolist() == [0, -1, 0]
    np.testing.assert_allclose(g.lat, [1.3, 1.3001, 1.3002])


def test_ntu_gps_absent_raises(tmp_path):
    d = tmp_path / "garden"
    d.mkdir()
    _write_bag(d / "a.bag", [_cloud(1.0, 3, 0)[0]])
    with pytest.raises(FileNotFoundError, match="no GPS"):
        read_ntu_gps(d)


# ----------------------------------------------------------------- gt_odom


def test_read_gt_odom(tmp_path):
    p = tmp_path / "gt_odom.txt"
    p.write_text(
        "# timestamp tx ty tz qx qy qz qw\n1.0 0 0 0 0 0 0 1\n1.1 1 2 3 0 0 0.7071068 0.7071068\n"
    )
    r = read_gt_odom(p)
    assert r.t.tolist() == [1.0, 1.1] and r.xyz[1].tolist() == [1, 2, 3]
    p.write_text("1.0 0 0 0 0 0 0 1\n0.9 0 0 0 0 0 0 1\n")
    with pytest.raises(ValueError, match="strictly increasing"):
        read_gt_odom(p)
    p.write_text("1.0 0 0 0 0 0 0 1\n1.1 0 0 0 0 0 0\n")
    with pytest.raises(ValueError):
        read_gt_odom(p)


# ----------------------------------------------------------------- TJ fixtures


@pytest.fixture
def tj_root(tmp_path):
    root = tmp_path / "tj"
    vel = root / "training" / "velodyne"
    vel.mkdir(parents=True)
    (root / "ImageSets").mkdir()
    rng = np.random.default_rng(0)
    data = {}
    for fid in ["000000", "000001", "000002", "010000", "010001"]:
        a = rng.uniform(-10, 10, (5 + int(fid[-1]), 8)).astype("<f4")
        a.tofile(vel / f"{fid}.bin")
        data[fid] = a
    (root / "ImageSets" / "train.txt").write_text("000000\n000001\n010000\n")
    (root / "ImageSets" / "val.txt").write_text("000002\n010001\n")
    return root, data


def test_tj_shapes_values_and_extras(tj_root):
    root, data = tj_root
    loader = TJ4DRadSetLoader(root)
    assert len(loader) == 5 == sum(1 for _ in loader)
    f = loader[1]
    a = data["000001"]
    assert f.frame_id == "000001" and f.session == "00" and f.timestamp is None
    assert f.points.dtype == np.float32 and f.points.shape == (len(a), 5)
    np.testing.assert_array_equal(f.points, a[:, [0, 1, 2, 3, 5]])  # X Y Z V_r Power
    for k, nm in enumerate(COLUMNS):
        np.testing.assert_array_equal(f.extras[nm], a[:, k])


def test_tj_pairs_respect_sequence_and_split(tj_root):
    root, _ = tj_root
    ids = lambda ps: [(s.frame_id, t.frame_id) for s, t in ps]  # noqa: E731
    assert ids(TJ4DRadSetLoader(root).pairs()) == [
        ("000000", "000001"),
        ("000001", "000002"),
        ("010000", "010001"),
    ]
    assert ids(TJ4DRadSetLoader(root).pairs(stride=2)) == [("000000", "000002")]
    assert ids(TJ4DRadSetLoader(root, split="train").pairs()) == [("000000", "000001")]


def test_tj_bad_size_raises(tj_root):
    root, _ = tj_root
    (root / "training" / "velodyne" / "000003.bin").write_bytes(b"\x00" * 36)
    loader = TJ4DRadSetLoader(root)
    with pytest.raises(ValueError, match="multiple of 32"):
        loader.load("000003")


def test_tj_missing_raise(tmp_path, tj_root):
    root, _ = tj_root
    with pytest.raises(FileNotFoundError, match="download tj4dradset first"):
        TJ4DRadSetLoader(tmp_path / "nope")
    with pytest.raises(FileNotFoundError, match="split file"):
        TJ4DRadSetLoader(root, split="trainval")
    (root / "ImageSets" / "val.txt").write_text("000002\n990000\n")
    with pytest.raises(FileNotFoundError, match="have no .bin"):
        TJ4DRadSetLoader(root, split="val")
    with pytest.raises(ValueError):
        TJ4DRadSetLoader(root, split="test")


# ----------------------------------------------------------------- RadarFrame


def test_radarframe_validation():
    ok = np.zeros((3, 5), np.float32)
    RadarFrame(ok, 1.0, "a", "vod", "s")
    with pytest.raises(ValueError):
        RadarFrame(ok.astype(np.float64), 1.0, "a", "vod", "s")
    with pytest.raises(ValueError):
        RadarFrame(np.zeros((0, 5), np.float32), 1.0, "a", "vod", "s")
    bad = ok.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        RadarFrame(bad, 1.0, "a", "vod", "s")
    with pytest.raises(ValueError):
        RadarFrame(ok, 1.0, "a", "kitti", "s")
    with pytest.raises(ValueError):
        RadarFrame(ok, 1.0, "a", "vod", "s", extras={"Range": np.zeros(2)})


# ----------------------------------------------------------------- import guard


FORBIDDEN = ("core.pipeline.datasets.reference", "core.geom")


@pytest.mark.parametrize("pkg", ["core/descriptors", "core/clusters"])
def test_no_reference_imports_in_method_code(pkg):
    """GUIDELINE §8.5: method code must not reach GT poses / GPS / overlap geometry."""
    root = Path(__file__).resolve().parents[1]
    for py in (root / pkg).rglob("*.py"):
        for node in ast.walk(ast.parse(py.read_text())):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
            for m in mods:
                assert not any(
                    m == f or m.startswith(f + ".") for f in FORBIDDEN
                ), f"{py} imports {m}"


def test_ntu_pairs_skip_sensor_dropout(tmp_path):
    d = tmp_path / "loop1"
    d.mkdir()
    _write_bag(d / "a.bag", [_cloud(s, 3, k)[0] for k, s in enumerate([1.0, 1.1, 5.0, 5.1])])
    loader = NTU4DRadLMLoader(tmp_path, "loop1")
    got = [(s.frame_id[-1], t.frame_id[-1]) for s, t in loader.pairs()]
    assert got == [("0", "1"), ("2", "3")] and loader.skipped_pairs == 1
    assert len(list(loader.pairs(max_dt_s=None))) == 3 and loader.skipped_pairs == 0
    with pytest.raises(ValueError):
        loader.pairs(max_dt_s=0.0)  # validated eagerly, before iteration


def test_read_snail_full_traj(tmp_path):
    from core.pipeline.datasets.reference import read_snail_full_traj

    p = tmp_path / "utm50r_T_xt32.txt"
    p.write_text(
        "1701409072.80 245804.6 3380487.0 22.3 0 0 0.7071068 0.7071068\n1701409072.90 245804.7 3380487.0 22.3 0 0 0.7071068 0.7071068\n"
    )
    r = read_snail_full_traj(p)
    assert r.xyz.shape == (2, 3) and r.t[0] == pytest.approx(1701409072.80)
    with pytest.raises(FileNotFoundError, match="download snail_radar first"):
        read_snail_full_traj(tmp_path / "missing.txt")


# ----------------------------------------------------------------- Super4DR (bag -> npz -> loader)

import importlib.util  # noqa: E402

from core.pipeline.datasets import super4dr as s4  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "bag_to_npz", Path(__file__).resolve().parents[1] / "scripts" / "bag_to_npz.py"
)
b2n = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b2n)
PC2 = "sensor_msgs/msg/PointCloud2"


def _pc2(stamp, n, seed, fields=s4.FIELDS, frame_id="car"):
    rng = np.random.default_rng(seed)
    a = np.zeros(n, b2n.DTYPE)
    for k in ("x", "y", "z", "velocity", "snr", "power"):
        a[k] = rng.uniform(-30, 30, n)
    a["valid_flg"] = 1
    a["motion_state"] = rng.integers(0, 2, n)
    sec = int(stamp)
    msg = T[PC2](
        header=T["std_msgs/msg/Header"](
            seq=0,
            stamp=T["builtin_interfaces/msg/Time"](
                sec=sec, nanosec=int(round((stamp - sec) * 1e9))
            ),
            frame_id=frame_id,
        ),
        height=1,
        width=n,
        fields=[
            T["sensor_msgs/msg/PointField"](name=nm, offset=off, datatype=dt, count=1)
            for nm, dt, off in fields
        ],
        is_bigendian=False,
        point_step=s4.POINT_STEP,
        row_step=s4.POINT_STEP * n,
        data=np.frombuffer(a.tobytes(), np.uint8),
        is_dense=True,
    )
    return msg, a


def _s4_bag(path, msgs):
    with Writer(path) as w:
        c = w.add_connection(s4.TOPIC, PC2, typestore=TS)
        for i, m in enumerate(msgs):  # bag time increases in list order, header stamps as given
            w.write(c, 10**12 + i * 10**8, bytes(TS.serialize_ros1(m, PC2)))
    return path


def test_super4dr_convert_and_load(tmp_path):
    stamps = [100.0, 100.066, 100.132, 103.0]  # last gap 2.87 s > 1.0 s guard
    made = [_pc2(t, 5 + i, i) for i, t in enumerate(stamps)]
    bag = _s4_bag(tmp_path / "parking1.bag", [m for m, _ in made])
    rep = b2n.convert(bag, tmp_path / "s4" / "parking1")
    assert rep["frames"] == 4 and rep["points"] == 5 + 6 + 7 + 8
    ld = s4.Super4DRLoader(tmp_path / "s4", "parking1")
    assert len(ld) == 4 and len(list(ld)) == 4
    f = ld[1]
    _, a = made[1]
    assert f.dataset == "super4dr" and f.session == "parking1" and f.frame_id == "parking1/000001"
    assert f.points.dtype == np.float32 and f.points.shape == (6, 5)
    # measured rotation: x_c = -y_car, y_c = x_car, z_c = z_car
    assert np.allclose(f.points[:, 0], -a["y"]) and np.allclose(f.points[:, 1], a["x"])
    assert np.allclose(f.points[:, 2], a["z"])
    assert np.allclose(f.points[:, 3], a["velocity"]) and np.allclose(f.points[:, 4], a["snr"])
    assert np.allclose(f.extras["power"], a["power"])
    assert np.array_equal(f.extras["motion_state"], a["motion_state"].astype(np.float32))
    assert f.timestamp == pytest.approx(100.066)
    pairs = list(ld.pairs(stride=1))
    assert len(pairs) == 2 and ld.skipped_pairs == 1
    assert ld.meta["R_canonical_from_car"] == s4.R_CANONICAL_FROM_CAR.tolist()


@pytest.mark.parametrize(
    "kind",
    ["fields", "frame_id", "nonmono", "empty"],
)
def test_super4dr_convert_rejects(tmp_path, kind):
    if kind == "fields":
        bad = tuple((n, d, o) if n != "snr" else ("SNR", d, o) for n, d, o in s4.FIELDS)
        msgs = [_pc2(1.0, 3, 0, fields=bad)[0]]
    elif kind == "frame_id":
        msgs = [_pc2(1.0, 3, 0, frame_id="radar")[0]]
    elif kind == "nonmono":
        msgs = [_pc2(2.0, 3, 0)[0], _pc2(1.5, 3, 1)[0]]
    else:
        msgs = [_pc2(1.0, 0, 0)[0]]
    bag = _s4_bag(tmp_path / "x.bag", msgs)
    with pytest.raises(ValueError):
        b2n.convert(bag, tmp_path / "out")
    assert not (tmp_path / "out" / s4.NPZ_NAME).exists()


def test_super4dr_missing_npz_and_unknown_sequence(tmp_path):
    with pytest.raises(FileNotFoundError, match="bag_to_npz"):
        s4.Super4DRLoader(tmp_path, "gym")
    with pytest.raises(ValueError, match="unknown Super4DR sequence"):
        s4.Super4DRLoader(tmp_path, "fog0")
