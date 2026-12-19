"""The Gaia dataset builder, deeppot.milkyway.gaia_dataset: parsing, joining, corrections, flags and the sample files.

Synthetic tables throughout, except test_gdr3_rebuild, which rebuilds GDR3's sph_4000pc.h5 from its catalogue
(~25 s) and skips when the paper's data tree is absent.
"""
import gzip
import json
import shutil

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from astropy.table import MaskedColumn, Table

from conftest import REPO
from deeppot import astrometry
from deeppot.milkyway import gaia_dataset as gd

KINDS = {"parent": r"dr4_parent_G18_part\d\d(_\d)?"}


def write_adql(queries, stem, lo, hi, alias="g", column="source_id"):
    queries.mkdir(parents=True, exist_ok=True)
    (queries / f"{stem}.adql").write_text(
        f"SELECT {alias}.source_id FROM t AS {alias}\nWHERE x\n"
        f"    AND {alias}.{column} >= {lo} AND {alias}.{column} < {hi}\n")


def write_part(path, columns, md5="0" * 32):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns).replace_schema_metadata({"source_md5": md5}), path)


def write_bulk(product_dir, prefix, files, missing=()):
    """A bulk product as fetch_bulk.sh leaves it: hive directories, and _MD5SUM.txt listing every file.

    files: {stem: columns}. Stems in `missing` are listed but not on disk (still downloading). Each md5 is the stem,
    zero-padded.
    """
    lines = []
    for stem, columns in files.items():
        rel = f"data/region={stem.split('_')[0]}/sector_001/{prefix}_{stem}.parquet"
        lines.append(f"{stem:0>32}  ./{rel}")
        if stem not in missing:
            (product_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table(columns), product_dir / rel)
    (product_dir / "_MD5SUM.txt").write_text("\n".join(lines) + "\n")


def test_parse_part_short_names_and_nulls(tmp_path):
    t = Table()
    t["source_id"] = np.array([5, 3, 9], np.int64)
    t["radial_velocity"] = MaskedColumn([1.5, 2.0, 0.0], mask=[False, False, True])
    t["unreliable_astrometry"] = MaskedColumn([True, False, False], mask=[False, False, True])
    t["astrometry_origin"] = MaskedColumn(["AGIS", "NSS", "x"], mask=[False, False, True])
    t["n_obs"] = MaskedColumn(np.array([4, 5, 6], np.int16), mask=[False, True, False])
    vot = tmp_path / "part.vot"
    t.write(vot, format="votable", tabledata_format="binary2")
    src = tmp_path / "part.vot.gz"
    with open(vot, "rb") as a, gzip.open(src, "wb") as b:
        shutil.copyfileobj(a, b)

    dst = tmp_path / "part.parquet"
    assert gd.parse_part(src, dst, "abc") == ("part.parquet", 3)
    p = pq.read_table(dst)
    assert p.column_names == ["source_id", "rv", "unreliable_astrometry", "astrometry_origin", "n_obs"]
    assert gd.stamp_of(dst) == {"source": "part.vot.gz", "source_md5": "abc"}
    assert p["source_id"].to_pylist() == [3, 5, 9]                       # sorted
    rv = p["rv"].to_numpy()
    assert rv[1] == 1.5 and np.isnan(rv[2])
    # NULL stays NULL in booleans, so "unreliable_astrometry is not true" keeps the third star
    assert p["unreliable_astrometry"].to_pylist() == [False, True, None]
    assert p["astrometry_origin"].to_pylist() == ["NSS", "AGIS", "x"]   # astropy writes no string nulls
    for dtype in ("U4", object):
        col = MaskedColumn(np.array(["AGIS", "NSS", "x"], dtype=dtype), mask=[False, False, True])
        assert gd.to_arrow(col).to_pylist() == ["AGIS", "NSS", None]
    assert p["n_obs"].to_pylist() == [None, 4, 6]
    assert not (tmp_path / "part.partial").exists()


def test_query_range_reads_the_outer_where(tmp_path):
    (tmp_path / "q.adql").write_text(
        "FROM g LEFT OUTER JOIN x ON x.source_id = g.source_id AND x.source_id >= 0 AND x.source_id < 7\n"
        "WHERE a AND g.source_id >= 10 AND g.source_id < 20\n"
        "    AND g.random_index >= 0 AND g.random_index < 200\n")
    assert gd.query_range(tmp_path / "q.adql") == (10, 20)
    assert gd.query_range(tmp_path / "q.adql", "random_index") == (0, 200)


def test_bulk_files_lists_only_what_is_on_disk(tmp_path):
    write_bulk(tmp_path / "P", "P", {"000_001_001": {"source_id": [1]}, "0010_001_001": {"source_id": [5]}},
               missing=["0010_001_001"])
    files, n = gd.bulk_files(tmp_path / "P")
    assert n == 2 and list(files) == ["000_001_001"]
    assert files["000_001_001"][1] == f"{'000_001_001':0>32}"
    assert gd.bulk_files(tmp_path / "absent") == ({}, None)


def test_process_bulk_short_names_nan_and_sort(tmp_path):
    src = tmp_path / "region=0" / "f.parquet"        # a hive path: its `region` must not become a column
    src.parent.mkdir()
    pq.write_table(pa.table({"source_id": [9, 3], "phot_g_mean_mag": pa.array([12.0, None], pa.float32()),
                             "unreliable_astrometry": pa.array([None, True]),
                             "blended": pa.array([1, None], pa.int32())}), src)
    dst = tmp_path / "out.parquet"
    assert gd.process_bulk(src, dst, "abc") == ("out.parquet", 2)
    t = pq.read_table(dst)
    assert t.column_names == ["source_id", "g", "unreliable_astrometry", "blended"]
    assert t["source_id"].to_pylist() == [3, 9]
    g = t["g"].to_numpy()
    assert np.isnan(g[0]) and g[1] == 12.0                              # float null -> NaN, as the VOTable parse
    assert t["unreliable_astrometry"].to_pylist() == [True, None]      # boolean null stays null
    assert t["blended"].to_pylist() == [None, 1]
    assert gd.stamp_of(dst)["source_md5"] == "abc"
    assert gd.first_source_id(dst) == 3


def test_join_bulk_side_keeps_the_valid_rows_aligned(tmp_path):
    rv = tmp_path / "rv.parquet"
    pq.write_table(pa.table({"source_id": [10, 20, 30], "ra": [1.0, 2.0, 3.0]}), rv)
    side = tmp_path / "side.parquet"
    pq.write_table(pa.table({"source_id": [30, 10, 10, 20, 99], "ra": [9.0] * 5,
                             "in_gaia_source": [True, True, False, True, True],
                             "rv_invalid_reason": pa.array([0, 0, 0, 4, 0], pa.int32()),
                             "rv_template_teff": pa.array([5000.0, 4000.0, 3000.0, 6000.0, 1.0], pa.float32())}),
                   side)
    dst = tmp_path / "out.parquet"
    gd.join_bulk_side(rv, [side], dst, {"rv": "a", "extras": "b"}, valid_only=True)
    t = pq.read_table(dst)
    assert t["source_id"].to_pylist() == [10, 20, 30]
    assert "ra" not in t.column_names                                   # the rv file's own column
    teff = t["rv_template_teff"].to_numpy()
    assert teff[0] == 4000 and np.isnan(teff[1]) and teff[2] == 5000   # 10: its gaia_source row; 20: invalid RV
    assert json.loads(gd.stamp_of(dst)["sources_md5"]) == {"rv": "a", "extras": "b"}
    with pytest.raises(AssertionError, match="duplicate"):            # unfiltered, 10 has two rows
        gd.join_bulk_side(rv, [side], tmp_path / "dup.parquet", {}, valid_only=False)


NEIGHBOURHOOD = {   # source_id, dr3_source_id, angular_distance, probable_match
    "000_001_001": [(1, 1, 0.1, True),         # kept its id
                    (5, 7, 0.2, True),         # renamed: DR3's 7
                    (5, 5, 0.9, False)],       # DR3's 5 is another star, not its predecessor
    "0010_001_001": [(20, 21, 0.3, True), (20, 22, 0.1, True),   # a merge: the nearest, 22
                     (30, 30, 0.5, False),     # an equal id, not a probable match: no match
                     (101, 101, 0.0, True),    # a parent star
                     (999, 999, 0.0, True)]}   # neither in the RV sample nor in the parent


def test_stage_processed_bulk_parent_and_match(tmp_path):
    bulk, proc, raw, q = tmp_path / "bulk", tmp_path / "processed", tmp_path / "raw", tmp_path / "queries"
    rv = {"000_001_001": {"source_id": [5, 1], "phot_g_mean_mag": [12.0, 13.0]},
          "0010_001_001": {"source_id": [20, 30], "phot_g_mean_mag": [12.0, 13.0]}}
    write_bulk(bulk / "GS", "GaiaSourceWithRv", rv, missing=["0010_001_001"])
    write_bulk(bulk / "AS", "AllSourceRvs", {"000_001_001": {"source_id": [1, 5], "in_gaia_source": [True, True],
                                                             "rv_invalid_reason": [0, 0], "rv_uwe": [1.0, 2.0]}})
    # ApXp-like: the first rv file's sector split in two, and listed in full only once both are on disk
    xp = {"000_001_001": {"source_id": [1, 2], "mh": [-0.1, 0.0]}, "000_001_002": {"source_id": [5], "mh": [-0.5]},
          "0010_001_001": {"source_id": [20], "mh": [0.2]}}
    write_bulk(bulk / "XP", "ApXp", xp, missing=["000_001_002"])
    write_bulk(bulk / "NB", "Dr3Neighbourhood", {s: dict(zip(("source_id", "dr3_source_id", "angular_distance",
                                                              "probable_match"), map(list, zip(*rows))))
                                                 for s, rows in NEIGHBOURHOOD.items()})
    raw.mkdir()
    rows = ["file\tmd5"]
    for stem, lo, hi in (("dr4_parent_G18_part01", 0, 100), ("dr4_parent_G18_part01_1", 0, 25),
                         ("dr4_parent_G18_part02_1", 100, 125)):
        write_adql(q, stem, lo, hi, column="random_index")
        write_part(proc / "parts" / f"{stem}.parquet", {"source_id": np.array([lo + 1])}, md5=stem)
        rows.append(f"{stem}.vot.gz\t{stem}")
    (raw / "manifest.tsv").write_text("\n".join(rows) + "\n")
    cfg = {"dirs": {"raw": raw, "processed": proc}, "paths": {"queries": q, "bulk": bulk}, "kinds": KINDS,
           "parse": {"workers": 1},
           "bulk": {"rv": "GS", "side": {"extras": {"product": "AS", "valid_only": True}, "xp": {"product": "XP"}},
                    "neighbourhood": "NB"}}
    gd.stage_processed(cfg)
    assert [p.name for p in (proc / "rv.parquet").iterdir()] == ["000_001_001.parquet"]
    assert pq.read_table(proc / "rv.parquet")["source_id"].to_pylist() == [1, 5]
    assert pq.read_table(proc / "rv_extras.parquet")["rv_uwe"].to_pylist() == [1.0, 2.0]
    assert not (proc / "rv_xp.parquet").exists()                               # one xp file still downloading
    # part01_1 overlaps part01 in random_index, so it is not linked: no parent row counts twice
    assert sorted(p.name for p in (proc / "parent_G18.parquet").iterdir()) == [
        "dr4_parent_G18_part01.parquet", "dr4_parent_G18_part02_1.parquet"]
    assert not gd.rv_complete(cfg) and gd.dr3_match(cfg, workers=0) is None   # one rv file still downloading

    write_bulk(bulk / "GS", "GaiaSourceWithRv", rv)
    write_bulk(bulk / "XP", "ApXp", xp)
    gd.stage_processed(cfg)
    mh = pq.read_table(proc / "rv_xp.parquet")["mh"].to_numpy()
    np.testing.assert_array_equal(mh, [-0.1, -0.5, 0.2, np.nan])               # 5 from the sector's second file
    assert gd.rv_complete(cfg)
    match = gd.dr3_match(cfg, workers=0)
    np.testing.assert_array_equal(gd.dr3_ids([1, 5, 20, 30, 101, 999], match), [1, 7, 22, 0, 101, 0])
    counts = json.loads(gd.stamp_of(gd.match_path(cfg))["counts"])
    assert counts == {"stars": 5, "with_probable_match": 4, "several_probable_matches": 1, "renamed": 2}

    # a bulk file that changed under its processed file stops the stage
    listing = bulk / "GS" / "_MD5SUM.txt"
    listing.write_text(listing.read_text().replace(f"{'000_001_001':0>32}", "f" * 32))
    with pytest.raises(SystemExit, match="no longer match"):
        gd.stage_processed(cfg)


def test_cluster_lookup_reads_the_table_hdus(tmp_path):
    """VizieR's FITS files carry a uint8 array in their primary HDU; the tables are extension 1."""
    from astropy.io import fits

    hunt, vas = tmp_path / "hunt", tmp_path / "vas"
    hunt.mkdir()
    vas.mkdir()

    def write(path, cols):
        fits.HDUList([fits.PrimaryHDU(np.zeros(4, np.uint8)), fits.BinTableHDU(Table(cols))]).writeto(path)
    write(hunt / "clusters.fits", {"Name": ["A ", "B"], "CMDCl50": [0.9, 0.1], "CST": [10.0, 10.0],
                                   "dist50": [1500.0, 900.0], "r50pc": [5.0, 5.0]})
    write(hunt / "members.fits", {"Name": ["A", "A", "B"], "GaiaDR3": np.array([1, 2, 3], np.int64),
                                  "Prob": [0.9, 0.4, 0.9]})
    (vas / "NGC_1.txt").write_text("# source_id\tra\tmemberprob\n7\t1.0\t0.96\n8\t1.0\t0.10\n")
    cfg = {"dirs": {"processed": tmp_path / "proc"}, "paths": {"hunt24": hunt, "vasiliev21": vas},
           "clusters": {"oc": {"cmd_class_min": 0.5, "cst_min": 5}}}
    t = gd.cluster_lookup(cfg)
    assert t["dr3_source_id"].to_pylist() == [1, 2, 7, 8]               # B fails the quality rule
    assert t["name"].to_pylist() == ["A", "A", "NGC_1", "NGC_1"]
    np.testing.assert_allclose(t["dist_kpc"].to_numpy()[:2], 1.5)


# ---------------------------------------------------------------------------------------------------------------
# Corrections, matching and flags

def test_ssb_glide_points_at_the_apex():
    # Apex at (0, 0). A star at ra = 90 deg drifts toward smaller ra; one at dec = 45 deg drifts south.
    dra, ddec = gd.ssb_glide(np.array([90.0, 0.0, 0.0, 180.0]), np.array([0.0, 45.0, 0.0, 0.0]), 2.0, 0.0, 0.0)
    np.testing.assert_allclose(dra, [-2.0, 0.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(ddec, [0.0, -np.sqrt(2.0), 0.0, 0.0], atol=1e-12)   # apex and antapex: none


def test_corrected_astrometry_subtracts_bias_and_glide():
    t = pa.table({"ra": [90.0], "dec": [0.0], "parallax": [1.0], "pmra": [3.0], "pmdec": [4.0],
                  "tentative_parallax_bias": [-0.05]})
    cfg = {"corrections": {"zero_point": "tentative_parallax_bias",
                           "glide": {"amplitude_uas_yr": 5.0, "ra_deg": 0.0, "dec_deg": 0.0}}}
    plx, pmra, pmdec = gd.corrected_astrometry(t, cfg)
    np.testing.assert_allclose([plx[0], pmra[0], pmdec[0]], [1.05, 3.005, 4.0], atol=1e-12)
    cfg = {"corrections": {"zero_point": "none", "glide": None}}
    assert gd.corrected_astrometry(t, cfg)[0][0] == 1.0


def test_dr3_match_never_trusts_an_equal_id_alone():
    ids = np.array([10, 20, 30])
    np.testing.assert_array_equal(gd.dr3_lookup(ids, [20, 99, 0, 30]), [1, -1, -1, 2])
    # DR4's 5 was DR3's 10. DR4's 30 was DR3's 20, while DR3's 30 is another star. DR4's 7 has no probable match.
    match = (np.array([5, 30, 40]), np.array([10, 20, 40]))
    np.testing.assert_array_equal(gd.dr3_ids([5, 30, 40, 7], match), [10, 20, 40, 0])
    np.testing.assert_array_equal(gd.dr3_lookup(ids, gd.dr3_ids([5, 30, 7], match)), [0, 1, -1])
    np.testing.assert_array_equal(gd.dr3_ids([5, 7], None), [5, 7])          # --partial: the equal id


def test_quality_flags_treat_null_reliability_as_reliable():
    t = pa.table({"g": [10.0, 10.0, 10.0, np.nan], "bp": [11.0] * 4, "rp": [9.0] * 4,
                  "rv": [1.0, np.nan, 1.0, 1.0], "external_apparent_grvs": [9.0, 9.0, 16.5, 9.0],
                  "unreliable_astrometry": pa.array([None, False, True, None], pa.bool_()),
                  "astrometry_origin": ["AGIS", "AGIS", "NSS", "SEAPipe"]})
    cfg = {"quality": {"unreliable_astrometry_not_true": True, "astrometry_origin": None, "grvs_max": 16}}
    f = gd.quality_flags(t, cfg, np.ones(4), np.ones(4))
    np.testing.assert_array_equal(f["q_reliable"], [True, True, False, True])
    np.testing.assert_array_equal(f["quality"], [True, True, False, False])
    np.testing.assert_array_equal(f["in_rv_sample"], [True, False, False, False])
    cfg["quality"]["astrometry_origin"] = ["AGIS", "NSS"]
    f = gd.quality_flags(t, cfg, np.ones(4), np.ones(4))
    np.testing.assert_array_equal(f["q_origin"], [True, True, True, False])


def test_cluster_rules():
    members = pa.table({
        "dr3_source_id": np.array([1, 2, 3, 4, 5, 6, 6]),
        "kind": np.array([1, 1, 1, 1, 2, 1, 2], np.int8),
        "prob": np.array([0.9, 0.4, 0.9, 0.9, 0.9, 0.9, 0.9], np.float32),
        "name": np.array(["big", "big", "small", "wide", "gc", "big", "gc"]),
        "dist_kpc": np.array([1.0, 1.0, 2.0, 3.0, np.nan, 1.0, np.nan], np.float32),
        "r50_pc": np.array([5.0, 5.0, 5.0, 80.0, np.nan, 5.0, np.nan], np.float32)})
    cfg = {"clusters": {"prob_min": 0.5, "gc": True,
                        "oc": {"max_r50_pc": 50, "min_rv_members": 20, "max_dist_kpc": 4.0}}}
    index = gd.cluster_index(members, {"big": 25, "small": 3, "wide": 40}, cfg)
    # 2: probability too low; 3: too few RV members; 4: too wide; 6: OC and GC, its first entry (the OC) wins
    np.testing.assert_array_equal(index[0], [1, 5, 6])
    np.testing.assert_array_equal(index[1], [1, 2, 1])
    code, dist = gd.cluster_flags(np.array([1, 2, 5, 6]), index)     # the stars' DR3 ids
    np.testing.assert_array_equal(code, [1, 0, 2, 1])
    assert dist[0] == 1.0 and np.isnan(dist[1]) and np.isnan(dist[2])
    d = pa.table({"in_cluster": code, "cluster_dist_kpc": dist})
    np.testing.assert_array_equal(gd.cluster_removed(d, cfg), [True, False, True, True])
    cfg["clusters"]["oc"]["max_dist_kpc"] = 0.5    # GDR3's distance rule: far OCs stay in
    np.testing.assert_array_equal(gd.cluster_removed(d, cfg), [False, False, True, False])


def test_derive_part(monkeypatch):
    monkeypatch.setattr(gd, "zhang_E", lambda l, b, dist, map_file: np.full(len(l), 0.1, np.float32))
    n = 4
    t = pa.table({
        "source_id": np.array([11, 12, 13, 14]), "ra": np.full(n, 10.0), "dec": np.full(n, -5.0),
        "l": np.full(n, 100.0), "b": np.full(n, 2.0),
        "parallax": np.array([0.5, 0.25, -0.1, 0.5]), "tentative_parallax_bias": np.zeros(n),
        "pmra": np.full(n, 1.0), "pmdec": np.full(n, -2.0), "rv": np.array([10.0, 20.0, 30.0, np.nan]),
        "g": np.full(n, 12.0), "bp": np.full(n, 13.0), "rp": np.full(n, 11.0),
        "unreliable_astrometry": pa.array([None] * n, pa.bool_()), "astrometry_origin": ["AGIS"] * n,
        "external_apparent_grvs": np.full(n, 11.0)})
    cfg = {"corrections": {"zero_point": "none", "glide": None},
           "extinction": {"ratios": {"A_G": 2.4, "A_BP": 3.139, "A_RP": 1.853},
                          "giant": {"colour_min": 0.8, "intercept": -0.5, "slope": 1.867}},
           "quality": {"unreliable_astrometry_not_true": True, "grvs_max": 16},
           "paths": {"zhang_map": None}}
    xp = (np.array([12]), np.array([[0.2, 0.5, 0.6, 0.3]], np.float32))       # star 12 has XP values
    clusters = (np.array([11]), np.array([1], np.int8), np.array([1.0], np.float32))
    match = (np.array([11, 12]), np.array([11, 12]))                            # 13 and 14: no DR3 match
    d = gd.derive_part(t, cfg, xp, clusters, match)
    assert d["dr3_source_id"].to_pylist() == [11, 12, 0, 0]
    assert d["ext_origin"].to_pylist() == [2, 1, 2, 2]
    np.testing.assert_allclose(d["E"].to_numpy(), [0.1, 0.2, 0.1, 0.1], rtol=1e-6)
    np.testing.assert_allclose(d["A_G"].to_numpy()[:2], [0.24, 0.5], rtol=1e-6)
    np.testing.assert_allclose(d["bp_rp0"].to_numpy()[1], 2.0 - (0.6 - 0.3), rtol=1e-6)
    np.testing.assert_allclose(d["M_G0"].to_numpy()[0], 12.0 - 0.24 + 5 * np.log10(0.5) - 10, rtol=1e-6)
    assert np.isnan(d["dist"].to_numpy()[2]) and np.isnan(d["M_G0"].to_numpy()[2])
    assert d["in_cluster"].to_pylist() == [1, 0, 0, 0]
    assert d["in_rv_sample"].to_pylist() == [True, True, True, False]
    X = np.column_stack([d[c].to_numpy() for c in ("x", "y", "z", "vx", "vy", "vz")])
    ref = astrometry.astrometry_to_galcart(np.column_stack(
        [t[c].to_numpy() for c in ("ra", "dec", "parallax", "pmra", "pmdec", "rv")]))
    np.testing.assert_allclose(X[:2], ref[:2], rtol=1e-6)
    assert np.all(np.isnan(X[2]))                                                # no positive parallax


# ---------------------------------------------------------------------------------------------------------------
# The sample files

def test_taper_and_thinning():
    r = np.array([1.0, 3.9, 4.0, 4.5, 5.0, 6.0, 7.0])
    w = gd.taper_weight(r, r_out=4.0, scale=0.4, offset=0.2)
    assert np.all(w[:3] == 1.0) and np.all(np.diff(w[2:]) < 0)
    keep = np.array([1, 1, 1, 1, 1, 0, 1], bool)
    rows, wt = gd.thin_and_permute(w, keep, 0.1, thin_seed=1, perm_seed=2)
    assert np.all(wt > 0) and 5 not in rows and set(range(5)) <= set(rows)
    rows2, wt2 = gd.thin_and_permute(w, keep, 0.1, thin_seed=1, perm_seed=2)
    np.testing.assert_array_equal(rows, rows2)
    np.testing.assert_array_equal(wt, wt2)


@pytest.fixture
def build(tmp_path):
    """A one-part processed and derived tree, and a DR3 sample of five stars."""
    proc = tmp_path / "processed"
    sid = np.array([10, 20, 25, 26, 50, 60])   # 25 and 26: DR3's 40, split; 50 and 60: new in DR4
    n = len(sid)
    rng = np.random.default_rng(0)
    cols = {"source_id": sid, "ra": rng.uniform(0, 360, n), "dec": rng.uniform(-60, 60, n),
            "rv": rng.normal(0, 30, n), **{c: np.full(n, 0.01) for c in
                                           ("ra_error", "dec_error", "parallax_error", "pmra_error", "pmdec_error",
                                            "rv_error")},
            **{c: np.zeros(n) for c in gd.CORR_COLS}, "g": np.full(n, 12.0), "bp": np.full(n, 13.0),
            "rp": np.full(n, 11.0), "mh": np.full(n, -0.2), "l": rng.uniform(0, 360, n), "b": rng.uniform(-60, 60, n)}
    write_part(proc / "rv.parquet" / "dr4_rv_part01.parquet", cols)
    plx = np.array([0.5, -0.1, 0.4, 0.45, 0.3, 0.2])
    der = {"source_id": sid, "dr3_source_id": np.array([10, 20, 40, 40, 0, 0]), "parallax_corr": plx,
           "pmra_corr": rng.normal(0, 5, n), "pmdec_corr": rng.normal(0, 5, n), "dist": 1 / plx,
           "in_rv_sample": np.ones(n, bool), "is_giant": np.array([1, 1, 1, 0, 1, 0], bool),
           "in_cluster": np.array([0, 0, 0, 0, 1, 0], np.int8),
           "cluster_dist_kpc": np.array([np.nan, np.nan, np.nan, np.nan, 1.0, np.nan], np.float32),
           "E": np.full(n, 0.1, np.float32)}
    astro = np.column_stack([cols["ra"], cols["dec"], plx, der["pmra_corr"], der["pmdec_corr"], cols["rv"]])
    der.update(zip(("x", "y", "z", "vx", "vy", "vz"), astrometry.astrometry_to_galcart(astro).astype(np.float32).T))
    write_part(tmp_path / "derived" / "rv.parquet" / "dr4_rv_part01.parquet", der)
    dr3 = tmp_path / "dr3.h5"
    with h5py.File(dr3, "w") as f:
        f["source_id"] = np.array([30, 10, 20, 40])     # 30 has no DR4 RV row; 20's parallax is negative
        f["weights"] = np.array([1.0, 0.5, 1.0, 0.2])
        f["eta"] = np.ones((4, 6))
        f["eta"].attrs.update({"volume_type": "sphere", "r_out": 4.0})
    cfg = {"dirs": {"processed": proc, "final": tmp_path / "final"},
           "paths": {"control_dr3_sample": dr3}, "config_file": "build.yaml",
           "clusters": {"oc": {"max_dist_kpc": 4.0}}, "control": {"output": "control.h5"},
           "sample": {"output": "final.h5", "R_kpc": 4.0, "beta": 0.1, "volume_r_out": 2.0, "thin_seed": 1,
                      "perm_seed": 2}}
    return cfg, cols, der


def test_control_keeps_dr3_order_and_weights(build):
    cfg, cols, der = build
    gd.stage_control(cfg)
    with h5py.File(cfg["dirs"]["final"] / "control.h5") as f:
        np.testing.assert_array_equal(f["dr3_source_id"][:], [10, 40])
        np.testing.assert_array_equal(f["source_id"][:], [10, 25])
        np.testing.assert_array_equal(f["dr3_row"][:], [1, 3])
        np.testing.assert_array_equal(f["weights"][:], [0.5, 0.2])
        counts = json.loads(f.attrs["counts"])
        astro = np.column_stack([cols["ra"], cols["dec"], der["parallax_corr"], der["pmra_corr"],
                                 der["pmdec_corr"], cols["rv"]])[[0, 2]]
        np.testing.assert_allclose(f["eta"][:], astrometry.astrometry_to_eta(astro), rtol=1e-12)
        np.testing.assert_allclose(f["astrom_errors"][0, :2], 0.01 / gd.MAS_PER_DEG)
        assert f["eta"].attrs["r_out"] == 4.0
    assert counts == {"dr3_rows": 4, "no_dr4_rv_match": 1, "dr4_split_rows": 1,
                      "parallax_corr_nonpositive_or_null": 1, "kept": 2,
                      "kept_failing_dr4_quality": 0, "kept_not_giant_in_dr4": 0, "kept_in_dr4_cluster": 0}
    with pytest.raises(FileExistsError):
        gd.stage_control(cfg)                           # never overwrites


def test_final_selects_giants_outside_clusters(build):
    cfg, cols, der = build
    gd.stage_final(cfg)
    with h5py.File(cfg["dirs"]["final"] / "final.h5") as f:
        # 20: negative parallax; 50: cluster member; 26 and 60: not giants
        w = dict(zip(f["source_id"][:], f["weights"][:]))
        assert sorted(w) == [10, 25] and set(w.values()) == {1.0}   # p_in = 1 well inside R
        assert list(f["theta"].attrs["names"]) == ["mh"] and f["theta"].shape == (2, 1)
        assert f["eta"].attrs["r_out"] == 2.0
        assert f.attrs["parallax_keep_R_kpc"] == 4.0 and f.attrs["parallax_keep_beta"] == 0.1
    cfg["sample"]["R_kpc"] = None
    with pytest.raises(SystemExit):
        gd.stage_final(cfg)


def test_final_cuts(tmp_path):
    """Each agreed cut flags its row alone: |V_R| > 525, unbound at 1/ϖ, the LMC window (not a foreground star
    behind it, outside the parallax band), and an included OC's probable members by DR3 id."""
    from astropy.table import Table
    Table({"Name": ["A", "A", "B"], "Prob": [0.9, 0.3, 0.9], "GaiaDR3": [100, 101, 102]}).write(tmp_path / "members.fits")
    lmc = {"l": 280.47, "b": -32.89, "radius_deg": 12.0, "plx": 0.02, "depth": 0.0, "pm": [1.847, 0.343],
           "pm_sigma": [0.224, 0.356], "rv": 263.01, "rv_sigma": 32.21}
    cfg = {"cuts": {"rv_abs_max_kms": 525, "window_k": 3, "window_plx_floor_mas": 0.03, "windows": {"LMC": lmc},
                    "unbound_at_plx": {"potential": "MilkyWayPotential2022", "v_sun_kms": [9.3, 251.5, 8.59]}},
           "clusters": {"prob_min": 0.5, "oc": {"include": ["A"]}}, "paths": {"hunt24": tmp_path}}
    # rows: an ordinary disc star (and member of A), a spurious RV, an LMC star, a fast star in front of the LMC
    v_sun = -np.array([9.3, 251.5, 8.59])
    t = pa.table({"l": [10.0, 10.0, 280.5, 280.5], "b": [5.0, 5.0, -32.9, -32.9], "rv": [0.0, 600.0, 263.0, 0.0],
                  "parallax_error": [0.01] * 4})
    d = pa.table({"dr3_source_id": [100, 101, 0, 102], "parallax_corr": [1.0, 1.0, 0.02, 1.0],
                  "pmra_corr": [0.0, 0.0, 1.85, 1.85], "pmdec_corr": [0.0, 0.0, 0.34, 0.34],
                  **dict(zip(("x", "y", "z"), np.array([[1, 0, 0], [1, 0, 0], [5, -45, -27], [1, 0, 0]], float).T)),
                  **dict(zip(("vx", "vy", "vz"), np.array([[0, 0, 0], v_sun, v_sun, [0, 600, 0]], float).T))})
    cuts = gd.final_cuts(t, d, cfg)
    assert {k: v.tolist() for k, v in cuts.items()} == {
        "rv_abs_max": [False, True, False, False], "unbound_at_plx": [False, False, False, True],
        "window_LMC": [False, False, True, False], "clusters_oc_include": [True, False, False, False]}
    cfg["clusters"]["oc"]["include"] = ["A", "Not_a_cluster"]
    with pytest.raises(AssertionError):
        gd.final_cuts(t, d, cfg)


def test_keep_probability_is_p_in_averaged_over_the_error():
    """1D: P_keep(true plx, sigma) is the Monte Carlo mean of p_in(observed plx), and 1/P_keep restores the parent."""
    rng = np.random.default_rng(0)
    R, beta, sigma = 13.5, 0.1, 0.04
    for plx in (0.03, 1 / 13.5, 0.12, 0.2):
        obs = plx + sigma * rng.standard_normal(400_000)
        mc = gd.parallax_keep(obs, R, beta).mean()
        assert abs(gd.keep_probability(plx, sigma, R, beta) - mc) < 3e-3
    # a 1D parent with a known histogram; keep each star by p_in of its observed parallax, then weight by 1/P_keep
    true = rng.uniform(0.04, 0.3, 2_000_000)
    kept = rng.random(len(true)) < gd.parallax_keep(true + sigma * rng.standard_normal(len(true)), R, beta)
    bins = np.linspace(0.04, 0.3, 14)
    parent = np.histogram(true, bins)[0]
    restored = np.histogram(true[kept], bins, weights=1 / gd.keep_probability(true[kept], sigma, R, beta))[0]
    assert np.all(np.abs(restored / parent - 1) < 0.02)


GDR3 = REPO / "papers" / "paper_gaia_202601" / "data"
GDR3_IDS = REPO / "experiments" / "gaia_release_explorations" / "flow_comparison_projections" / "data"


def test_gdr3_rebuild():
    """The sample code rebuilds GDR3's sph_4000pc.h5 row for row from its catalogue."""
    cat, ref, ids = (GDR3 / "processed" / "gdr3_all_v1.fits", GDR3 / "final" / "sph_4000pc.h5",
                     GDR3_IDS / "sph_4000pc_feh.h5")
    if not (cat.exists() and ref.exists()):
        pytest.skip("GDR3's catalogue or sample is absent")
    assert gd.gdr3_check(cat, ref, ids if ids.exists() else None) < 1e-12
