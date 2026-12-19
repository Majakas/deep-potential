"""Build a Gaia training sample from ESA's bulk files and the parent's query parts: raw -> processed -> derived -> final.

    python -m deeppot.milkyway.gaia_dataset <stage> --config build.yaml [--only STEM ...] [--partial --derived-out DIR]

Every path in build.yaml is relative to the file. The stages, in order:

- **processed.** Every input becomes parquet with the explorations' short names (`COLS`), sorted by source_id:
  - The RV sample comes from the bulk product GaiaSourceWithRv (gaia_source's RV stars), one file per bulk file:
    `processed/rv.parquet/<stem>.parquet`, where `<stem>` is the bulk file's region and sector (`0013_001_001`).
  - Each side product (`bulk.side`: the extra RV columns, the astrophysical parameters) goes into its own directory,
    `processed/rv_<name>.parquet/<stem>.parquet`, left-joined onto the rv file and row-aligned with it. No later
    stage needs them (the rv files carry the consolidated `mh` and G_ext_RVS), so the samples never wait for them.
  - The parent is the archive's TAP query parts: each VOTable part is parsed once into `processed/parts/<stem>.parquet`
    (astropy takes ~7.5 min and 13 GB for 2.8 M rows, so parts run in parallel workers) and linked into
    `processed/parent_G18.parquet/`.
  - The DR3 match, `processed/lookup/dr3_match.parquet`, from the bulk Dr3Neighbourhood (`dr3_match`).
  The bulk products share one partition: the same file stems over the same source_id ranges, so every join is file
  by file. A bulk file under its final name is complete (fetch_bulk.sh downloads to `.part` first); a product is
  complete when every file its `_MD5SUM.txt` lists is there.
- **derived.** Row-aligned extra columns per part, in `derived/{rv,parent_G18}.parquet/<stem>.parquet`:
  - the corrected astrometry: parallax minus `tentative_parallax_bias`, and the proper motions minus the SSB glide;
  - the DR3 match, as `dr3_source_id` (0 for none);
  - extinction, the dereddened colour and M_G, and the giant flag;
  - the cluster and quality flags, and heliocentric Galactic positions and velocities.
  It needs the whole RV sample, because an open cluster counts as one only with enough members in it, and the DR3
  match. `--partial` runs without either, into a scratch `--derived-out`, matching by equal source_id.
- **control.** The rows of a given DR3 sample (GDR3's `sph_4000pc`), in its order, with DR4's measurements and the
  sample's own weights.
- **final.** The training sample: quality, giant, no cluster, kept with probability p_in = Φ((ϖ R − 1)/β) of
  the observed parallax (`parallax_keep`), weight 1; then the cuts of build.yaml's `cuts` (`final_cuts`: spurious
  RVs, unbound stars, satellite windows, extra OC lists); permuted. R and β go into the file's attrs, because EM's
  M-step reweights each draw by 1/P_keep (`keep_probability`).
- **gdr3-check.** The final stage's weight, thinning and permutation code on GDR3's catalogue must rebuild GDR3's
  `sph_4000pc.h5` row for row (`gdr3_check`).

Outputs are never overwritten. A stage skips what exists. Where an existing file no longer matches its inputs, the
stage names it and stops; deleting it is left to you.

**Columns** keep the archive's names, except the five the release explorations shorten (`COLS`). Masked values
become NaN in floats, and nulls in integers, booleans and strings. That keeps `unreliable_astrometry`'s NULL, which
DR4 uses for non-AGIS astrometry, so a cut can be written "is not true".

**The DR3 match** is the neighbourhood table's probable match, whatever its id. Ids can change between releases
(Brown), so an equal source_id alone proves nothing: a DR4 star whose probable predecessor has another id must not
take the DR3 star that still carries its own id. A star with no probable match matches no DR3 list. Every DR3 list
(Hunt & Reffert, Vasiliev & Baumgardt, Zhang's XP extinctions, the control's rows) is looked up by `dr3_source_id`.
"""
import argparse
import functools
import hashlib
import json
import multiprocessing
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml

from deeppot import astrometry, utils

# Common name -> archive name, as the release explorations read them (gaia_release_explorations/prepare.py).
COLS = {
    "source_id": "source_id", "ra": "ra", "dec": "dec",
    "parallax": "parallax", "parallax_error": "parallax_error",
    "pmra": "pmra", "pmdec": "pmdec",
    "rv": "radial_velocity", "rv_error": "radial_velocity_error",
    "g": "phot_g_mean_mag", "bp": "phot_bp_mean_mag", "rp": "phot_rp_mean_mag",
    "ruwe": "ruwe",
}
SHORT = {v: k for k, v in COLS.items()}
CORR_COLS = ("ra_dec_corr", "ra_parallax_corr", "ra_pmra_corr", "ra_pmdec_corr", "dec_parallax_corr",
             "dec_pmra_corr", "dec_pmdec_corr", "parallax_pmra_corr", "parallax_pmdec_corr", "pmra_pmdec_corr")
EXT_XP, EXT_MAP = 1, 2          # ext_origin codes: Zhang+ 2024 XP values, Zhang+ 2024 3D map
CLUSTER_OC, CLUSTER_GC = 1, 2   # in_cluster codes: Hunt & Reffert 2024, Vasiliev & Baumgardt 2021
MAS_PER_DEG = 3.6e6


# ---------------------------------------------------------------------------------------------------------------
# Reading the archive's files

def column(data, name):
    """One archive column as numpy: masked -> NaN, float64 ra/dec, float32 otherwise, int64 source_id."""
    col = data[name]
    if name == "source_id":
        return np.asarray(col, dtype=np.int64)
    if hasattr(col, "filled"):
        col = col.filled(np.nan)
    return np.asarray(col, dtype=np.float64 if name in ("ra", "dec") else np.float32)


def to_arrow(col):
    """An astropy column as a pyarrow array: NaN for a masked float, null for a masked int, bool or string."""
    mask = np.ma.getmaskarray(col)
    values = np.ma.getdata(col)
    if values.dtype.kind == "f":
        return pa.array(np.where(mask, np.nan, values))
    if values.dtype.kind == "O":
        return pa.array([None if m else str(v) for v, m in zip(values, mask)], type=pa.string())
    return pa.array(values, mask=mask if mask.any() else None)


def md5sum(path, block=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_part(src, dst, md5):
    """Parse one VOTable part into parquet: short names, rows sorted by source_id, the source's md5 in the metadata."""
    from astropy.table import Table

    t = Table.read(src, format="votable", use_names_over_ids=True)
    table = pa.table({SHORT.get(c, c): to_arrow(t[c]) for c in t.colnames})
    if "source_id" in table.column_names:
        table = table.sort_by("source_id")
    table = table.replace_schema_metadata({"source": Path(src).name, "source_md5": md5})
    tmp = Path(dst).with_suffix(".partial")
    pq.write_table(table, tmp)
    tmp.rename(dst)
    return Path(dst).name, len(table)


def stamp_of(path):
    meta = pq.read_schema(path).metadata or {}
    return {k.decode(): v.decode() for k, v in meta.items()}


def manifest(raw_dir):
    """{stem: (file, md5)} for every result the query runner finished (manifest.tsv lists only complete files)."""
    out = {}
    with open(Path(raw_dir) / "manifest.tsv") as f:
        header = f.readline().rstrip("\n").split("\t")
        for line in f:
            row = dict(zip(header, line.rstrip("\n").split("\t")))
            out[Path(row["file"]).name.split(".")[0]] = (Path(raw_dir) / row["file"], row["md5"])
    return out


def query_range(adql_path, column="source_id"):
    """The [lo, hi) range of `column` in a part's outer WHERE clause, from its .adql file."""
    pattern = rf"{column} >= (\d+) AND \w+\.{column} < (\d+)"
    lo, hi = re.findall(pattern, Path(adql_path).read_text())[-1]
    return int(lo), int(hi)


def adql_of(cfg, stem):
    """A part's query file: in `paths.queries`, or in its `superseded/` once the part was replaced by a split."""
    q = cfg["paths"]["queries"]
    return q / f"{stem}.adql" if (q / f"{stem}.adql").exists() else q / "superseded" / f"{stem}.adql"


def bulk_files(product_dir):
    """({stem: (path, md5)} of the files on disk, number listed) for one bulk product, from its _MD5SUM.txt.

    The stem is the file name less the product prefix: GaiaSourceWithRv_0013_001_001.parquet -> 0013_001_001. A file
    under its final name is complete (fetch_bulk.sh downloads to `.part` first).
    """
    listing = Path(product_dir) / "_MD5SUM.txt"
    if not listing.exists():
        return {}, None
    files, n = {}, 0
    for line in listing.read_text().splitlines():
        md5, rel = line.split()
        n += 1
        path = Path(product_dir) / rel
        if path.exists():
            files[path.stem.split("_", 1)[1]] = (path, md5)
    return files, n


def nan_floats(table):
    """Nulls in float columns become NaN, as the VOTable parse leaves them."""
    for i, f in enumerate(table.schema):
        if pa.types.is_floating(f.type) and table.column(i).null_count:
            table = table.set_column(i, f.name, pc.fill_null(table.column(i), float("nan")))
    return table


def source_id_range(path):
    """(smallest, largest) source_id of a parquet file, from its row groups' statistics."""
    meta = pq.ParquetFile(path).metadata
    i = meta.schema.names.index("source_id")
    stats = [meta.row_group(r).column(i).statistics for r in range(meta.num_row_groups)]
    return min(st.min for st in stats), max(st.max for st in stats)


def first_source_id(path):
    """The smallest source_id of a sorted parquet file, from its statistics."""
    return source_id_range(path)[0]


def process_bulk(src, dst, md5):
    """One bulk file of the RV sample: short names, NaN floats, sorted by source_id, the file's md5 in the metadata."""
    table = pq.ParquetFile(src).read()      # not pq.read_table: that adds the hive path's `region` column
    table = nan_floats(table.rename_columns([SHORT.get(c, c) for c in table.column_names]))
    sid = table["source_id"].to_numpy()
    if not np.all(np.diff(sid) > 0):
        table = table.sort_by("source_id")
        assert np.all(np.diff(table["source_id"].to_numpy()) > 0), f"{src}: duplicate source_id"
    table = table.replace_schema_metadata({"source": Path(src).name, "source_md5": md5})
    tmp = Path(dst).with_suffix(".partial")
    pq.write_table(table, tmp)
    tmp.rename(dst)
    return Path(dst).name, len(table)


VALID_RV = {"in_gaia_source": True, "rv_invalid_reason": 0}   # all_source_rvs' rows behind gaia_source's RVs


def join_bulk_side(rv_path, srcs, dst, md5s, valid_only=False, template=None):
    """A side product's columns for one rv file: left join on source_id, row-aligned with it.

    `srcs` are the side files whose source_id range overlaps the rv file's: ApXp splits a dense sector in two
    (..._001, ..._002), where the rv sample keeps one file. Columns the rv file already has are left out.
    `valid_only` keeps the side rows with a valid RV in gaia_source (`VALID_RV`), so all_source_rvs gives one row
    per star. With no overlapping file, the columns come out null, typed after `template`, any file of the product.
    """
    rv_cols = pq.read_schema(rv_path).names
    t = pq.read_table(rv_path, columns=["source_id"])
    s = pa.concat_tables([pq.ParquetFile(src).read() for src in srcs] if srcs
                         else [pq.ParquetFile(template).schema_arrow.empty_table()])
    if valid_only:
        keep = np.logical_and.reduce([pc.fill_null(pc.equal(s[k], v), False).to_numpy(zero_copy_only=False)
                                      for k, v in VALID_RV.items()])
        s = s.filter(pa.array(keep))
    s = s.drop_columns([c for c in s.column_names if c in rv_cols and c != "source_id"])
    t = nan_floats(t.join(s, "source_id", join_type="left outer").sort_by("source_id"))
    assert t["source_id"].equals(pq.read_table(rv_path, columns=["source_id"])["source_id"]), \
        f"{srcs}: the join changed the rows; duplicate side ids?"
    pq.write_table(t.replace_schema_metadata({"sources_md5": json.dumps(md5s)}), Path(dst).with_suffix(".partial"))
    Path(dst).with_suffix(".partial").rename(dst)
    return Path(dst).name, len(t)


# ---------------------------------------------------------------------------------------------------------------
# Corrections

def ssb_glide(ra, dec, amplitude, ra_apex, dec_apex):
    """The proper motion (pmra*, pmdec) that the Solar-system barycentre's acceleration gives every source.

    The aberration drift moves each source toward the apex at `amplitude` times the sine of its distance from it:
    the apex vector projected onto the sky. Same units as `amplitude`. DR4 does not remove it, so subtract it.
    """
    ra, dec = np.deg2rad(ra), np.deg2rad(dec)
    ra0, dec0 = np.deg2rad(ra_apex), np.deg2rad(dec_apex)
    g = amplitude * np.array([np.cos(dec0) * np.cos(ra0), np.cos(dec0) * np.sin(ra0), np.sin(dec0)])
    e_ra = np.stack([-np.sin(ra), np.cos(ra), np.zeros_like(ra)])
    e_dec = np.stack([-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)])
    return g @ e_ra, g @ e_dec


@functools.lru_cache(maxsize=2)
def zhang_map(map_file, nside):
    """(E map, distance bin edges) of the Zhang+ 2024 3D map, read once per process."""
    with h5py.File(map_file, "r") as f:
        return f[f"map_{nside}/E_map_int"][:].astype(np.float32), f["distance_bins"][:]


def zhang_E(l, b, dist, map_file, nside=256):
    """E from the Zhang+ 2024 3D map (cumulative, nested HEALPix) at (l, b, dist [kpc]).

    GDR3's rule: a distance past the last edge, or none (non-positive parallax), takes the whole column.
    """
    import astropy.units as u
    from astropy_healpix import HEALPix

    E_map, edges = zhang_map(str(map_file), nside)
    i = np.clip(np.digitize(dist, edges) - 1, 0, len(edges) - 2)
    i[~np.isfinite(dist)] = len(edges) - 2
    pix = HEALPix(nside=nside, order="nested").lonlat_to_healpix(np.asarray(l) * u.deg, np.asarray(b) * u.deg)
    return E_map[i, pix]


def dr3_lookup(sorted_ids, dr3_id):
    """Index into a sorted DR3 id list for each star's DR3 id (`dr3_ids`), -1 for none (and for id 0)."""
    dr3_id = np.asarray(dr3_id, dtype=np.int64)
    if len(sorted_ids) == 0:
        return np.full(len(dr3_id), -1)
    i = np.clip(np.searchsorted(sorted_ids, dr3_id), 0, len(sorted_ids) - 1)
    return np.where((sorted_ids[i] == dr3_id) & (dr3_id > 0), i, -1)


def dr3_ids(source_id, match):
    """Each DR4 star's DR3 id from the match (`dr3_match`), 0 for none. No match table: the equal id (--partial)."""
    source_id = np.asarray(source_id, dtype=np.int64)
    if match is None:
        return source_id.copy()
    sid4, dr3 = match
    if len(sid4) == 0:
        return np.zeros(len(source_id), np.int64)
    i = np.clip(np.searchsorted(sid4, source_id), 0, len(sid4) - 1)
    return np.where(sid4[i] == source_id, dr3[i], 0)


# ---------------------------------------------------------------------------------------------------------------
# Lookup tables built once from the external catalogues (processed/lookup/)

def zhang_xp_lookup(cfg):
    """Zhang+ 2024 XP extinctions that pass GDR3's quality rule, sorted by DR3 id: ids.npy and values.npy.

    values columns: E, A_G, A_BP, A_RP (float32). GDR3's rule:
    quality_flags < 8 and flag_G, flag_BP, flag_RP all < 1.
    """
    out = cfg["dirs"]["processed"] / "lookup" / "zhang_xp"
    if (out / "values.npy").exists():
        return np.load(out / "ids.npy", mmap_mode="r"), np.load(out / "values.npy", mmap_mode="r")
    out.mkdir(parents=True, exist_ok=True)
    paths = cfg["paths"]
    with h5py.File(paths["zhang_synthetic"], "r") as f:
        ids = f["gdr3_source_id"][:]
        good = np.ones(len(ids), bool)
        for k in ("flag_G", "flag_BP", "flag_RP"):
            good &= f[k][:] < 1
        A = np.stack([f[k][:].astype(np.float32) for k in ("A_G_syn", "A_BP_syn", "A_RP_syn")], 1)
    E, lo = np.empty(len(ids), np.float32), 0
    for p in sorted(Path(paths["zhang_xp_dir"]).glob("xpparams_v2_zenodo_*.h5")):
        with h5py.File(p, "r") as f:
            n = len(f["gdr3_source_id"])
            assert np.array_equal(f["gdr3_source_id"][:], ids[lo:lo + n]), f"{p.name}: ids out of step"
            good[lo:lo + n] &= f["quality_flags"][:] < 8
            E[lo:lo + n] = f["stellar_params_est"][:, 4]
        lo += n
    assert lo == len(ids)
    keep = np.flatnonzero(good)
    order = keep[np.argsort(ids[keep])]
    np.save(out / "ids.npy", ids[order])
    np.save(out / "values.npy", np.column_stack([E[order], A[order]]))
    return zhang_xp_lookup(cfg)


def cluster_lookup(cfg):
    """Cluster members by DR3 id: Hunt & Reffert 2024 OCs passing the quality rule, and Vasiliev & Baumgardt 2021.

    Columns: dr3_source_id, kind (CLUSTER_OC or CLUSTER_GC), prob, name, dist_kpc and r50_pc (OCs; NaN for GCs).
    The distance, size and RV-member rules apply later, in `cluster_flags`, because the member count needs the RV
    sample.
    """
    out = cfg["dirs"]["processed"] / "lookup" / "clusters.parquet"
    if out.exists():
        return pq.read_table(out)
    from astropy.io import fits
    from astropy.table import Table

    c = cfg["clusters"]
    hr = Path(cfg["paths"]["hunt24"])
    cl = fits.getdata(hr / "clusters.fits", ext=1)      # the primary HDU holds an unrelated uint8 array
    good = (cl["CMDCl50"] > c["oc"]["cmd_class_min"]) & (cl["CST"] > c["oc"]["cst_min"])
    names = np.char.strip(cl["Name"].astype(str))
    dist = dict(zip(names[good], cl["dist50"][good] / 1000.0))
    r50 = dict(zip(names[good], cl["r50pc"][good]))
    m = fits.getdata(hr / "members.fits", ext=1)
    mname = np.char.strip(m["Name"].astype(str))
    keep = np.isin(mname, list(dist))
    oc = dict(dr3_source_id=m["GaiaDR3"][keep].astype(np.int64), kind=np.full(keep.sum(), CLUSTER_OC, np.int8),
              prob=m["Prob"][keep].astype(np.float32), name=mname[keep],
              dist_kpc=np.array([dist[n] for n in mname[keep]], np.float32),
              r50_pc=np.array([r50[n] for n in mname[keep]], np.float32))
    gcs = []
    for p in sorted(Path(cfg["paths"]["vasiliev21"]).glob("*.txt")):
        t = Table.read(p, format="ascii.commented_header", comment="#")
        gcs.append((np.asarray(t["source_id"], np.int64), np.asarray(t["memberprob"], np.float32), p.stem))
    gc = dict(dr3_source_id=np.concatenate([g[0] for g in gcs]),
              kind=np.full(sum(len(g[0]) for g in gcs), CLUSTER_GC, np.int8),
              prob=np.concatenate([g[1] for g in gcs]),
              name=np.concatenate([np.full(len(g[0]), g[2]) for g in gcs]))
    gc["dist_kpc"] = gc["r50_pc"] = np.full(len(gc["prob"]), np.nan, np.float32)
    table = pa.concat_tables([pa.table(oc), pa.table(gc)])
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out)
    return table


def probable_matches(src, want):
    """The neighbourhood rows of one bulk file with probable_match true, for the DR4 ids in `want` (sorted)."""
    t = pq.ParquetFile(src).read(columns=["source_id", "dr3_source_id", "angular_distance", "probable_match"])
    t = t.filter(pc.fill_null(t["probable_match"], False))
    sid = t["source_id"].to_numpy()
    i = np.clip(np.searchsorted(want, sid), 0, max(len(want) - 1, 0))
    keep = (want[i] == sid) if len(want) else np.zeros(len(sid), bool)
    return sid[keep], t["dr3_source_id"].to_numpy()[keep], t["angular_distance"].to_numpy()[keep]


def match_path(cfg):
    return cfg["dirs"]["processed"] / "lookup" / "dr3_match.parquet"


def dr3_match(cfg, workers=1):
    """(DR4 source_id, DR3 id), sorted, for every RV and parent star with a probable DR3 match; None until built.

    Built by the processed stage once the RV sample, the parent and the bulk Dr3Neighbourhood are all complete: the
    neighbourhood's rows with probable_match true, for the stars of the rv files and the parent. A DR4 star with
    several probable predecessors (a merge) keeps the nearest. The counts go in the file's metadata.
    """
    path = match_path(cfg)
    if path.exists():
        t = pq.read_table(path)
        return t["source_id"].to_numpy(), t["dr3_source_id"].to_numpy()
    if workers == 0:
        return None
    proc = cfg["dirs"]["processed"]
    nbh, n_listed = bulk_files(cfg["paths"]["bulk"] / cfg["bulk"]["neighbourhood"])
    rv = sorted((proc / "rv.parquet").glob("*.parquet"))
    parent = sorted((proc / "parent_G18.parquet").glob("*.parquet"))
    if n_listed is None or len(nbh) < n_listed or not rv_complete(cfg) or not parent:
        return None
    want = np.unique(np.concatenate([pq.read_table(p, columns=["source_id"])["source_id"].to_numpy()
                                     for p in rv + parent]))
    tasks = []
    for stem, (src, _) in sorted(nbh.items()):
        lo, hi = source_id_range(src)
        tasks.append((src, want[np.searchsorted(want, lo):np.searchsorted(want, hi, side="right")]))
    print(f"DR3 match: {len(tasks)} neighbourhood files for {len(want):,} stars, {workers} workers", flush=True)
    with pool_of(workers) as pool:
        parts = list(pool.map(probable_matches, *zip(*tasks), chunksize=8))
    sid, dr3, ang = (np.concatenate([p[k] for p in parts]) for k in range(3))
    order = np.lexsort((ang, sid))
    sid, dr3 = sid[order], dr3[order]
    first = np.r_[True, sid[1:] != sid[:-1]] if len(sid) else np.zeros(0, bool)
    counts = {"stars": int(len(want)), "with_probable_match": int(first.sum()),
              "several_probable_matches": int(len(np.unique(sid[~first]))),
              "renamed": int(np.sum(sid[first] != dr3[first]))}
    sid, dr3 = sid[first], dr3[first]
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table({"source_id": sid, "dr3_source_id": dr3}).replace_schema_metadata(
        {"counts": json.dumps(counts), "rv_files": str(len(rv)), "parent_parts": json.dumps([p.name for p in parent])})
    pq.write_table(table, path.with_suffix(".partial"))
    path.with_suffix(".partial").rename(path)
    print(f"DR3 match: {json.dumps(counts)}", flush=True)
    return sid, dr3


# ---------------------------------------------------------------------------------------------------------------
# Config

def load_config(path):
    path = Path(path).resolve()
    cfg = yaml.safe_load(open(path))
    base = path.parent
    cfg["paths"] = {k: (base / v).resolve() for k, v in cfg["paths"].items()}
    cfg["dirs"] = {k: cfg["paths"][k] for k in ("raw", "processed", "final")}
    cfg["config_file"] = str(path)
    return cfg


def kind_of(stem, kinds):
    for kind, pattern in kinds.items():
        if re.fullmatch(pattern, stem):
            return kind
    return None


# ---------------------------------------------------------------------------------------------------------------
# Stage: processed

def pool_of(workers):
    """Worker processes started from a fresh server: pyarrow's threads make a plain fork liable to deadlock."""
    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("forkserver"))


def run_pool(fn, tasks, workers, label):
    """fn(*task) for each task in `workers` processes, printing each result (name, rows)."""
    if not tasks:
        return
    print(f"{label}: {len(tasks)} files with {workers} workers", flush=True)
    with pool_of(workers) as pool:
        for i, (name, n) in enumerate(pool.map(fn, *zip(*tasks), chunksize=4)):
            if i < 3 or i % 100 == 0 or i == len(tasks) - 1:
                print(f"  [{i + 1}/{len(tasks)}] {name}: {n:,} rows", flush=True)


def refuse_stale(stale):
    if stale:
        raise SystemExit("processed files that no longer match their input (delete them, then rerun):\n  "
                         + "\n  ".join(map(str, stale)))


def rv_complete(cfg):
    """Whether every file of the bulk RV sample is processed."""
    files, n_listed = bulk_files(cfg["paths"]["bulk"] / cfg["bulk"]["rv"])
    done = {p.stem for p in (cfg["dirs"]["processed"] / "rv.parquet").glob("*.parquet")}
    return n_listed is not None and len(files) == n_listed and set(files) <= done


def stage_processed(cfg, only=None):
    proc, bulk = cfg["dirs"]["processed"], cfg["paths"]["bulk"]
    workers = cfg["parse"].get("bulk_workers", cfg["parse"]["workers"])
    stem_ok = lambda s: not only or s in only

    # The RV sample, one processed file per bulk file.
    rv_dir = proc / "rv.parquet"
    rv_dir.mkdir(parents=True, exist_ok=True)
    files, n_listed = bulk_files(bulk / cfg["bulk"]["rv"])
    todo, stale = [], []
    for stem, (src, md5) in sorted(files.items()):
        dst = rv_dir / f"{stem}.parquet"
        if not stem_ok(stem):
            continue
        if not dst.exists():
            todo.append((src, dst, md5))
        elif stamp_of(dst).get("source_md5") != md5:
            stale.append(dst)
    refuse_stale(stale)
    run_pool(process_bulk, todo, workers, f"RV sample ({len(files)} of {n_listed} bulk files on disk)")

    # Each side product, row-aligned with the rv files. A side file is matched to an rv file by source_id range,
    # not by stem, so a side product joins only once every file it lists is on disk.
    for name, side in (cfg["bulk"].get("side") or {}).items():
        sfiles, s_listed = bulk_files(bulk / side["product"])
        if not s_listed or len(sfiles) < s_listed:
            print(f"side {name}: {len(sfiles)} of {s_listed or 0} bulk files on disk, joined once all are", flush=True)
            continue
        ranges = sorted((*source_id_range(src), src, md5) for src, md5 in sfiles.values())
        out = proc / f"rv_{name}.parquet"
        out.mkdir(exist_ok=True)
        todo = []
        for rv_path in sorted(rv_dir.glob("*.parquet")):
            dst = out / rv_path.name
            if not stem_ok(rv_path.stem):
                continue
            lo, hi = source_id_range(rv_path)
            hits = [(src, md5) for a, b, src, md5 in ranges if a <= hi and lo <= b]
            md5s = {"rv": stamp_of(rv_path)["source_md5"], name: [md5 for _, md5 in hits]}
            if not dst.exists():
                todo.append((rv_path, [src for src, _ in hits], dst, md5s, bool(side.get("valid_only")),
                             ranges[0][2]))
            elif json.loads(stamp_of(dst)["sources_md5"]) != md5s:
                stale.append(dst)
        refuse_stale(stale)
        run_pool(join_bulk_side, todo, workers, f"side {name} ({s_listed} bulk files)")

    # The parent: the TAP parts, parsed and linked.
    parse_parent(cfg, only)

    if not only and dr3_match(cfg, workers) is None:
        print("DR3 match not built: it waits for the whole RV sample, the parent and the bulk neighbourhood",
              flush=True)


def parse_parent(cfg, only=None):
    """Parse the parent's TAP parts into processed/parts/ and link them into processed/parent_G18.parquet/.

    A part and its release-day split may both be saved: the first one linked serves, and any part whose
    random_index range overlaps a linked one is left out, so no row counts twice.
    """
    raw, proc = cfg["dirs"]["raw"], cfg["dirs"]["processed"]
    parts_dir = proc / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    files = {s: v for s, v in manifest(raw).items() if kind_of(s, cfg["kinds"]) == "parent"
             and (not only or s in only)}
    todo, stale = [], []
    for stem, (src, md5) in sorted(files.items()):
        dst = parts_dir / f"{stem}.parquet"
        if not dst.exists():
            todo.append((src, dst, md5))
        elif stamp_of(dst).get("source_md5") != md5:
            stale.append(dst)
    refuse_stale(stale)
    run_pool(parse_part, todo, cfg["parse"]["workers"], "parent parts")

    out = proc / "parent_G18.parquet"
    out.mkdir(exist_ok=True)
    linked = [p.stem for p in out.glob("*.parquet")]
    rng = lambda s: query_range(adql_of(cfg, s), "random_index")
    for stem in sorted(s for s in files if s not in linked):
        lo, hi = rng(stem)
        clash = [o for o in linked if (lambda a, b: a < hi and lo < b)(*rng(o))]
        if clash:
            print(f"  {stem}: not linked, {clash[0]} already covers its rows", flush=True)
            continue
        (out / f"{stem}.parquet").symlink_to(Path("..") / "parts" / f"{stem}.parquet")
        linked.append(stem)


# ---------------------------------------------------------------------------------------------------------------
# Stage: derived

def corrected_astrometry(t, cfg):
    """(parallax, pmra, pmdec) after the zero-point and the SSB glide, as float64 numpy."""
    get = lambda c: t[c].to_numpy(zero_copy_only=False).astype(np.float64)
    plx, pmra, pmdec = get("parallax"), get("pmra"), get("pmdec")
    zp = cfg["corrections"]["zero_point"]
    if zp == "tentative_parallax_bias":
        plx = plx - get("tentative_parallax_bias")
    elif zp != "none":
        plx = plx - float(zp)
    gl = cfg["corrections"].get("glide")
    if gl:
        dra, ddec = ssb_glide(get("ra"), get("dec"), gl["amplitude_uas_yr"] / 1000.0, gl["ra_deg"], gl["dec_deg"])
        pmra, pmdec = pmra - dra, pmdec - ddec
    return plx, pmra, pmdec


def giant_flag(bp_rp0, M_G0, g):
    """GDR3's polygon: (BP-RP)_0 > colour_min and M_G0 < intercept + slope (BP-RP)_0."""
    with np.errstate(invalid="ignore"):
        return (bp_rp0 > g["colour_min"]) & (M_G0 < g["intercept"] + g["slope"] * bp_rp0)


QUALITY_INPUTS = ["source_id", "ra", "dec", "parallax", "pmra", "pmdec", "tentative_parallax_bias", "g", "bp", "rp",
                  "rv", "unreliable_astrometry", "astrometry_origin", "external_apparent_grvs", "ruwe", "blended",
                  "ipd_frac_multi_peak"]


def quality_flags(t, cfg, plx, pmra):
    """The quality cuts as one named boolean column each (True = passes).

    `quality` is the AND of the cuts the parent shares with the sample (astrometry, photometry, reliability,
    origin); `in_rv_sample` adds a valid RV and the G_ext_RVS limit. The training sample draws from `in_rv_sample`.
    """
    q = cfg["quality"]
    arr = lambda c: t[c].to_numpy(zero_copy_only=False)
    flags = {
        "q_astrometry": np.isfinite(plx) & np.isfinite(pmra),
        "q_photometry": np.isfinite(arr("g")) & np.isfinite(arr("bp")) & np.isfinite(arr("rp")),
    }
    if q.get("unreliable_astrometry_not_true"):
        flags["q_reliable"] = ~pc.fill_null(t["unreliable_astrometry"], False).to_numpy(zero_copy_only=False)
    if q.get("astrometry_origin") is not None:
        flags["q_origin"] = np.isin(arr("astrometry_origin").astype(str), q["astrometry_origin"])
    if q.get("ruwe_max") is not None:
        with np.errstate(invalid="ignore"):
            flags["q_ruwe"] = arr("ruwe") < q["ruwe_max"]
    if q.get("blended_not_true"):      # an integer flag in DR4: null and 0 pass
        flags["q_blended"] = pc.fill_null(t["blended"], 0).to_numpy(zero_copy_only=False) == 0
    if q.get("ipd_frac_multi_peak_max") is not None:
        flags["q_ipd"] = pc.fill_null(t["ipd_frac_multi_peak"], 0).to_numpy(zero_copy_only=False) \
            <= q["ipd_frac_multi_peak_max"]
    flags["quality"] = np.logical_and.reduce(list(flags.values()))
    rv_cuts = [np.isfinite(arr("rv"))]
    if q.get("grvs_max") is not None:
        with np.errstate(invalid="ignore"):
            flags["q_grvs"] = arr("external_apparent_grvs") <= q["grvs_max"]
        rv_cuts.append(flags["q_grvs"])
    flags["in_rv_sample"] = flags["quality"] & np.logical_and.reduce(rv_cuts)
    return flags


def oc_member_counts(cfg, members, match):
    """Members of each OC with a quality row in the whole RV sample (GDR3 counted its `has_vr` stars)."""
    proc = cfg["dirs"]["processed"]
    oc = members.filter(pc.equal(members["kind"], CLUSTER_OC))
    ids = oc["dr3_source_id"].to_numpy()
    order = np.argsort(ids)
    ids, names = ids[order], oc["name"].to_numpy(zero_copy_only=False)[order]
    prob = oc["prob"].to_numpy()[order]
    counts = {}
    for p in sorted((proc / "rv.parquet").glob("*.parquet")):
        t = pq.read_table(p, columns=QUALITY_INPUTS)
        plx, pmra, _ = corrected_astrometry(t, cfg)
        keep = quality_flags(t, cfg, plx, pmra)["in_rv_sample"]
        idx = dr3_lookup(ids, dr3_ids(t["source_id"].to_numpy(), match))
        hit = keep & (idx >= 0)
        hit[hit] &= prob[idx[hit]] > cfg["clusters"]["prob_min"]
        for n, c in zip(*np.unique(names[idx[hit]], return_counts=True)):
            counts[n] = counts.get(n, 0) + int(c)
    return counts


def cluster_index(members, oc_counts, cfg):
    """(sorted DR3 ids, in_cluster codes, cluster distances) of the members to flag.

    GDR3's rules: OCs with CMDCl50 > 0.5 and CST > 5
    (`cluster_lookup`), r50 <= 50 pc and >= 20 members in the RV sample; every GC; membership probability > 0.5.
    GDR3 also dropped OCs past 4.0 kpc, its sample radius. That rule waits for the final stage
    (`cluster_removed`), so it can follow r_end without a new derived stage; derived keeps each OC's distance.
    """
    c = cfg["clusters"]
    col = lambda k: members[k].to_numpy(zero_copy_only=False)
    ids, kind, prob, name, dist, r50 = (col(k) for k in ("dr3_source_id", "kind", "prob", "name", "dist_kpc",
                                                          "r50_pc"))
    uniq, inv = np.unique(name, return_inverse=True)
    rv_members = np.array([oc_counts.get(n, 0) for n in uniq])[inv]
    with np.errstate(invalid="ignore"):
        oc_ok = (kind == CLUSTER_OC) & (r50 <= c["oc"]["max_r50_pc"]) & (rv_members >= c["oc"]["min_rv_members"])
    use = (prob > c["prob_min"]) & (oc_ok | ((kind == CLUSTER_GC) & bool(c.get("gc", True))))
    ids, codes, dist = ids[use], kind[use], dist[use]
    order = np.argsort(ids, kind="stable")
    ids, codes, dist = ids[order], codes[order], dist[order]
    first = np.r_[True, ids[1:] != ids[:-1]]     # a star listed twice keeps its first entry
    return ids[first], codes[first], dist[first]


def cluster_flags(dr3_id, index):
    """(in_cluster code, the cluster's distance in kpc) per star: 0 and NaN for none, NaN for a GC."""
    ids, codes, dist = index
    idx = dr3_lookup(ids, dr3_id)
    hit, j = idx >= 0, np.maximum(idx, 0)
    return (np.where(hit, codes[j], 0).astype(np.int8),
            np.where(hit, dist[j], np.nan).astype(np.float32))


def cluster_removed(d, cfg):
    """The rows the sample drops as cluster members: every GC member, and OC members within oc.max_dist_kpc."""
    code = d["in_cluster"].to_numpy()
    with np.errstate(invalid="ignore"):
        near = d["cluster_dist_kpc"].to_numpy() <= cfg["clusters"]["oc"]["max_dist_kpc"]
    return (code == CLUSTER_GC) | ((code == CLUSTER_OC) & near)


def derive_part(t, cfg, xp, clusters, match):
    """The derived columns of one parsed part (rv or parent), row-aligned with it."""
    sid = t["source_id"].to_numpy()
    dr3 = dr3_ids(sid, match)
    plx, pmra, pmdec = corrected_astrometry(t, cfg)
    with np.errstate(divide="ignore", invalid="ignore"):
        dist = np.where(plx > 0, 1.0 / plx, np.nan)
    out = {"source_id": sid, "dr3_source_id": dr3,
           "parallax_corr": plx, "pmra_corr": pmra, "pmdec_corr": pmdec, "dist": dist}

    # Extinction: Zhang's XP values through the DR3 match, else the 3D map at the corrected distance (GDR3's rule).
    xp_ids, xp_vals = xp
    i = dr3_lookup(xp_ids, dr3)
    has_xp = i >= 0
    r = cfg["extinction"]["ratios"]
    E = zhang_E(t["l"].to_numpy(), t["b"].to_numpy(), dist, cfg["paths"]["zhang_map"])
    A = np.stack([r["A_G"] * E, r["A_BP"] * E, r["A_RP"] * E], 1).astype(np.float32)
    E = E.astype(np.float32)
    E[has_xp] = xp_vals[i[has_xp], 0]
    A[has_xp] = xp_vals[i[has_xp], 1:]
    g, bp, rp = (t[c].to_numpy(zero_copy_only=False) for c in ("g", "bp", "rp"))
    bp_rp0 = (bp - A[:, 1]) - (rp - A[:, 2])
    with np.errstate(divide="ignore", invalid="ignore"):
        M_G0 = g - A[:, 0] + 5 * np.log10(np.where(plx > 0, plx, np.nan)) - 10
    in_cluster, cluster_dist = cluster_flags(dr3, clusters)
    out.update(E=E, A_G=A[:, 0], A_BP=A[:, 1], A_RP=A[:, 2],
               ext_origin=np.where(has_xp, EXT_XP, EXT_MAP).astype(np.int8),
               bp_rp0=bp_rp0.astype(np.float32), M_G0=M_G0.astype(np.float32),
               is_giant=giant_flag(bp_rp0, M_G0, cfg["extinction"]["giant"]),
               in_cluster=in_cluster, cluster_dist_kpc=cluster_dist)
    out.update(quality_flags(t, cfg, plx, pmra))

    if "rv" in t.column_names:   # heliocentric Galactic, kpc and km/s, where the parallax is positive
        astro = np.column_stack([t["ra"].to_numpy(), t["dec"].to_numpy(), plx, pmra, pmdec,
                                 t["rv"].to_numpy(zero_copy_only=False)])
        X = astrometry.astrometry_to_galcart(astro).astype(np.float32)
        X[~(plx > 0)] = np.nan
        out.update(zip(("x", "y", "z", "vx", "vy", "vz"), X.T))
    return pa.table(out)


def stage_derived(cfg, only=None, partial=False):
    proc = cfg["dirs"]["processed"]
    rv_parts = sorted((proc / "rv.parquet").glob("*.parquet"))
    complete = rv_complete(cfg)
    match = dr3_match(cfg, workers=0)
    if not (complete and match is not None) and not partial:
        raise SystemExit(f"{len(rv_parts)} rv files processed, the whole RV sample {'is' if complete else 'is not'} "
                         f"in, the DR3 match {'is' if match is not None else 'is not'} built. The OC member counts "
                         "need the whole sample and every DR3 list needs the match: rerun `processed` first. "
                         "--partial runs anyway (into a scratch --derived-out).")
    if match is None:
        print("no DR3 match yet: matching by equal source_id, which --partial allows and the real stage does not",
              flush=True)
    out_root = Path(cfg["derived_out"]) if cfg.get("derived_out") else proc.parent / "derived"
    xp, members = zhang_xp_lookup(cfg), cluster_lookup(cfg)
    counts = oc_member_counts(cfg, members, match)
    clusters = cluster_index(members, counts, cfg)
    stamp = {"rv_files": len(rv_parts), "rv_complete": complete, "dr3_match": match is not None,
             "config": cfg["config_file"]}
    for kind, src_dir in (("rv", proc / "rv.parquet"), ("parent", proc / "parent_G18.parquet")):
        dst_dir = out_root / src_dir.name
        dst_dir.mkdir(parents=True, exist_ok=True)
        for p in sorted(src_dir.glob("*.parquet")):
            if only and p.stem not in only:
                continue
            dst = dst_dir / p.name
            if dst.exists():
                continue
            t = derive_part(pq.read_table(p), cfg, xp, clusters, match)
            pq.write_table(t.replace_schema_metadata({"stamp": json.dumps(stamp)}), dst.with_suffix(".partial"))
            dst.with_suffix(".partial").rename(dst)
            print(f"  derived {kind} {p.stem}: {len(t):,} rows, {int(np.sum(t['is_giant']))} giants", flush=True)
    utils.write_metadata({"stage": "derived", **stamp, "oc_rv_member_counts": counts}, out_root / "metadata.json")


# ---------------------------------------------------------------------------------------------------------------
# The sample files

def taper_weight(r, r_out, scale, offset):
    """1 inside r_out, then utils.exponential_taper of the excess: GDR3's padding weight."""
    return utils.exponential_taper(np.maximum(np.asarray(r, float) - r_out, 0.0), scale=scale, offset=offset)


def thin_and_permute(weight, keep, min_weight, thin_seed, perm_seed):
    """GDR3's order of operations: thin the taper tail over every candidate row, then select, then permute.

    The thinning draw spans all candidates (before `keep`), so the same seed reproduces the same survivors.
    Returns the kept row indices, in permuted order, and their weights.
    """
    w = utils.cap_weight(weight, min_weight=min_weight, rng_seed=thin_seed) * keep
    rows = np.flatnonzero(w > 0)
    perm = np.random.default_rng(perm_seed).permutation(len(rows))
    return rows[perm], w[rows[perm]]


def write_sample(path, eta, weights, eta_attrs, datasets=None, file_attrs=None, theta=None):
    """A training file in the layout of GDR3's sph_4000pc_feh.h5. Refuses to overwrite.

    theta: optional (values, errors, names), written as `theta` and `theta_err` (utils.save_theta).
    """
    with h5py.File(path, "x") as f:
        if theta is not None:
            utils.save_theta(f, theta[0], theta[2])
            utils.save_theta(f, theta[1], theta[2], key="theta_err")
        f.create_dataset("eta", data=eta, compression="gzip", chunks=True)
        f["eta"].attrs.update(eta_attrs)
        f.create_dataset("weights", data=weights)
        for k, v in (datasets or {}).items():
            f.create_dataset(k, data=v, compression="gzip", chunks=True)
        f.attrs.update({"V_UNIT_kms": astrometry.V_UNIT, "astrom_cols": ",".join(astrometry.COLS),
                        **(file_attrs or {})})


def astrometry_block(t, d):
    """astrom (ra, dec, corrected ϖ, corrected μ, rv), astrom_errors (ra/dec errors in deg), astrom_corr (10)."""
    get = lambda tab, c: tab[c].to_numpy(zero_copy_only=False).astype(np.float64)
    astrom = np.column_stack([get(t, "ra"), get(t, "dec"), get(d, "parallax_corr"), get(d, "pmra_corr"),
                              get(d, "pmdec_corr"), get(t, "rv")])
    err = np.column_stack([get(t, "ra_error") / MAS_PER_DEG, get(t, "dec_error") / MAS_PER_DEG,
                           get(t, "parallax_error"), get(t, "pmra_error"), get(t, "pmdec_error"),
                           get(t, "rv_error")])
    corr = np.column_stack([get(t, c) for c in CORR_COLS]).astype(np.float32)
    return astrom, err, corr


def read_parts(cfg, columns, derived_columns, keep=None):
    """Concatenate the processed and derived rv parts, optionally row-filtered per part by keep(t, d)."""
    proc = cfg["dirs"]["processed"]
    der = Path(cfg["derived_out"]) if cfg.get("derived_out") else proc.parent / "derived"
    ts, ds = [], []
    for p in sorted((proc / "rv.parquet").glob("*.parquet"), key=first_source_id):
        t = pq.read_table(p, columns=columns)
        d = pq.read_table(der / "rv.parquet" / p.name, columns=derived_columns)
        if keep is not None:
            m = pa.array(keep(t, d))
            t, d = t.filter(m), d.filter(m)
        ts.append(t)
        ds.append(d)
    return pa.concat_tables(ts), pa.concat_tables(ds)


ASTRO_COLS = ["source_id", "ra", "dec", "rv", "ra_error", "dec_error", "parallax_error", "pmra_error",
              "pmdec_error", "rv_error", *CORR_COLS, "g", "bp", "rp", "mh"]


# ---------------------------------------------------------------------------------------------------------------
# Stage: control

def stage_control(cfg):
    """GDR3's rows with DR4's measurements: final/<control.output>, rows in the DR3 file's order."""
    c = cfg["control"]
    dst = cfg["dirs"]["final"] / c["output"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(cfg["paths"]["control_dr3_sample"], "r") as f:
        dr3_ids, dr3_w = f["source_id"][:].astype(np.int64), f["weights"][:]
        dr3_eta_attrs = dict(f["eta"].attrs)
    order = np.argsort(dr3_ids)
    want = dr3_ids[order]

    def keep(t, d):
        return dr3_lookup(want, d["dr3_source_id"].to_numpy()) >= 0

    t, d = read_parts(cfg, ASTRO_COLS, ["source_id", "dr3_source_id", "parallax_corr", "pmra_corr", "pmdec_corr",
                                        "dist", "in_rv_sample", "is_giant", "in_cluster", "cluster_dist_kpc", "E"],
                      keep)
    sid = t["source_id"].to_numpy()
    # Each DR3 row takes the DR4 star matched to it. Two DR4 stars matched to one DR3 star (a split): the one that
    # kept the id, else the first.
    j = dr3_lookup(want, d["dr3_source_id"].to_numpy())
    row_of = np.full(len(want), -1)
    split = 0
    for r in np.argsort(sid != want[j], kind="stable"):      # equal-id rows first
        if row_of[j[r]] < 0:
            row_of[j[r]] = r
        else:
            split += 1
    row_of = row_of[np.argsort(order)]          # back to the DR3 file's row order

    matched = row_of >= 0
    plx = np.full(len(dr3_ids), np.nan)
    plx[matched] = d["parallax_corr"].to_numpy()[row_of[matched]]
    ok = matched & (plx > 0)
    counts = {"dr3_rows": int(len(dr3_ids)), "no_dr4_rv_match": int((~matched).sum()), "dr4_split_rows": split,
              "parallax_corr_nonpositive_or_null": int((matched & ~(plx > 0)).sum()), "kept": int(ok.sum())}
    rows = row_of[ok]
    tt, dd = t.take(pa.array(rows)), d.take(pa.array(rows))
    astrom, err, corr = astrometry_block(tt, dd)
    eta = astrometry.astrometry_to_eta(astrom)
    flags = {k: dd[k].to_numpy() for k in ("in_rv_sample", "is_giant", "in_cluster")}
    counts.update({"kept_failing_dr4_quality": int((~flags["in_rv_sample"]).sum()),
                   "kept_not_giant_in_dr4": int((~flags["is_giant"]).sum()),
                   "kept_in_dr4_cluster": int(cluster_removed(dd, cfg).sum())})
    phot = np.column_stack([tt[c].to_numpy(zero_copy_only=False) for c in ("g", "rp")]).astype(np.float32)
    phot = np.column_stack([phot[:, 0], phot[:, 0] - phot[:, 1], dd["E"].to_numpy()]).astype(np.float32)
    write_sample(dst, eta, dr3_w[ok], dr3_eta_attrs,
                 datasets={"astrom": astrom, "astrom_errors": err, "astrom_corr": corr, "source_id": sid[rows],
                           "dr3_source_id": dr3_ids[ok], "dr3_row": np.flatnonzero(ok),
                           "phot": phot, **{f"dr4_{k}": v for k, v in flags.items()}},
                 file_attrs={"counts": json.dumps(counts), "phot_cols": "g,g_rp,E"})
    lost = ~ok
    with h5py.File(cfg["paths"]["control_dr3_sample"], "r") as f:
        r_lost = np.linalg.norm(f["eta"][:, :3][lost], axis=1) if lost.any() else np.array([])
    utils.write_metadata({"stage": "control", "output": str(dst), "counts": counts,
                          "dr3_sample": str(cfg["paths"]["control_dr3_sample"]),
                          "lost_r_quantiles_kpc": np.quantile(r_lost, [0.1, 0.5, 0.9]).tolist() if lost.any()
                          else None, "config": cfg["config_file"]}, dst.with_suffix(".metadata.json"))
    print(json.dumps(counts, indent=1))


# ---------------------------------------------------------------------------------------------------------------
# Stage: final

def parallax_keep(plx, R, beta):
    """p_in: the probability that a star with observed parallax plx (mas) is in a sample of radius R (kpc).

    A smooth edge in the observed parallax, the same in every direction: 1/2 at plx = 1/R, width beta/R in parallax.
    """
    from scipy.special import ndtr
    return ndtr((np.asarray(plx, float) * R - 1.0) / beta)


def keep_probability(plx_true, sigma_plx, R, beta):
    """P_keep: the probability that a star with true parallax plx_true and error sigma_plx survives `parallax_keep`.

    The Gaussian error convolved with the probit edge is again a probit. EM's M-step weights each draw by its inverse.
    """
    from scipy.special import ndtr
    c = 1.0 / R
    return ndtr((np.asarray(plx_true, float) - c) / np.sqrt(np.asarray(sigma_plx, float) ** 2 + (beta * c) ** 2))


def keep_sigma_plx(f):
    """The parallax error the sample's edge acted on, per row of the open training file `f`.

    It is the catalogue's own error, except in a noise-added realisation (`deeppot.realisations`), whose
    `astrom_errors` are inflated for EM's likelihood while its stars were kept on the original measurement: there
    `parallax_keep_sigma` holds the original error, and P_keep must use it.
    """
    return f["parallax_keep_sigma"][:] if "parallax_keep_sigma" in f else f["astrom_errors"][:, 2]


def parent_rows(eta, attrs, sigma_plx=None, cap=10.0, seed=0):
    """Row indices that make a kept sample stand for the population before `parallax_keep`.

    An EM run with `mstep.keep_weights` weights each draw by min(1/P_keep, cap), so its flow models every star,
    not the kept ones, and the sample it must be compared with is the kept rows weighted the same way. Each row's
    parallax is 1/d of its own position. Rows at observed coordinates (`sigma_plx` None) are weighted by
    min(1/p_in, cap): the population before the edge, still blurred. Rows at true coordinates are weighted by
    min(1/P_keep, cap) with their stars' parallax errors, as the M-step weights its draws. The weights are applied by
    drawing len(eta) rows with replacement in proportion to them, so every figure that bins unweighted rows can take
    the result unchanged; repeats add noise in proportion to the spread of the weights, little where P is near 1.
    Returns (indices, summary of the weights).
    """
    R, beta = float(attrs["parallax_keep_R_kpc"]), float(attrs["parallax_keep_beta"])
    plx = 1.0 / np.linalg.norm(np.asarray(eta)[:, :3], axis=1)
    p = parallax_keep(plx, R, beta) if sigma_plx is None else keep_probability(plx, sigma_plx, R, beta)
    w = 1.0 / np.maximum(p, 1.0 / cap)
    rows = np.random.default_rng(seed).choice(len(w), size=len(w), p=w / w.sum())
    return rows, {"weight": "1/p_in" if sigma_plx is None else "1/P_keep", "cap": float(cap),
                  "mean": float(w.mean()), "capped_frac": float(np.mean(p < 1.0 / cap)),
                  "n_eff_frac": float(w.sum() ** 2 / (w ** 2).sum() / len(w))}


@functools.lru_cache(maxsize=2)
def escape_speed_grid(potential):
    """(v_esc(R, z) interpolator in km/s, r0 in kpc) of a reference potential: v_esc = sqrt(−2Φ), Φ → 0 at infinity.

    MilkyWayPotential2022's NFW halo never truncates, so its v_esc is an upper bound and a cut on it is conservative.
    Evaluated on the CPU, so the cut does not depend on the machine.
    """
    import jax
    from scipy.interpolate import RegularGridInterpolator
    from deeppot.milkyway.reference_potentials import MWReferencePotential
    pot = MWReferencePotential(potential)
    R = np.r_[np.linspace(0.05, 40, 400), np.linspace(42, 250, 105)]
    z = np.r_[-np.linspace(250, 32, 110), np.linspace(-30, 30, 301), np.linspace(32, 250, 110)]
    RR, ZZ = np.meshgrid(R, z, indexing="ij")
    q = np.stack([pot.r0 - RR.ravel(), 0 * RR.ravel(), ZZ.ravel()], 1)
    with jax.default_device(jax.devices("cpu")[0]):
        phi = np.asarray(jax.vmap(pot)(q)).reshape(RR.shape)
    return RegularGridInterpolator((R, z), 100.0 * np.sqrt(-2 * phi), bounds_error=False, fill_value=None), pot.r0


def sep_deg(l0, b0, l, b):
    """Great-circle separation in degrees; every argument in degrees."""
    l0, b0, l, b = map(np.deg2rad, (l0, b0, l, b))
    c = np.sin(b0) * np.sin(b) + np.cos(b0) * np.cos(b) * np.cos(l - l0)
    return np.rad2deg(np.arccos(np.clip(c, -1, 1)))


def final_cuts(t, d, cfg):
    """{rule: rows it cuts}: the cuts the final stage applies after the draw, so the draw keeps its seed's rows.

    From build.yaml's `cuts`:
    - `rv_abs_max_kms`: |V_R| above it, where spurious RVs dominate (Sartoretti App. E).
    - `unbound_at_plx`: the Galactocentric speed at 1/ϖ, |v + v_sun|, above the potential's escape speed there.
    - `windows`: objects with no member list (the LMC, SMC, Sgr core), measured by checks/removal_window.py and frozen.
      A row is in a window inside the sky cone, in the parallax band |ϖ − ϖ₀| < k (σ_ϖ² + depth² + floor²)^½, and
      within k σ of the window's centre in proper motion (an ellipse) and in V_R.
    From `clusters.oc.include`: the HR24 members (prob > clusters.prob_min) of OCs that `cluster_lookup`'s CMDCl50
    rule skips, matched by DR3 id.
    t: processed columns l, b, rv, parallax_error; d: derived dr3_source_id, parallax_corr, pm*_corr, x..vz.
    """
    c = cfg.get("cuts") or {}
    col = lambda tab, k: tab[k].to_numpy(zero_copy_only=False)
    out = {}
    if c.get("rv_abs_max_kms") is not None:
        with np.errstate(invalid="ignore"):
            out["rv_abs_max"] = np.abs(col(t, "rv")) > c["rv_abs_max_kms"]
    if c.get("unbound_at_plx"):
        u = c["unbound_at_plx"]
        X = np.stack([col(d, k) for k in ("x", "y", "z")], 1).astype(np.float64)
        V = np.stack([col(d, k) for k in ("vx", "vy", "vz")], 1).astype(np.float64)
        vesc, r0 = escape_speed_grid(u["potential"])
        with np.errstate(invalid="ignore"):
            out["unbound_at_plx"] = (np.linalg.norm(V + np.asarray(u["v_sun_kms"], float), axis=1) >
                                     vesc(np.stack([np.hypot(r0 - X[:, 0], X[:, 1]), X[:, 2]], 1)))
    if c.get("windows"):
        k, floor = float(c["window_k"]), float(c["window_plx_floor_mas"])
        l, b, rv, plx, sig = (col(t, "l"), col(t, "b"), col(t, "rv"), col(d, "parallax_corr"),
                              col(t, "parallax_error"))
        pmra, pmdec = col(d, "pmra_corr"), col(d, "pmdec_corr")
        for name, w in c["windows"].items():
            with np.errstate(invalid="ignore"):
                band = np.abs(plx - w["plx"]) < k * np.sqrt(sig ** 2 + w["depth"] ** 2 + floor ** 2)
                pm = np.hypot((pmra - w["pm"][0]) / w["pm_sigma"][0], (pmdec - w["pm"][1]) / w["pm_sigma"][1]) < k
                out[f"window_{name}"] = ((sep_deg(w["l"], w["b"], l, b) < w["radius_deg"]) & band & pm &
                                         (np.abs(rv - w["rv"]) < k * w["rv_sigma"]))
    include = cfg["clusters"]["oc"].get("include") or []
    if include:
        from astropy.io import fits
        m = fits.getdata(Path(cfg["paths"]["hunt24"]) / "members.fits", ext=1)
        names = np.char.strip(m["Name"].astype(str))
        unknown = sorted(set(include) - set(names))
        assert not unknown, f"clusters.oc.include: not in HR24's members.fits: {unknown}"
        ids = m["GaiaDR3"][np.isin(names, include) & (m["Prob"] > cfg["clusters"]["prob_min"])].astype(np.int64)
        dr3 = col(d, "dr3_source_id")
        out["clusters_oc_include"] = np.isin(dr3, ids) & (dr3 > 0)
    return out


def stage_final(cfg):
    """The training sample, final/<sample.output>: every row kept with probability p_in, then `final_cuts`; weight 1."""
    s = cfg["sample"]
    missing = [k for k in ("R_kpc", "beta", "volume_r_out") if s.get(k) is None]
    if missing:
        raise SystemExit(f"build.yaml sample: {missing} not decided yet")
    dst = cfg["dirs"]["final"] / s["output"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    R, beta = float(s["R_kpc"]), float(s["beta"])
    plx_min = (1.0 - 6.0 * beta) / R           # p_in < 1e-9 below

    def candidate(t, d):   # the rows before the giant and cluster selection: the thinning draw spans all of them
        with np.errstate(invalid="ignore"):
            return d["in_rv_sample"].to_numpy() & (d["parallax_corr"].to_numpy() > plx_min)

    t, d = read_parts(cfg, ASTRO_COLS + ["l", "b"],
                      ["source_id", "dr3_source_id", "parallax_corr", "pmra_corr", "pmdec_corr", "dist",
                       "in_rv_sample", "is_giant", "in_cluster", "cluster_dist_kpc", "E",
                       "x", "y", "z", "vx", "vy", "vz"], candidate)
    # The parts are source_id ranges, each sorted, so the rows are in source_id order: the seeds see a fixed order.
    assert np.all(np.diff(t["source_id"].to_numpy()) > 0), "rows not in source_id order"
    p_in = parallax_keep(d["parallax_corr"].to_numpy(), R, beta)
    drawn = np.random.default_rng(s["thin_seed"]).random(len(p_in)) < p_in
    pre = np.flatnonzero(drawn & d["is_giant"].to_numpy() & ~cluster_removed(d, cfg))
    cuts = final_cuts(t.take(pa.array(pre)), d.take(pa.array(pre)), cfg)
    cut = np.logical_or.reduce(list(cuts.values())) if cuts else np.zeros(len(pre), bool)
    rows = pre[~cut]
    rows = rows[np.random.default_rng(s["perm_seed"]).permutation(len(rows))]
    tt, dd = t.take(pa.array(rows)), d.take(pa.array(rows))
    astrom, err, corr = astrometry_block(tt, dd)
    g, rp = (tt[c].to_numpy(zero_copy_only=False) for c in ("g", "rp"))
    phot = np.column_stack([g, g - rp, dd["E"].to_numpy()]).astype(np.float32)
    mh = tt["mh"].to_numpy(zero_copy_only=False)
    write_sample(dst, astrometry.astrometry_to_eta(astrom), np.ones(len(rows)),
                 {"volume_type": "sphere", "r_out": float(s["volume_r_out"]), "spatial_unit": "kpc",
                  "velocity_unit": "km/cs"},
                 datasets={"astrom": astrom, "astrom_errors": err, "astrom_corr": corr,
                           "source_id": tt["source_id"].to_numpy(), "phot": phot},
                 file_attrs={"phot_cols": "g,g_rp,E", "build": json.dumps(s),
                             "parallax_keep_R_kpc": R, "parallax_keep_beta": beta,
                             "cuts": json.dumps({"cuts": cfg.get("cuts"),
                                                 "clusters_oc_include": cfg["clusters"]["oc"].get("include")})},
                 theta=(mh, np.full_like(mh, np.nan), ["mh"]))
    giant = d["is_giant"].to_numpy() & ~cluster_removed(d, cfg)
    counts = {"candidates": len(p_in), "giants_outside_clusters": int(giant.sum()),
              "expected_kept": float(p_in[giant].sum()), "drawn_giants_outside_clusters": len(pre),
              "cut_by_rule": {k: int(v.sum()) for k, v in cuts.items()}, "cut": int(cut.sum()), "kept": len(rows)}
    utils.write_metadata({"stage": "final", "output": str(dst), "counts": counts, "sample": s,
                          "cuts": cfg.get("cuts"), "clusters": cfg["clusters"],
                          "config": cfg["config_file"]}, dst.with_suffix(".metadata.json"))
    print(json.dumps(counts, indent=1))


# ---------------------------------------------------------------------------------------------------------------
# Stage: gdr3-check

GDR3_CHECK = dict(r_out=4.0, offset=0.2, scale=0.4, min_weight=0.1, thin_seed=102, perm_seed=43)


def gdr3_check(catalogue, reference, ids_reference=None, settings=GDR3_CHECK):
    """Rebuild GDR3's sph_4000pc.h5 from gdr3_all_v1.fits with this module's sample code, and compare.

    The recipe: the `has_vr_slack` rows in file order; the taper on the catalogue's `r`;
    cap_weight with seed 102 over all those rows, before the giant cut; then `is_giant`; then a seed-43 permutation.
    Asserts the weights bit for bit and eta to 1e-12, and, given `ids_reference` (a file with GDR3's rows and their
    `source_id`, such as sph_4000pc_feh.h5), the id order. Returns the largest |eta| difference.
    """
    from astropy.io import fits

    with fits.open(catalogue, memmap=True) as h:
        d = h[1].data
        slack = np.asarray(d["has_vr_slack"], bool)
        cols = {c: np.asarray(d[c][slack], np.float64) for c in
                ("ra", "dec", "parallax", "pmra", "pmdec", "radial_velocity", "r")}
        giant = np.asarray(d["is_giant"][slack], bool)
        sid = np.asarray(d["source_id"][slack], np.int64)
    s = settings
    w0 = taper_weight(cols["r"], s["r_out"], s["scale"], s["offset"])
    rows, w = thin_and_permute(w0, giant, s["min_weight"], s["thin_seed"], s["perm_seed"])
    astro = np.column_stack([cols[c][rows] for c in ("ra", "dec", "parallax", "pmra", "pmdec", "radial_velocity")])
    eta = astrometry.astrometry_to_eta(astro)
    with h5py.File(reference, "r") as f:
        ref_eta, ref_w = f["eta"][:], f["weights"][:]
    assert len(rows) == len(ref_w), f"{len(rows):,} rows against {len(ref_w):,}"
    assert np.array_equal(w, ref_w), "weights differ"
    diff = float(np.max(np.abs(eta - ref_eta)))
    assert diff < 1e-12, f"eta differs by {diff:.3g}"
    ids = "not checked"
    if ids_reference is not None:
        with h5py.File(ids_reference, "r") as f:
            assert np.array_equal(sid[rows], f["source_id"][:]), "source_id order differs"
        ids = "identical"
    print(f"gdr3-check: {len(rows):,} rows; weights identical; source_id order {ids}; max |eta - ref| = {diff:.2e}")
    return diff


# ---------------------------------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stage", choices=["processed", "derived", "control", "final", "gdr3-check"])
    ap.add_argument("--config", help="build.yaml")
    ap.add_argument("--only", nargs="*", help="part stems to restrict to (processed, derived)")
    ap.add_argument("--partial", action="store_true", help="derived: run before every rv part is in")
    ap.add_argument("--derived-out", help="derived: write here instead of <data>/derived (for a partial run)")
    ap.add_argument("--catalogue", help="gdr3-check: gdr3_all_v1.fits")
    ap.add_argument("--reference", help="gdr3-check: sph_4000pc.h5")
    ap.add_argument("--ids-reference", help="gdr3-check: a file of GDR3's rows with source_id (sph_4000pc_feh.h5)")
    a = ap.parse_args(argv)
    if a.stage == "gdr3-check":
        gdr3_check(a.catalogue, a.reference, a.ids_reference)
        return
    cfg = load_config(a.config)
    if a.derived_out:
        cfg["derived_out"] = a.derived_out
    {"processed": lambda: stage_processed(cfg, a.only),
     "derived": lambda: stage_derived(cfg, a.only, a.partial),
     "control": lambda: stage_control(cfg),
     "final": lambda: stage_final(cfg)}[a.stage]()


if __name__ == "__main__":
    main()
