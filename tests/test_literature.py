"""The literature database: one home, every value with its paper, and the library's own constants equal to it."""
from deeppot import projections, utils
from deeppot.milkyway import galactic_context as G, literature as L


def test_one_home():
    # The old home's names are the database's own objects, not copies that could drift.
    for name in ('ARMS', 'WARPS', 'BAR', 'PATTERN_SPEEDS', 'WARP_PRECESSION', 'ROTATION_CURVES', 'KZ_LOCAL'):
        assert getattr(G, name) is getattr(L, name) and name in L.TABLES
    assert all(t['read'] and t['what'] for t in L.TABLES.values())


def test_every_value_names_its_paper():
    rows = L.rows()
    assert len(rows) >= 120 and {r[0] for r in rows} == set(L.TABLES)
    assert all(label and value for _, label, _, value, _ in rows)
    unreferenced = [r for r in rows if not r[4]]
    assert [(r[0], r[2]) for r in unreferenced] == [('SUN', 'z_sun')]       # the one value whose paper is not on record
    for row in (*L.WARP_PRECESSION, *L.KZ_LOCAL):
        assert len(row['err']) == 2 and min(row['err']) >= 0 and row['ref']
    assert all(row['R'][1] is None or row['R'][1] >= row['R'][0] for row in L.WARP_PRECESSION)


def test_library_defaults_are_the_database():
    assert utils.DEFAULT_Z_SUN == L.SUN['z_sun']['value'] and projections.R0 == L.SUN['r0']['value']
    assert projections.Solar().v_sun == L.SUN['v_gc']['value']
