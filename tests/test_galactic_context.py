"""The published warp in the repo's azimuth, and the shape of the literature tables figures read."""
import numpy as np

from deeppot.milkyway import galactic_context as G


def test_warp_in_right_handed_phi():
    # Tasso et al. 2026, straight line of nodes: phi_T = 180 deg - phi. At R = 12 kpc the amplitude is h12, so a
    # quarter turn ahead of the Sun in rotation (phi = 90 deg, towards l = 90 deg) the plane is up by
    # h12 sin(90 + 8.6 deg) + z_off, and it is down on the opposite side.
    w = G.WARPS['tasso2026']
    up = w['h12']*np.sin(np.deg2rad(98.6))+w['z_off']
    np.testing.assert_allclose(G.warp_height(12., np.pi/2), up, rtol=1e-12)
    np.testing.assert_allclose(G.warp_height(12., 3*np.pi/2, offset=False), -w['h12']*np.sin(np.deg2rad(98.6)), rtol=1e-12)
    assert G.warp_height(12., np.pi/2) > 0 > G.warp_height(12., 3*np.pi/2)
    # The Sun (phi = 180 deg) sits 14.1 pc above the local mid-plane in the paper.
    np.testing.assert_allclose(-G.warp_height(w['r_sun'], np.pi), .0141, atol=3e-4)
    # No warp inside R_w; the twisted model's line of nodes turns only beyond R_t.
    assert G.warp_height(5., 1., offset=False) == 0
    t = G.WARPS['tasso2026_twisted']
    np.testing.assert_allclose(G.warp_height(12., np.pi/2, 'tasso2026_twisted', offset=False), t['h12']*np.sin(np.deg2rad(90-t['lon'])))


def test_literature_tables():
    for curve in G.ROTATION_CURVES.values():
        rows = np.array(curve['rows'])
        low = 150 if curve.get('kind') == 'model' else 200          # a model's curve runs on into the bulge
        assert rows.shape[1] == 4 and np.all(np.diff(rows[:, 0]) > 0) and np.all((rows[:, 1] > low) & (rows[:, 1] < 250))
    for kind in ('bar', 'spiral'):
        for row in G.PATTERN_SPEEDS[kind]:
            assert len(row['values']) == len(row['errs']) and all(0 < v < 70 for v in row['values'])
    assert {row['arm'] for row in G.PATTERN_SPEEDS['arms']} == {'Scutum', 'Sagittarius', 'Local', 'Perseus'}
    assert all(row['quantity'] in ('force', 'surface density') and 0 < row['z'] <= 2 and 40 < row['value'] < 100 for row in G.KZ_LOCAL)
