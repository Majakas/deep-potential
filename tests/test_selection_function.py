"""GDR4 reach and masks (deeppot.milkyway.selection_function), on synthetic inputs at low nside."""
import numpy as np
import pytest

from deeppot.milkyway import selection_function as sf
from deeppot import utils


def test_cell_stat_matches_numpy_quantiles():
    rng = np.random.default_rng(0)
    cell, v = rng.integers(0, 5, 2000), rng.normal(size=2000)
    cell[:10] = -1
    out = sf.cell_stat(cell, v, 6, min_count=10, q=0.3)
    for c in range(5):
        assert out[c] == pytest.approx(np.quantile(v[10:][cell[10:] == c], 0.3))
    assert np.isnan(out[5])                                         # empty cell


def test_sigma_parallax_table_fills_and_continues():
    nside, edges = 1, np.array([10.0, 11.0, 12.0])
    pix = np.r_[np.zeros(40, int), np.ones(5, int)]                 # pixel 1 is sparse in every G bin
    g = np.r_[np.full(20, 10.5), np.full(20, 11.5), np.full(5, 11.5)]
    err = np.r_[np.full(20, 0.01), np.full(20, 0.02), np.full(5, 0.5)]
    tab = sf.sigma_parallax_table(g, err, pix, nside, edges, min_count=10)
    assert tab["table"][0].tolist() == [0.01, 0.02]
    assert tab["table"][1].tolist() == [0.01, 0.02]                 # the all-sky median, not its own 0.5
    assert tab["fill_fraction"] == pytest.approx(22 / 24)
    assert sf.sigma_parallax(tab, np.array([11.0]), 0)[0] == pytest.approx(0.015)
    past = sf.sigma_parallax(tab, np.array([16.0]), 0)[0]
    assert past == pytest.approx(0.02 * sf.esa_parallax_shape(16.0) / sf.esa_parallax_shape(11.5))


def uniform_sigma(nside, s):
    return dict(table=np.full((12 * nside**2, 2), s), g_mid=np.array([0.0, 30.0]), nside=nside, fill_fraction=0.0)


def test_uniform_sigma_gives_the_analytic_reach():
    d = np.arange(0.05, 20, 0.01)
    E = np.zeros((len(d), 12 * 8**2))
    snr = sf.snr_profile(uniform_sigma(4, 0.02), 1.0, d, E)
    np.testing.assert_allclose(snr[:, 0], 1 / (d * 0.02), rtol=1e-6)
    S = np.ones((len(d), 12))
    md, binding = sf.mask(d, snr, S, k=4, S_min=0.5, cap=15.0)
    np.testing.assert_allclose(md, 1 / (4 * 0.02), rtol=1e-4)      # 12.5 kpc, inside the cap
    assert set(binding) == {sf.BINDING.index("predicted_reach")}
    md, binding = sf.mask(d, snr, S, k=4, S_min=0.5, cap=10.0)
    assert np.all(md == 10.0) and set(binding) == {sf.BINDING.index("cap")}
    measured = np.full(12 * 2**2, 9.0)
    md, binding = sf.mask(d, snr, S, k=4, S_min=0.5, cap=15.0, measured=measured)
    assert np.all(md == 9.0) and set(binding) == {sf.BINDING.index("measured_reach")}


def test_the_floor_binds_in_a_dusty_pixel():
    # The RV sample keeps every star brighter than G_ext_RVS 12, in every pixel and colour.
    rng = np.random.default_rng(1)
    n = 1_000_000
    m, c, pix = rng.uniform(4, 16, n), rng.uniform(0.8, 3.0, n), rng.integers(0, 12, n)
    rv = sf.rv_completeness(m, c, pix, m < 12, nside=1)
    assert rv["fill_fraction"] == 0
    lf = dict(M_G0=np.array([0.0]), M_RP0=np.array([-1.0]), bp_rp0=np.array([1.2]))
    ratios = {"A_G": 2.400, "A_RP": 1.853}
    d = np.arange(0.05, 12, 0.005)
    E = np.zeros((len(d), 12 * 8**2))
    E[:, :64] = 0.5                                                 # nside-1 pixel 0
    S = sf.completeness_profile(rv, lf, d, E, ratios, nside_out=2)
    snr = sf.snr_profile(uniform_sigma(4, 1e-4), 0.0, d, E)        # the reach never binds
    md, binding = sf.mask(d, snr, S, k=4, S_min=0.5, cap=11.0)

    def edge(e):   # where the giant's G_ext_RVS reaches 12
        mu = np.linspace(5, 20, 300_001)
        g = sf.grvs(0.0 + mu + 2.400 * e, -1.0 + mu + 1.853 * e)
        return 10 ** (mu[np.argmax(g >= 12)] / 5 + 1) / 1000
    np.testing.assert_allclose(md[64:], edge(0.0), atol=0.01)
    np.testing.assert_allclose(md[:64], edge(0.5), atol=0.01)
    assert md[0] < md[64] and set(binding) == {sf.BINDING.index("floor")}


def test_measured_reach_from_the_giants():
    rng = np.random.default_rng(2)
    dist = rng.uniform(0.1, 6, 50_000)
    l, b = np.full(dist.size, 10.0), np.full(dist.size, 5.0)
    edges = np.arange(0, 8.01, 0.25)
    cell = sf.shell_cells(l, b, dist, nside=4, shell_edges=edges)
    reach = sf.measured_reach(cell, 10 / dist, 4, edges, nside=4)
    assert np.isfinite(reach).sum() == 1
    assert reach[np.isfinite(reach)][0] == pytest.approx(2.625)     # the first shell midpoint past 10/4 kpc


def test_a_few_outliers_do_not_set_the_measured_reach():
    # 70 giants per shell, all at SNR 10, but 2 per shell at SNR 1: a bare 1% quantile would bind in the first shell
    edges = np.arange(0, 8.01, 0.25)
    dist = np.repeat((edges[:-1] + edges[1:]) / 2, 70)
    snr = np.where(np.arange(dist.size) % 70 < 2, 1.0, 10.0)
    cell = sf.shell_cells(np.full(dist.size, 10.0), np.full(dist.size, 5.0), dist, nside=4, shell_edges=edges)
    assert np.all(np.isinf(sf.measured_reach(cell, snr, 4, edges, nside=4, q=0.01)))
    snr[np.arange(dist.size) % 70 < 10] = 1.0                       # 10 of 70: real
    assert np.nanmin(sf.measured_reach(cell, snr, 4, edges, nside=4, q=0.01)) == pytest.approx(0.125)


def test_sample_radii_and_the_effective_margin():
    d_m = np.array([3.0, 4.0])
    assert sf.sample_radii(d_m, 4, 2) == 8.0
    np.testing.assert_allclose(sf.sample_radii(d_m, 4, 3, per_pixel=True), [12.0, 16.0])
    assert sf.effective_margin(4, 4.0, sf.sample_radii(d_m, 4, 2)) == pytest.approx(2.0)
    # a sample built at k_data = 3.5 serves a farther k = 3 mask with a smaller margin
    r_out = sf.sample_radii(4.0, 3.5, 2)
    assert 0 < sf.effective_margin(3, 4.0 * 3.5 / 3, r_out) < 2


def test_write_mask_round_trips(tmp_path):
    rng = np.random.default_rng(3)
    md = rng.uniform(1, 6, 12 * 256**2).astype(np.float32)
    binding = rng.integers(0, 4, md.size)
    path = tmp_path / "mask_snr4.h5"
    sf.write_mask(path, md, binding, k=4, S_min=0.5, q=0.01, sources={"sigma": "abc"})
    got, nside = utils.load_mask(path)
    assert nside == 256 and np.array_equal(got, md)
    eta = np.array([[0.5, 0.0, 0.0], [10.0, 0.0, 0.0]])            # toward l = b = 0: inside, then past every edge
    inside, _ = utils.get_mask_eta(eta, path)
    assert inside.tolist() == [True, False]
    with pytest.raises(FileExistsError):
        sf.write_mask(path, md)
