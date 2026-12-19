import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import matplotlib.patheffects as patheffects
from matplotlib import gridspec

import astropy.units as u

from astropy_healpix import HEALPix
from astropy.wcs import WCS
from astropy.visualization.wcsaxes.frame import EllipticalFrame
from reproject import reproject_from_healpix
from astropy.coordinates import SkyCoord

from scipy.stats import binned_statistic_2d
from matplotlib import colors

from pylab import cm
import math
from pathlib import Path
import matplotlib.ticker as ticker


def plot_2dfunc(
    f, lims=((0, 1), (0, 1)),
    grid_size=256,
    xlabel="$x$",
    ylabel="$y$",
    cax_label=None,
    title=None,
    cmap='viridis',
    ax=None, cax=None,
    cax_orientation="horizontal",
    figsize=(4.2, 4),
    **kwargs
):
    """
    Plots a 2D function f(x, y) over the given limits by evaluating it on a
    uniform grid and displaying the result with imshow.

    Parameters
    ----------
    f : callable
        Function with signature f(x, y) -> z, vectorised over flat arrays.
    lims : ((xmin, xmax), (ymin, ymax))
        Plot limits along each axis.
    grid_size : int
        Number of bins per axis used to sample f. The grid uses bin centers
        from grid_size + 1 linearly-spaced edges.
    cax_label : str, optional
        Label for the colorbar. Falls back to ax.set_title when no colorbar is present.
    ax, cax : optional
        Three modes of operation:
          1. Both None - a new figure with both ax and cax is created, laid out
                         according to cax_orientation.
          2. Only ax   - no colorbar is created. fig is obtained from ax.
          3. ax + cax  - uses the provided axes; cax_orientation is inferred from
                         the cax bounding box and the explicit argument is ignored.
    cax_orientation : {'horizontal', 'vertical'}
        Used in mode 1 to decide the subplot layout (2x1 vs 1x2) and colorbar
        tick placement. Inferred automatically in mode 3.
    **kwargs
        Forwarded to ax.imshow (e.g. vmin, vmax).

    Returns
    -------
    fig, ax, cax, im
        cax is None when operating in mode 2.
    """
    # ------------------------------------------------------------------ #
    # 1.  Resolve limits
    # ------------------------------------------------------------------ #
    (xmin, xmax), (ymin, ymax) = lims

    # ------------------------------------------------------------------ #
    # 2.  Figure / axes setup
    # ------------------------------------------------------------------ #
    if ax is None:
        # Mode 1 - create everything
        if cax_orientation == "vertical":
            fig, axs = plt.subplots(
                1, 2,
                figsize=figsize,
                gridspec_kw={"width_ratios": [4, 0.2]},
                layout="tight",
            )
            ax, cax = axs
        else:  # horizontal (default)
            fig, axs = plt.subplots(
                2, 1,
                figsize=(figsize[1], figsize[0]),
                gridspec_kw={"height_ratios": [0.2, 4]},
                layout="tight",
            )
            cax, ax = axs

    elif cax is None:
        # Mode 2 – caller owns ax, no colorbar
        fig = ax.get_figure()

    else:
        # Mode 3 – caller owns both ax and cax; infer orientation from geometry
        fig = ax.get_figure()
        cax_pos = cax.get_position()
        cax_orientation = (
            "horizontal" if cax_pos.width >= cax_pos.height else "vertical"
        )

    # ------------------------------------------------------------------ #
    # 3.  Evaluate f on a uniform grid of bin centers
    # ------------------------------------------------------------------ #
    x_edges = np.linspace(xmin, xmax, grid_size + 1)
    y_edges = np.linspace(ymin, ymax, grid_size + 1)
    X, Y = np.meshgrid(
        0.5 * (x_edges[1:] + x_edges[:-1]),
        0.5 * (y_edges[1:] + y_edges[:-1]),
    )
    z = np.reshape(f(X.ravel(), Y.ravel()), X.shape)

    # ------------------------------------------------------------------ #
    # 4.  Plot
    # ------------------------------------------------------------------ #
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    im = ax.imshow(
        z,
        origin="lower",
        interpolation="nearest",
        extent=(xmin, xmax, ymin, ymax),
        aspect="auto",
        cmap=cmap,
        **kwargs,
    )

    # ------------------------------------------------------------------ #
    # 5.  Colorbar
    # ------------------------------------------------------------------ #
    if cax is not None:
        cb = fig.colorbar(im, cax=cax, orientation=cax_orientation)
        if cax_orientation == "horizontal":
            cb.ax.xaxis.set_ticks_position("top")
            if cax_label is not None:
                cax.set_title(cax_label)
        else:
            cb.ax.yaxis.set_ticks_position("right")
            if cax_label is not None:
                cax.set_ylabel(cax_label)
        if title is not None:
            if cax_orientation == "horizontal":
                cax.set_title(title)
            else:
                ax.set_title(title)
    else:
        if cax_label is not None:
            ax.set_title(cax_label)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    return fig, ax, cax, im


def plot_binned_image(ax, values, lims, **kwargs):
    """Draw an already reduced uniform grid, indexed as values[y_bin, x_bin]."""
    (xmin, xmax), (ymin, ymax) = lims
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    return ax.imshow(values, origin="lower", extent=(xmin, xmax, ymin, ymax),
                     aspect="auto", **kwargs)


def plot_2dhist(
    x, y, values=None, operation="count",
    bins=(64, 64),
    xlabel="$x$",
    ylabel="$y$",
    lims=None,
    cax_label=None,
    title=None,
    cmap='viridis',
    ax=None, cax=None,
    normalize_along_axis=None,
    cax_orientation="horizontal",
    figsize=(4.2, 4),
    **kwargs
):
    """
    Makes a 2D histogram of points with coordinates x, y. Optionally the histogram
    can be replaced with a custom operation for reducing values in each bin.

    Parameters
    ----------
    x, y : np.ndarray
        Coordinates of the data points.
    values : np.ndarray, optional
        Per-point values used when operation != 'count'.
    operation : str
        Statistic to compute per bin. Any value accepted by binned_statistic_2d,
        e.g. 'count', 'mean', 'sum', 'std'.
    bins : int | np.ndarray | tuple
        Bin specification. Accepted forms:
          - int or np.ndarray : used for both axes.
          - (bins_x, bins_y)  : one entry per axis, each int or np.ndarray.
        When an array is given for an axis, its first/last values define that
        axis limit (unless overridden by lims). An int n creates n bins via n+1
        linearly-spaced edges.
    lims : None | ((xmin, xmax), (ymin, ymax))
        Plot limits. Any of the four values may be None, in which case they are
        inferred from the 1st/99th percentiles of the data (with 20% padding).
        Limits derived from bin arrays take precedence over percentile inference,
        but are themselves overridden by explicit values in lims.
    cax_label : str, optional
        Label for the colorbar. Falls back to ax.set_title when no colorbar is present.
    fig, ax, cax : optional
        Three modes of operation:
          1. All None  - a new figure with both ax and cax is created, laid out
                         according to cax_orientation.
          2. Only ax   - no colorbar is created. fig is obtained from ax.
          3. ax + cax  - uses the provided axes; cax_orientation is inferred from
                         the cax bounding box and the explicit argument is ignored.
    normalize_along_axis : {0, 1, 2, None}
        If given, each slice along that axis is divided by its max, so that the maximal
        value in that slice is 1. 2 corresponds to dividing max of the whole array.
    cax_orientation : {'horizontal', 'vertical'}
        Used in mode 1 to decide the subplot layout (2x1 vs 1x2) and colorbar
        tick placement. Inferred automatically in mode 3.
    **kwargs
        Forwarded to ax.imshow (e.g. vmin, vmax).

    Returns
    -------
    fig, ax, cax, x_bins, y_bins
        cax is None when operating in mode 2.
        x_bins and y_bins are the bin-edge arrays actually used.
    """
    if operation != "count" and values is None:
        raise ValueError(f"'values' must be provided when operation='{operation}'")

    # ------------------------------------------------------------------ #
    # 1.  Normalise the bins argument to (bins_x, bins_y)
    # ------------------------------------------------------------------ #
    if isinstance(bins, np.ndarray) or np.isscalar(bins):
        bins_x = bins_y = bins
    else:
        if len(bins) != 2:
            raise ValueError("bins tuple must have exactly 2 elements")
        bins_x, bins_y = bins

    # ------------------------------------------------------------------ #
    # 2.  Resolve limits
    #     Priority (high -> low): explicit lims > bins array edges > percentile
    # ------------------------------------------------------------------ #
    if lims is None:
        lims = ((None, None), (None, None))
    lims_x, lims_y = lims
    if lims_x is None:
        lims_x = (None, None)
    if lims_y is None:
        lims_y = (None, None)

    def _resolve_lim(lim_pair, data, bins_spec):
        lo, hi = lim_pair
        # Bin arrays define edges -> use as fallback before percentile
        if isinstance(bins_spec, np.ndarray):
            if lo is None:
                lo = float(bins_spec[0])
            if hi is None:
                hi = float(bins_spec[-1])
        # Fill remaining Nones from percentile + padding
        if lo is None or hi is None:
            pct = np.percentile(data, [1.0, 99.0])
            w = pct[1] - pct[0]
            if lo is None:
                lo = float(pct[0] - 0.2 * w)
            if hi is None:
                hi = float(pct[1] + 0.2 * w)
        return float(lo), float(hi)

    xmin, xmax = _resolve_lim(lims_x, x, bins_x)
    ymin, ymax = _resolve_lim(lims_y, y, bins_y)

    def _make_edges(bins_spec, lo, hi):
        if isinstance(bins_spec, np.ndarray):
            return bins_spec
        return np.linspace(lo, hi, int(bins_spec) + 1)  # n bins -> n+1 edges

    x_bins = _make_edges(bins_x, xmin, xmax)
    y_bins = _make_edges(bins_y, ymin, ymax)

    # ------------------------------------------------------------------ #
    # 3.  Figure / axes setup
    # ------------------------------------------------------------------ #
    if ax is None:
        # Mode 1 - create everything
        if cax_orientation == "vertical":
            fig, axs = plt.subplots(
                1, 2,
                figsize=figsize,
                gridspec_kw={"width_ratios": [4, 0.2]},
                layout="tight",
            )
            ax, cax = axs
        else:  # horizontal (default)
            fig, axs = plt.subplots(
                2, 1,
                figsize=(figsize[1], figsize[0]),
                gridspec_kw={"height_ratios": [0.2, 4]},
                layout="tight",
            )
            cax, ax = axs

    elif cax is None:
        # Mode 2 – caller owns ax, no colorbar
        fig = ax.get_figure()

    else:
        # Mode 3 – caller owns both ax and cax; infer orientation from geometry
        fig = ax.get_figure()
        cax_pos = cax.get_position()
        cax_orientation = (
            "horizontal" if cax_pos.width >= cax_pos.height else "vertical"
        )

    # ------------------------------------------------------------------ #
    # 4.  Compute statistic
    # ------------------------------------------------------------------ #
    ret = binned_statistic_2d(
        x, y, values, statistic=operation, bins=[x_bins, y_bins]
    ).statistic.T

    # ------------------------------------------------------------------ #
    # 5.  Optional normalisation (sum, not max; keepdims avoids index tricks)
    # ------------------------------------------------------------------ #
    if normalize_along_axis is not None:
        if normalize_along_axis == 2:
            ret = ret / (np.nanmax(ret) + 1e-10)
        else:
            ret = ret / (
                np.nansum(ret, axis=normalize_along_axis, keepdims=True) + 1e-10
            )

    # ------------------------------------------------------------------ #
    # 6.  Plot
    # ------------------------------------------------------------------ #
    im = plot_binned_image(ax, ret, ((xmin, xmax), (ymin, ymax)), cmap=cmap, **kwargs)

    # ------------------------------------------------------------------ #
    # 7.  Colorbar
    # ------------------------------------------------------------------ #
    if cax is not None:
        cb = fig.colorbar(im, cax=cax, orientation=cax_orientation)
        if cax_orientation == "horizontal":
            cb.ax.xaxis.set_ticks_position("top")
            if cax_label is not None:
                cax.set_title(cax_label)
        else:
            cb.ax.yaxis.set_ticks_position("right")
            if cax_label is not None:
                cax.set_ylabel(cax_label)
        if title is not None:
            if cax_orientation == "horizontal":
                cax.set_title(title)
            else:
                ax.set_title(title)
    else:
        if cax_label is not None:
            ax.set_title(cax_label)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    return fig, ax, cax, x_bins, y_bins, im


def plot_2dhist_old(
    x, y, values=None, operation="count",
    bins=(64, 64),
    xlabel="$x$",
    ylabel="$y$",
    lims=None,
    title=None,
    cmap='viridis',
    fig=None, ax=None, cax=None,
    normalize_along_axis=None,
    cax_orientation="horizontal",
    **kwargs
):
    """
    Makes a 2d histogram of set of points with coordinates x, y. Optionally the histogram
    can be replaced with a custom operation for reducing the values in the bins.
    The limits of both x, y, and the colorscale are inferred from the data.

    Inputs:
        x, y (np.array): Arrays showing the x-, and y-coordinates of the data to be plotted
        values (np.array): The values of the data. Used when operation is not 'count'
        normalize_along_axis (int): The number of the axis to normalize all values with
        respect to. E.g. if 0, then every row has their values divided by np.sum(row)
        **kwargs: Additional key words to be passed to imshow. Usually used for
            finetuning color maps
    """
    if fig is None:
        fig, axs = plt.subplots(
            2, 1,
            figsize=(4, 4.2),
            gridspec_kw=dict(width_ratios=[3], height_ratios=[0.2, 4]),
            layout='tight'
        )
        cax, ax = axs
    else:
        axs = (cax, ax)

    # Get the plot limits
    if lims is None:
        lims = []
        k = 1.1
        for x_ in [x, y]:
            xlim = np.percentile(x_, [1.0, 99.0])
            w = xlim[1] - xlim[0]
            xlim = [xlim[0] - 0.2 * w, xlim[1] + 0.2 * w]
            lims.append(xlim)
    xmin, xmax = lims[0]
    ymin, ymax = lims[1]
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    x_bins = np.linspace(xmin, xmax, bins[0])
    y_bins = np.linspace(ymin, ymax, bins[1])

    ret = binned_statistic_2d(
        x, y, values, statistic=operation, bins=[x_bins, y_bins]
    ).statistic.T
    if normalize_along_axis == 0:
        ret /= (np.max(ret, axis=normalize_along_axis) + 1e-10)[None, :]
    elif normalize_along_axis == 1:
        ret /= (np.max(ret, axis=normalize_along_axis) + 1e-10)[:, None]

    im = ax.imshow(
        ret,
        origin="lower",
        extent=(xmin, xmax, ymin, ymax),
        aspect="auto",
        cmap=cmap,
        **kwargs,
    )
    if cax is not None:
        cb = fig.colorbar(im, cax=cax, orientation=cax_orientation)
        cb.ax.xaxis.set_ticks_position("top")
        # cb.ax.locator_params(nbins=5)
        # TODO: Title not appearing without cax
        if title is not None:
            cax.set_title(title)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    return fig, axs, x_bins, y_bins


def mollweide_wcs(w, frame):
    """ A utility function that returns a WCS object for a Mollweide projection
    with the given width and frame. The height of the projection is width/2.
    """
    coordsys, ctype0, ctype1 = {
        "galactic": ("GAL", "GLON-MOL", "GLAT-MOL"),
        "icrs": ("EQU", "RA---MOL", "DEC--MOL"),
    }[frame]
    target_header = dict(
        naxis=2,
        naxis1=w,
        naxis2=w // 2,
        ctype1=ctype0,
        crpix1=w // 2 + 0.5,
        crval1=0.0,
        cdelt1=-0.675 * 480 / w,
        cunit1="deg",
        ctype2=ctype1,
        crpix2=w // 4 + 0.5,
        crval2=0.0,
        cdelt2=0.675 * 480 / w,
        cunit2="deg",
        coordsys=coordsys,
    )
    wcs = WCS(target_header)
    return wcs


def plot_mollweide(
    healpix_data=None,
    fig=None, ax=None, cax=None,
    w=1024,
    input_frame="galactic",
    plot_frame="galactic",
    imshow_kw=dict(cmap="viridis"),
    nested=False,
    ax_rect=None,
    cax_rect=None
):
    """
    Makes a Mollweide projection plot of the given healpix data. This function
    is usually called by other plot_healpix_* functions, as calculating the
    healpix data can be a bit cumbersome.

    Inputs:
        healpix_data (np.array): The data to be plotted. If equal to None, an empty
            mollweide axis is returned
        fig (matplotlib.figure.Figure): The figure to plot on. If equal to None, a new
            figure is created
        w (int): The width of the plot in pixels
        input_frame (str): The frame of the healpix data. Can be either 'galactic' or 'icrs'
        plot_frame (str): The frame of the plot. Can be either 'galactic' or 'icrs'
        cax_kw (dict): Additional key words to be passed to the colorbar
    """
    # Initiate the figure and the axis
    wcs = mollweide_wcs(w, plot_frame)
    if healpix_data is None:
        # Just create an empty axis and return
        if fig is None:
            fig = plt.figure(figsize=(8, 4))
        gs = gridspec.GridSpec(1, 1, width_ratios=[8])
        if ax_rect is not None:
            ax = fig.add_axes(ax_rect, projection=wcs, frame_class=EllipticalFrame)
        else:
            ax = fig.add_subplot(
                gs[0],
                projection=wcs,
                frame_class=EllipticalFrame,
            )

        ax.set_xlim(0, w)
        ax.set_ylim(0, w // 2)
    else:
        if fig is None:
            fig = plt.figure(figsize=(8.15, 4), layout="tight")
        gs = gridspec.GridSpec(1, 2, width_ratios=[8, 0.15])
        if ax is None:
            if ax_rect is not None:
                ax = fig.add_axes(ax_rect, projection=wcs, frame_class=EllipticalFrame)
            else:
                ax = fig.add_subplot(
                    gs[0],
                    projection=wcs,
                    frame_class=EllipticalFrame,
                )
        if cax is None:
            if cax_rect is not None:
                cax = fig.add_axes(cax_rect)
            else:
                cax = fig.add_subplot(gs[1])

    # Makes characters have a black outline (with some small white outline on top)
    pe = [
        patheffects.withStroke(linewidth=1.2, foreground="black"),
        patheffects.withStroke(linewidth=0.2, foreground="white"),
    ]

    coord0, coord1 = {"galactic": ("glon", "glat"), "icrs": ("ra", "dec")}[plot_frame]
    ax.coords[coord0].set_ticklabel(color="white", path_effects=pe, fontsize=10)
    ax.coords[coord1].set_ticklabel(fontsize=10)
    ax.coords[coord0].set_ticks_visible(False)
    ax.coords[coord1].set_ticks_visible(False)
    ax.coords.grid(color="gray", alpha=0.2)
    if healpix_data is None:
        return fig, ax

    cax.yaxis.set_label_position("right")

    array, footprint = reproject_from_healpix(
        (healpix_data, input_frame),
        wcs,
        nested=nested,
        shape_out=(w // 2, w),
        order="nearest-neighbor",
    )

    im = ax.imshow(array, **imshow_kw)
    fig.colorbar(im, cax=cax, orientation="vertical")

    return fig, (ax, cax)


def plot_mollweide_hist(
    l_deg, b_deg,
    values=None, operation=np.mean,
    fig=None,
    w=1024,
    input_frame="galactic",
    plot_frame="galactic",
    nside=32,
    title=None,
    imshow_kw=dict(cmap="viridis"),
    ax_rect=None,
    cax_rect=None,
    hp=None
):
    """
    Makes an aggregated skyplot of values based on the given operation.
    values are binned per healpixel and the operation is applied to the values
    in each bin.

    Inputs:
        l_deg, b_deg (np.ndarray): The longitude and latitude of the datapoints
            in degrees.
        y_plot (np.array): Value to aggregate. If equal to None, the sum
            of datapoints per bin is returned instead
        operation (callable): The operation to apply on the values of y_plot in a healpixel bin
        w (int): The width of the plot in pixels
        input_frame (str): The frame of the healpix data. Can be either 'galactic' or 'icrs'
        plot_frame (str): The frame of the plot. Can be either 'galactic' or 'icrs'
        nside (int): The nside of the healpix grid
        title (str): The title of the plot
        imshow_kw (dict): Additional key words to be passed to imshow
    """
    def np_group_and_reduce(values_to_groupby, y, n, operation=np.mean):
        # Groups the values of y based on values_to_groupby and returns
        #     the reduced group values based on the operation.
        # Currently assumes that values_to_groupby has values between [0, n)
        sort_idx = values_to_groupby.argsort()
        values_to_groupby, y = values_to_groupby[sort_idx], y[sort_idx]

        u1, u2 = np.unique(values_to_groupby, return_index=True)
        group_ys = np.split(y, u2[1:])

        group_results = np.zeros(n)
        for i in range(len(u1)):
            group_results[u1[i]] = operation(group_ys[i])

        return group_results

    if hp is None:
        hp = HEALPix(nside=nside, frame=input_frame)

    ihealpix = hp.lonlat_to_healpix(l_deg * u.deg, b_deg * u.deg)
    if values is None or operation == 'count':
        values = np.ones(len(l_deg))
        operation = np.sum
    hp_values = np_group_and_reduce(
        ihealpix, values, hp.npix, operation
    )  # binned and reduced values of y per healpixel

    fig, axs = plot_mollweide(
        hp_values, w=w, input_frame=input_frame, plot_frame=plot_frame,
        fig=fig, imshow_kw=imshow_kw, ax_rect=ax_rect, cax_rect=cax_rect
    )

    if title is not None:
        axs[0].set_title(title)

    return fig, axs


def plot_mollweide_func(
    f,
    fig=None,
    w=1024,
    input_frame="galactic",
    plot_frame="galactic",
    nside=32,
    title=None,
    imshow_kw=dict(cmap="viridis"),
):
    """
    Makes a skyplot of the given function f. The function is evaluated on a
    healpix grid and the result is plotted using imshow.

    Inputs:
        f (callable): The function to plot
        w (int): The width of the plot in pixels
        input_frame (str): The frame of the healpix data. Can be either 'galactic' or 'icrs'
        plot_frame (str): The frame of the plot. Can be either 'galactic' or 'icrs'
        nside (int): The nside of the healpix grid
        title (str): The title of the plot
        imshow_kw (dict): Additional key words to be passed to imshow
    """
    hp = HEALPix(nside=nside, frame=input_frame)
    l, b = hp.healpix_to_lonlat(np.arange(hp.npix))
    hp_values = f(l.deg, b.deg)

    fig, axs = plot_mollweide(
        hp_values, w=w, input_frame=input_frame, plot_frame=plot_frame,
        fig=fig, imshow_kw=imshow_kw
    )

    if title is not None:
        axs[0].set_title(title)

    return fig, axs


def plot_mollweide_scatter(
    *args,
    fig=None,
    ax=None,
    w=1024,
    input_frame="galactic",
    plot_frame="galactic",
    title=None,
    **kwargs,
):
    """
    Makes a scatter plot in mollweide projection. The coordinates of the points
    are to be in degrees.

    Inputs:
        *args: The x, y coordinates of the points to be plotted, in degrees
        w (int): The width of the plot in pixels
        input_frame (str): The frame of the scatter data. Can be either 'galactic' or 'icrs'
        plot_frame (str): The frame of the plot. Can be either 'galactic' or 'icrs'
        **kwargs: Additional key words to be passed to scatter
    """
    if fig is None:
        fig, ax = plot_mollweide(w=w, input_frame=input_frame, plot_frame=plot_frame)
    ax.scatter(*args, **kwargs, transform=ax.get_transform("world"))
    if title is not None:
        ax.set_title(title)
    return fig, ax


def plot_residual_y_ypred(
    y,
    y_pred,
    lims=None,
    bins=(32, 32),
    xlabel="$y$",
    ylabel="$y - y_\mathrm{pred}$",
    title=None,
    slopes=[0, 0.2, 0.5, 1.0],
    fig=None, ax=None
):
    """
    Makes a residual scatter plot comparing y with the deviation from the prediction y_pred.
    Also plots straight lines corresponding to different fractions of deviations from y

    Inputs:
        y (np.array): An array of values
        y_pred (np.array): The model prediction for y
        slopes (list or np.array): The slopes for which deviation lines are marked.
            These are marked at the right hand side of the plot
    """
    import labellines

    if fig is None:
        fig, ax = plt.subplots(1, 1, figsize=(5, 3))

    y_res = y_pred - y

    if lims is None:
        lims = []
        k = 0.3
        for vals in [y, y_res]:
            xlim = np.percentile(vals, [1.0, 99.0])
            w = xlim[1] - xlim[0]
            xlim = [xlim[0] - k * w, xlim[1] + k * w]
            lims.append(xlim)
    xlim, ylim = lims
    xmin, xmax = xlim
    ymin, ymax = ylim

    bins_x = np.linspace(*xlim, bins[0])
    bins_y = np.linspace(*ylim, bins[1])

    n, x_edges, _ = np.histogram2d(y, y_res, bins=(bins_x, bins_y))
    norm = np.max(n, axis=1) + 1e-10
    n /= norm[:, None]
    ax.imshow(
        n.T,
        origin="lower",
        interpolation="nearest",
        aspect="auto",
        extent=xlim + ylim,
        cmap=plt.cm.Greys,
    )

    for slope in slopes:
        LIM = 10000
        ax.plot(
            [-LIM, LIM],
            [-LIM * slope, LIM * slope],
            color="grey",
            ls="--",
            lw=0.5,
            label=f"{100*slope:.1f}\\%",
        )
        if slope != 0:
            ax.plot(
                [-LIM, LIM],
                [LIM * slope, -LIM * slope],
                color="grey",
                ls="--",
                lw=0.5,
                label=f"{-100*slope:.1f}\\%",
            )

    # put the labels at 90% along x. TODO: can be improved so that they're also placed on y
    labellines.labelLines(
        ax.get_lines(),
        fontsize=8,
        xvals=[xmax - 0.1 * (xmax - xmin) for _ in range(len(ax.get_lines()))],
    )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    if title is not None:
        ax.set_title(title)

    return fig, ax


def cuboid_cells(r_out, cell_size=None):
    """Cell centres in the original physical footprint, independently of cell size.

    Default: the original 37 cells of width r_out/4. Halving that width gives 129 cells,
    retaining the same centre-radius cut and outer frame rather than shrinking the survey.
    """
    side = r_out/4 if cell_size is None else float(cell_size)
    if side <= 0:
        raise ValueError('cell_size must be positive')
    radius = np.sqrt(10)*r_out/4
    n = int(np.floor(radius/side))
    return [(i, j) for i in range(-n, n + 1) for j in range(-n, n + 1)
            if (i*i + j*j)*side*side <= radius*radius*(1 + 1e-12)]


def cuboid_tessellation(title, side, is_gaia=True, panel_labels=None, r_out=None):
    """The same square frame, +/- r_out, for every experimental figure and cell size.

    The phase-space panels occupy `cuboid_cells`, with labels only on their exposed bottom
    and left edges. Spatial maps fill the frame behind those cell outlines, including the
    area outside the mosaic. Fixed positions and uncropped saves let the figures be flipped
    through. In/out ticks retain the inward ticks on shared edges and extend the perimeter.
    """
    r_out = 4*side if r_out is None else r_out
    cells = cuboid_cells(r_out, side)
    P, L, B, T, R = 1.6, 0.9, 0.8, 1.2, 0.3       # original cell side and margins, inches
    scale = P/(r_out/4)                            # inches per position unit
    W, H = L + 8*P + R, B + 8*P + T
    fig = plt.figure(figsize=(W, H))
    frame = fig.add_axes([L / W, B / H, 8*P / W, 8*P / H])
    frame.set_xlim(-r_out, r_out)
    frame.set_ylim(-r_out, r_out)
    ticks = np.arange(-int(np.floor(r_out/side)), int(np.floor(r_out/side)) + 1)*side
    frame.set_xticks(ticks)
    frame.set_yticks(ticks)
    frame.minorticks_off()
    frame.tick_params(which='major', direction='out', length=8, width=1.2, labelsize=11,
                      top=True, right=True, labeltop=False, labelright=False)
    labels = {'x': '$x$ (kpc)' if is_gaia else '$x$', 'y': '$y$ (kpc)' if is_gaia else '$y$'}
    frame.set_xlabel(labels['x'], fontsize=14)
    frame.set_ylabel(labels['y'], fontsize=14)

    axs = {}
    label_scale = np.sqrt(side/(r_out/4))
    for i, j in cells:
        ax = axs[i, j] = fig.add_axes([(L + (r_out + (i - .5)*side)*scale) / W,
                                      (B + (r_out + (j - .5)*side)*scale) / H,
                                      side*scale / W, side*scale / H], facecolor='none', zorder=1)
        bottom = panel_labels is not None and (i, j - 1) not in cells
        left = panel_labels is not None and (i - 1, j) not in cells
        ax.tick_params(which='both', direction='inout', top=True, right=True, labelsize=max(5.5, 7*label_scale),
                       labelbottom=bottom, labelleft=left)
        ax.tick_params(which='major', length=7)
        ax.tick_params(which='minor', length=4)
        if bottom:
            # On fine cells, keep this label away from the next row's exposed y label.
            ax.set_xlabel(panel_labels[0], fontsize=max(6, 8.5*label_scale), labelpad=2,
                          loc='left' if label_scale < 1 else 'center')
        if left:
            ax.set_ylabel(panel_labels[1], fontsize=max(6, 8.5*label_scale), labelpad=2)

    # Heliocentric Galactic x points towards the Galactic centre. This corner lies outside
    # the 4 kpc sphere, so the arrow remains on empty space even when a spatial map fills it.
    if is_gaia:
        unit = r_out/4
        frame.annotate('', xy=(3.6*unit, -3.45*unit), xytext=(2.1*unit, -3.45*unit),
                       arrowprops=dict(arrowstyle='-|>', lw=1.8, color='black'), zorder=5)
        frame.text(2.85*unit, -3.65*unit, 'Galactic Center', ha='center', va='top',
                   fontsize=12, zorder=5)

    cax = fig.add_axes([(L + (r_out - 1.5*side)*scale) / W, (B + 8*P + 0.2) / H,
                        3*side*scale / W, 0.12 / H])
    cax.set_title(title, fontsize=15, y=1.0, pad=32)
    return fig, axs, cax, frame


def ensemble_plot_values(field):
    """Reduce plotted member statistics; never change a training estimator.

    A field with ``values`` is data or a direct disagreement diagnostic. It must not
    acquire fictitious member scatter. Missing member support masks the comparison.
    """
    if 'members' not in field:
        return {'signal': np.asarray(field['values'])}
    a = np.asarray(field['members'], dtype=float)
    if len(a) == 0:
        raise ValueError('An ensemble must contain at least one member')
    valid = np.all(np.isfinite(a), axis=0)
    med = np.where(valid, np.median(a, axis=0), np.nan)
    result = {'signal': med}
    if len(a) > 1:
        std = np.where(valid, np.std(a, axis=0, ddof=1), np.nan)
        result['std'] = std
        if field.get('fractional', False):
            den = np.abs(med) if field.get('signed', False) else med
            threshold = 0.
            if field.get('signed', False):
                threshold = .001 * np.max(np.where(np.isfinite(den), den, 0), axis=-1, keepdims=True)
            elif field.get('small_denominator', False):
                threshold = 1e-8 * np.max(np.where(np.isfinite(den), den, 0))
            frac = np.full_like(den, np.nan)
            np.divide(std, den, out=frac, where=valid & (den > threshold))
            result['fractional_std'] = frac
    return result


def plot_range(values, scale):
    """One resolved range for a whole comparison, not one range per panel."""
    v = np.concatenate([np.asarray(x).ravel() for x in values])
    v = v[np.isfinite(v)]
    if scale == 'log':
        v = v[v > 0]
        if not len(v):
            return [1e-6, 1.]
        lo, hi = np.percentile(v, [.5, 99.5])
        return [float(max(lo, hi*1e-5)), float(max(hi, lo*1.01))]
    if scale == 'signed':
        hi = max(float(np.percentile(np.abs(v), 99.5)) if len(v) else 1., 1e-12)
        return [-hi, hi]
    lo = min(float(np.min(v)), 0.) if len(v) else 0.
    hi = float(np.max(v)) if len(v) else 1.
    return [lo, max(hi, lo + max(abs(lo)*.01, 1e-12))]


def render_cuboid_field(field, values, variant, geometry, limits, destination, formats=('png',)):
    """Draw a map, projected panel mosaic or profile on identical fixed rectangles."""
    name = field['name'] + ('' if variant == 'signal' else '_' + variant)
    prefix = {'signal': 'Median across members: ' if 'members' in field and len(field['members']) > 1 else '',
              'std': 'Ensemble std: ', 'fractional_std': 'Fractional std: '}[variant]
    title = prefix + field['title']
    projection = field['projection']
    labels = {'z_vz': ('$z$ (kpc)', '$v_z$ (km/s)'),
              'vR_vphi': ('$v_R$ (km/s)', '$-v_\phi$ (km/s)'),
              'profile': ('$z$ (kpc)', field.get('ylabel', ''))}
    if not geometry['physical_units']:
        labels = {k: tuple(s.replace(' (kpc)', '').replace(' (km/s)', '') for s in pair)
                  for k, pair in labels.items()}
    fig, axes, cax, frame = cuboid_tessellation(
        title, geometry['side'], geometry['physical_units'],
        panel_labels=labels.get(projection), r_out=geometry['r_out'])
    cax.title.set_fontsize(12)
    scale = field.get('scale', 'linear') if variant == 'signal' else field.get('std_scale', 'log')
    if variant == 'fractional_std':
        scale = 'log'
    cmap = matplotlib.colormaps['RdBu_r' if scale == 'signed' else 'turbo'].with_extremes(
        bad='#dddcdb', under='magenta' if field.get('negative_bad') and variant == 'signal' else None)
    norm = matplotlib.colors.LogNorm(*limits) if scale == 'log' else matplotlib.colors.Normalize(*limits)
    displayed = np.array(values, dtype=float, copy=True)
    if scale == 'log':
        displayed = np.maximum(displayed, limits[0])
        if field.get('negative_bad') and variant == 'signal':
            displayed = np.where(np.isfinite(values) & (values <= 0), limits[0]*.001, displayed)
    im = None
    if projection == 'x_y':
        extent = [geometry['xy_edges'][0], geometry['xy_edges'][-1]]*2
        im = frame.imshow(displayed, origin='lower', extent=extent, cmap=cmap, norm=norm,
                          interpolation='none', zorder=0)
        for (i, j), ax in axes.items():
            side = geometry['side']
            ax.set_xlim((i-.5)*side, (i+.5)*side)
            ax.set_ylim((j-.5)*side, (j+.5)*side)
            ax.set_xticks([]); ax.set_yticks([])
    elif projection == 'profile':
        z = geometry['profile_z']
        for ax, y in zip(axes.values(), displayed):
            ax.plot(z, y, color='tab:blue', lw=1.)
            ax.set_xlim(z[0], z[-1]); ax.set_ylim(*limits)
            if scale == 'log':
                ax.set_yscale('log')
            else:
                ax.axhline(0, color='.6', lw=.5)
            ax.axvline(0, color='.6', lw=.5)
            above = np.isfinite(y) & (y > limits[1])
            ax.plot(z[above], np.full(above.sum(), limits[1]), '^', color='tab:blue', ms=3, clip_on=False)
            if field.get('negative_bad') and variant == 'signal':
                bad = np.isfinite(y) & (y <= 0)
                # Displayed values have a sentinel below the logarithmic axis.
                bad |= np.isfinite(y) & (y < limits[0])
                ax.plot(z[bad], np.full(bad.sum(), limits[0]), 'v', color='magenta', ms=3)
            ax.xaxis.set_major_locator(ticker.MaxNLocator(3))
            ax.xaxis.set_minor_locator(ticker.MultipleLocator(.1 if geometry['physical_units'] else (z[-1]-z[0])/20))
            ax.grid(alpha=.15)
    else:
        xe, ye = geometry[projection + '_edges']
        for k, ax in enumerate(axes.values()):
            im = ax.imshow(displayed[k], origin='lower', extent=(xe[0], xe[-1], ye[0], ye[-1]),
                           cmap=cmap, norm=norm, aspect='auto', interpolation='none')
            ax.xaxis.set_major_locator(ticker.MaxNLocator(3, prune='both'))
            ax.yaxis.set_major_locator(ticker.MaxNLocator(3, prune='both'))
            if projection == 'z_vz':
                ax.xaxis.set_minor_locator(ticker.MultipleLocator(.1 if geometry['physical_units'] else (xe[-1]-xe[0])/20))
            counts = field.get('counts')
            if counts is not None:
                ax.text(.04, .96, f'$N={int(counts[k]):,}$', transform=ax.transAxes, va='top',
                        fontsize=6 if geometry['side'] < geometry['r_out']/4 else 8,
                        bbox=dict(facecolor='white', alpha=.6, edgecolor='none', pad=1))
    if im is None:
        cax.set_axis_off()
    else:
        cb = fig.colorbar(im, cax=cax, orientation='horizontal')
        cb.ax.xaxis.set_ticks_position('top')
        if scale != 'log':
            cb.ax.xaxis.set_major_locator(ticker.MaxNLocator(4))
            cb.ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, pos: f'{v:.2g}'))
    destination = Path(destination)
    for fmt in formats:
        target = destination / f'{name}.{fmt}'
        if target.exists():
            plt.close(fig)
            raise FileExistsError(target)
        fig.savefig(target, dpi=200)
    entry = dict(name=name, variant=variant, quantity=field['quantity'], projection=projection,
                 title=title, limits=list(limits), scale=scale,
                 canvas_pixels=[2800, 2960], frame=list(frame.get_position().bounds),
                 panels=[list(a.get_position().bounds) for a in axes.values()],
                 colorbar=list(cax.get_position().bounds), experimental=field.get('experimental', False),
                 finite_values=int(np.isfinite(values).sum()),
                 below_range=int(np.sum(np.isfinite(values) & (values < limits[0]))),
                 above_range=int(np.sum(np.isfinite(values) & (values > limits[1]))))
    plt.close(fig)
    return entry

