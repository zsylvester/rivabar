"""Tests for three failure modes found on a 3 m PlanetScope mask of a wide
multithread river:

1. the cloud check (max_water_fraction) could not be changed through
   map_river_banks;
2. sknw crashes the interpreter when the skeleton has more nodes than fit in
   its 16-bit label image;
3. no main path was found when the edge at the start node pointed into it.
"""
import os

import networkx as nx
import numpy as np
import pytest
import rasterio
import sknw
from rasterio.transform import Affine
from shapely.geometry import LineString, Point, Polygon
from skimage.morphology import skeletonize

import rivabar as rb
import rivabar.core as core

NROWS, NCOLS = 300, 600
PIXEL = 30.0


def _write_channel(tmpdir, half_width, fname='channel.tif'):
    """Sinuous channel of the given half-width (pixels) across the scene."""
    cols = np.arange(NCOLS)
    center_row = 150 + 50 * np.sin(2 * np.pi * cols / 300.0)
    mask = np.zeros((NROWS, NCOLS), dtype='float32')
    for c in range(NCOLS):
        r0 = int(round(center_row[c]))
        mask[max(0, r0 - half_width):min(NROWS, r0 + half_width + 1), c] = 1.0
    transform = Affine(PIXEL, 0, 500000, 0, -PIXEL, 8000000)
    with rasterio.open(os.path.join(tmpdir, fname), 'w', driver='GTiff', height=NROWS,
                       width=NCOLS, count=1, dtype='float32', transform=transform,
                       crs='EPSG:32619') as dst:
        dst.write(mask, 1)
    start = transform * (0.5, center_row[0] + 0.5)
    end = transform * (NCOLS - 0.5, center_row[-1] + 0.5)
    return dict(fname=fname, dirname=str(tmpdir) + '/', start_x=start[0], start_y=start[1],
                end_x=end[0], end_y=end[1], file_type='water_index', mndwi_threshold=0.5,
                min_g_primal_length=5000, min_main_path_length=500,
                remove_smaller_components=True, solidity_filter=False), mask


# --------------------------------------------------------------------------
# 1. max_water_fraction
# --------------------------------------------------------------------------
def test_max_water_fraction_is_passed_through(tmp_path):
    kwargs, mask = _write_channel(tmp_path, half_width=30)
    assert mask.mean() > 0.15                       # more water than the default limit allows
    assert rb.map_river_banks(**kwargs)[0] is None  # default: rejected as cloud-contaminated
    out = rb.map_river_banks(max_water_fraction=None, **kwargs)
    assert out[0] is not None                       # check switched off: the river is mapped
    assert 'main_path' in out[0].graph


# --------------------------------------------------------------------------
# 2. skeleton node count and the sknw limit
# --------------------------------------------------------------------------
def _shapes():
    cross = np.zeros((21, 21), bool); cross[10, 2:19] = True; cross[2:19, 10] = True
    line = np.zeros((9, 30), bool); line[4, 3:27] = True
    ring = np.zeros((20, 20), bool); ring[4, 4:15] = ring[14, 4:15] = True
    ring[4:15, 4] = ring[4:15, 14] = True
    dot = np.zeros((7, 7), bool); dot[3, 3] = True
    rng = np.random.default_rng(0)
    blobs = skeletonize(rng.random((120, 160)) > 0.45)
    both = np.zeros((40, 60), bool); both[:21, :21] = cross; both[20:, 30:50] = ring
    return {'cross': cross, 'line': line, 'ring': skeletonize(ring), 'dot': dot,
            'blobs': blobs, 'cross+ring': skeletonize(both)}


@pytest.mark.parametrize('name', ['cross', 'line', 'ring', 'dot', 'blobs', 'cross+ring'])
def test_count_skeleton_nodes_matches_sknw(name):
    ske = _shapes()[name]
    graph = sknw.build_sknw(ske.astype(np.uint16), multi=True)
    assert rb.count_skeleton_nodes(ske) == graph.number_of_nodes()


def test_count_skeleton_nodes_empty():
    assert rb.count_skeleton_nodes(np.zeros((5, 5), bool)) == 0


def test_too_many_skeleton_nodes_stops_before_sknw(tmp_path, monkeypatch, capsys):
    kwargs, _ = _write_channel(tmp_path, half_width=8)
    monkeypatch.setattr(core, 'SKNW_MAX_NODES', 1)

    def boom(*a, **k):
        raise AssertionError('sknw must not be called on an oversized skeleton')
    monkeypatch.setattr(core.sknw, 'build_sknw', boom)
    out = rb.map_river_banks(**kwargs)
    assert out[0] is None
    assert 'can handle at most' in capsys.readouterr().out


# --------------------------------------------------------------------------
# 3. start node whose edge points the wrong way
# --------------------------------------------------------------------------
def _edge(p, q, n=5):
    xy = np.linspace(p, q, n)
    line = LineString(xy)
    return dict(geometry=line, mm_len=line.length, width=2.0,
                half_widths={'a': list(range(n)), 'b': list(range(n, 2 * n))})


def _graph(start_edge_reversed):
    """0 = start, 3 = end; island between 1 and 2 (two parallel edges)."""
    pts = {0: (0, 0), 1: (10, 0), 2: (20, 0), 3: (30, 0)}
    D = nx.MultiDiGraph()
    for n, p in pts.items():
        D.add_node(n, geometry=Point(p))
    if start_edge_reversed:
        D.add_edge(1, 0, 0, **_edge(pts[1], pts[0]))
    else:
        D.add_edge(0, 1, 0, **_edge(pts[0], pts[1]))
    D.add_edge(1, 2, 0, **_edge(pts[1], pts[2]))
    D.add_edge(1, 2, 1, **_edge(pts[1], pts[2]))
    D.add_edge(2, 3, 0, **_edge(pts[2], pts[3]))
    return D


def test_flip_edge_reverses_geometry_and_widths():
    D = _graph(start_edge_reversed=True)
    before = dict(D[1][0][0])
    key = rb.flip_edge(D, 1, 0, 0)
    assert not D.has_edge(1, 0) and D.has_edge(0, 1, key)
    after = D[0][1][key]
    assert list(after['geometry'].coords) == list(before['geometry'].coords)[::-1]
    assert after['geometry'].coords[0] == (0.0, 0.0)          # now starts at the start node
    assert after['half_widths'] == {k: v[::-1] for k, v in before['half_widths'].items()}


def test_flip_edge_keeps_parallel_edges_apart():
    D = _graph(start_edge_reversed=False)
    D.add_edge(2, 1, 0, **_edge((20, 0), (10, 0)))   # a wrongly directed third thread
    key = rb.flip_edge(D, 2, 1, 0)
    assert D.number_of_edges(1, 2) == 3 and key not in (0, 1)


def test_orient_terminal_edges_fixes_start_and_end():
    D = _graph(start_edge_reversed=True)
    assert D.out_degree(0) == 0
    flipped = rb.orient_terminal_edges(D, 0, 3)
    assert flipped == [(1, 0, 0)]
    assert D.out_degree(0) == 1 and D.in_degree(0) == 0
    # an end node with only outgoing edges is fixed as well
    D.remove_edge(2, 3, 0); D.add_edge(3, 2, 0, **_edge((30, 0), (20, 0)))
    assert rb.orient_terminal_edges(D, 0, 3) == [(3, 2, 0)]
    assert D.in_degree(3) == 1 and D.out_degree(3) == 0


def test_orient_terminal_edges_leaves_a_good_graph_alone():
    D = _graph(start_edge_reversed=False)
    edges = sorted(D.edges(keys=True))
    assert rb.orient_terminal_edges(D, 0, 3) == []
    assert sorted(D.edges(keys=True)) == edges


def test_main_path_found_after_orienting_start_edge():
    D = _graph(start_edge_reversed=True)
    # as on the PlanetScope run: both low-degree nodes are sinks, so the true
    # start node (0) cannot be found; only the junction behind it can
    assert rb.find_start_node(D)[0] != 0
    rb.orient_terminal_edges(D, 0, 3)
    start, _ = rb.find_start_node(D, start_node=0)
    assert start == 0
    path = rb.traverse_multigraph(D, start)
    assert path[0][0] == 0 and path[-1][1] == 3


def test_find_start_node_falls_back_on_known_start_and_sources():
    # start node 0 is a junction (degree 3) that only has outgoing edges, and
    # every low-degree node is a sink: the original search finds nothing
    D = nx.MultiDiGraph()
    for n, p in {0: (0, 0), 1: (10, 5), 2: (10, 0), 3: (10, -5)}.items():
        D.add_node(n, geometry=Point(p))
    for n in (1, 2, 3):
        D.add_edge(0, n, 0, **_edge((0, 0), D.nodes[n]['geometry'].coords[0]))
    assert rb.find_start_node(D, start_node=0)[0] == 0   # known start node
    assert rb.find_start_node(D)[0] == 0                 # source with a way out


def test_find_start_node_prefers_the_known_start_node():
    # 0 -> 1 -> 2 -> 3 is the river; the search alone returns the first low-degree
    # node with a way out, here the side source -1
    D = _graph(start_edge_reversed=False)
    assert rb.find_start_node(D)[0] == rb.find_start_node(D, start_node=0)[0] == 0
    D.add_node(-1, geometry=Point(20, 10))
    D.add_edge(-1, 2, 0, **_edge((20, 10), (20, 0)))
    assert rb.find_start_node(D)[0] == -1
    start, _ = rb.find_start_node(D, start_node=0)
    assert start == 0
    path = rb.traverse_multigraph(D, start)
    assert path[0][0] == 0 and path[-1][1] == 3
    # a known start node without a way out is not used
    assert rb.find_start_node(D, start_node=3)[0] == -1


def test_find_cyclic_edges():
    D = _graph(start_edge_reversed=False)
    assert rb.find_cyclic_edges(D) == []
    D.add_edge(2, 1, 0, **_edge((20, 0), (10, 0)))        # against the two threads 1 -> 2
    assert sorted(rb.find_cyclic_edges(D)) == [(1, 2, 0), (1, 2, 1), (2, 1, 0)]


def _graph_from(edges, pts):
    D = nx.MultiDiGraph()
    for n, p in pts.items():
        D.add_node(n, geometry=Point(p))
    for s, e in edges:
        D.add_edge(s, e, **_edge(pts[s], pts[e]))
    return D


PTS = {0: (0, 0), 1: (10, 0), 2: (20, 5), 3: (20, -5), 4: (30, 0), 5: (40, 0)}


def test_remove_cycles():
    # 1 -> 2 -> 3 -> 1 is a cycle; 3 -> 1 is the wrong edge, every node has another way in and out
    D = _graph_from([(0, 1), (1, 2), (2, 3), (3, 1), (2, 4), (3, 4), (0, 3), (4, 5)], PTS)
    D.graph['main_path'] = [(0, 1, 0), (1, 2, 0), (2, 4, 0), (4, 5, 0)]
    before = sorted(D.edges(keys=True))
    E, flipped = rb.remove_cycles(D)
    assert sorted(D.edges(keys=True)) == before                     # the input is left alone
    assert nx.is_directed_acyclic_graph(E) and len(flipped) == 1
    assert all(E.has_edge(*edge) for edge in D.graph['main_path'])
    s, e, d = flipped[0]
    assert not E.has_edge(s, e) and E[e][s][0]['geometry'].coords[0] == tuple(map(float, PTS[e]))
    assert all(E.in_degree(n) and E.out_degree(n) for n in (1, 2, 3, 4))
    # nothing to do in an acyclic graph
    assert rb.remove_cycles(E)[1] == []


def test_remove_cycles_dead_ends_are_optional():
    # each node of the cycle 1 -> 2 -> 3 -> 1 has either a single way in or a single way out
    D = _graph_from([(0, 1), (1, 2), (2, 3), (3, 1)], PTS)
    with pytest.warns(UserWarning, match='still part of a directed cycle'):
        E, flipped = rb.remove_cycles(D)
    assert flipped == [] and len(rb.find_cyclic_edges(E)) == 3
    E, flipped = rb.remove_cycles(D, allow_dead_ends=True)
    assert nx.is_directed_acyclic_graph(E) and len(flipped) == 1


def test_remove_cycles_random_graphs():
    rng = np.random.default_rng(0)
    for _ in range(30):
        pts = {n: tuple(rng.uniform(0, 100, 2)) for n in range(12)}
        D = _graph_from([tuple(int(v) for v in rng.choice(12, 2, replace=False)) for _ in range(30)], pts)
        E, flipped = rb.remove_cycles(D, allow_dead_ends=True)
        assert nx.is_directed_acyclic_graph(E)
        assert E.number_of_edges() == D.number_of_edges()
        assert set(flipped) <= set(rb.find_cyclic_edges(D))

def test_traverse_multigraph_stops_at_a_directed_cycle():
    # 0 -> 1 -> 2 -> 3 -> 1: the walk used to go round 1-2-3 forever
    pts = {0: (0, 0), 1: (10, 0), 2: (20, 5), 3: (20, -5)}
    D = nx.MultiDiGraph()
    for n, p in pts.items():
        D.add_node(n, geometry=Point(p))
    for s, e in ((0, 1), (1, 2), (2, 3), (3, 1)):
        D.add_edge(s, e, 0, **_edge(pts[s], pts[e]))
    path = rb.traverse_multigraph(D, 0, subpath_depth=1)
    assert path == [(0, 1, 0)]          # up to the cycle, without a lap of it


# ------------------------------------------------- masks of single polygons

def test_tile_mask_matches_the_full_raster_mask():
    """The mask made for the tile around a polygon equals the same part of a mask
    of the whole raster, also if the outline goes through pixel centers."""
    from types import SimpleNamespace
    from rasterio import features
    from rivabar.analysis import _rasterize_in_tile
    transform = Affine(29.79, 0, 251385.0, 0, -29.79, 8019825.0)
    dataset = SimpleNamespace(transform=transform)
    rng = np.random.default_rng(0)
    for _ in range(50):
        angle = np.sort(rng.uniform(0, 2 * np.pi, 15))
        r = rng.uniform(5, 40)
        col, row = (np.round(c + r * f(angle)) + 0.5 for c, f in ((150, np.cos), (100, np.sin)))
        poly = Polygon(zip(*(transform * (col, row)))).buffer(0)
        row0, col0 = rng.integers(0, 55, 2)
        shape = (int(rng.integers(145, 200)) - row0, int(rng.integers(195, 300)) - col0)
        full = features.rasterize([(poly, 1)], out_shape=(200, 300), fill=0, transform=transform)
        tile = _rasterize_in_tile(poly, dataset, row0, col0, shape)
        assert full.any() and np.array_equal(tile, full[row0:row0 + shape[0], col0:col0 + shape[1]])
    assert _rasterize_in_tile(poly, dataset, 0, 0, (0, 5)).shape == (0, 5)
