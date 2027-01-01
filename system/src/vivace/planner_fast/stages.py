"""Tile grids and tree levels: the array form of `planner.trees` for one layout.

A layout's tiles are kept as arrays (key group, time group, cell counts).  The
ownership trees the derivation enumerates (`direct`, `time_first`, `key_first`,
`read_time_first`, `read_key_first`, `read_all`) are levels of nodes with a parent
index into the next level; a leaf level also lists the tiles each leaf reads.  Node
names follow `planner.trees`, so a selected plan can be rebuilt as engine objects.
"""
import numpy as np

TREE_KINDS = ('direct', 'time_first', 'read_time_first', 'key_first', 'read_key_first', 'read_all')


def known_tree(kind):
    return kind in TREE_KINDS or kind.startswith('read_bundle_')


class Grid:
    """Tiles of one layout in tile order, with the groupings `planner.trees` uses."""

    def __init__(self, spec):
        tiles = spec.tiles
        n = len(tiles)
        self.n = n
        self.names = [t.name for t in tiles]
        self.tile_cells = [t.cells for t in tiles]
        self._owner = None
        self.universe = max(1, len(spec.keys) * (len(spec.cuts) - 1))
        self.key_units = max(1, len(spec.keys))
        self.time_atoms = max(1, len(spec.cuts) - 1)
        time_groups, key_groups = {}, {}
        self.time_group = np.empty(n, dtype=np.int64)
        self.key_group = np.empty(n, dtype=np.int64)
        self.cells = np.empty(n, dtype=np.int64)
        self.key_cells = np.empty(n, dtype=np.int64)
        self.time_cells = np.empty(n, dtype=np.int64)
        rectangular = True
        for i, tile in enumerate(tiles):
            cells = tile.cells
            if len(cells) == 1:
                (k, t), = cells
                ks, ts = (k,), (t,)
            else:
                ks = tuple(sorted({c[0] for c in cells}))
                ts = tuple(sorted({c[1] for c in cells}))
            self.time_group[i] = time_groups.setdefault(ts, len(time_groups))
            self.key_group[i] = key_groups.setdefault(ks, len(key_groups))
            self.cells[i] = len(cells)
            self.key_cells[i] = len(ks)
            self.time_cells[i] = len(ts)
            rectangular = rectangular and len(cells) == len(ks) * len(ts)
        self.time_groups = len(time_groups)
        self.key_groups = len(key_groups)
        self.time_group_cells = np.array([len(ts) for ts in time_groups], dtype=np.int64)
        self.key_group_cells = np.array([len(ks) for ks in key_groups], dtype=np.int64)
        # Tiles of a time (key) group cover distinct key (time) sets when the layout is a grid of
        # rectangular tiles; the cell-fraction arithmetic below relies on that.
        self.rectangular = rectangular
        self.family = (self.key_groups > 1, self.time_groups > 1)

    def boundary(self, tiles, starts):
        """Tiles holding the cells just before each node's cells in time, outside the node.

        `tiles`/`starts` describe source-reading nodes (tile indices in read order, first
        position of each node).  Returns (tile indices, node index of each), the array
        form of `transition_readers.boundary_names`.
        """
        if self._owner is None:
            self._owner = {cell: i for i, cells in enumerate(self.tile_cells) for cell in cells}
        owner = self._owner
        flat, node = [], []
        ends = list(starts[1:]) + [len(tiles)]
        for index, (a, b) in enumerate(zip(starts, ends)):
            own = [int(i) for i in tiles[a:b]]
            cells = self.tile_cells[own[0]] if len(own) == 1 else frozenset().union(*(self.tile_cells[i] for i in own))
            wanted = {(k, t - 1) for k, t in cells if t and (k, t - 1) not in cells}
            found = sorted({owner[c] for c in wanted if c in owner} - set(own))
            flat.extend(found)
            node.extend([index] * len(found))
        return np.array(flat, dtype=np.int64), np.array(node, dtype=np.int64)

    def levels(self, kind):
        """Levels of tree `kind` from the source-reading level up to the root."""
        n = self.n
        tile = np.arange(n, dtype=np.int64)
        if kind == 'direct':
            return [Level('leaf', self.names, parent=np.zeros(n, dtype=np.int64), tiles=tile, starts=tile,
                          cells=self.cells, key_cells=self.key_cells, time_cells=self.time_cells),
                    self._root(kind)]
        if kind in ('time_first', 'key_first', 'read_time_first', 'read_key_first'):
            axis = 'time' if 'time' in kind else 'key'
            group = self.time_group if axis == 'time' else self.key_group
            count = self.time_groups if axis == 'time' else self.key_groups
            order = np.argsort(group, kind='stable')
            sizes = np.bincount(group, minlength=count)
            starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
            cells = np.add.reduceat(self.cells[order], starts)
            if axis == 'time':
                time_cells = self.time_group_cells
                key_cells = np.add.reduceat(self.key_cells[order], starts)
            else:
                key_cells = self.key_group_cells
                time_cells = np.add.reduceat(self.time_cells[order], starts)
            branch = dict(parent=np.zeros(count, dtype=np.int64), cells=cells, key_cells=key_cells,
                          time_cells=time_cells)
            if kind.startswith('read_'):
                names = [f'{kind}/{i}' for i in range(count)]
                return [Level('leaf', names, tiles=order, starts=starts, **branch), self._root(kind)]
            names = [f'{kind}/{i}' for i in range(count)]
            # Leaves are kept in group order so that a branch's children are one contiguous slice.
            leaves = Level('leaf', [self.names[i] for i in order], parent=group[order], tiles=order,
                           starts=np.arange(n, dtype=np.int64), cells=self.cells[order],
                           key_cells=self.key_cells[order], time_cells=self.time_cells[order])
            return [leaves, Level('reducer', names, child_starts=starts, **branch), self._root(kind)]
        if kind == 'read_all':
            return [Level('root', [kind], parent=None, tiles=tile, starts=np.zeros(1, dtype=np.int64),
                          cells=np.array([self.cells.sum()]), key_cells=np.array([self.key_units]),
                          time_cells=np.array([self.time_atoms]))]
        if kind.startswith('read_bundle_'):
            # planner.trees: consecutive runs of `size` tiles in tile order, one task each
            size = int(kind.rsplit('_', 1)[1])
            if size >= n:
                raise ValueError('A bundle of every tile is the read_all tree')
            starts = np.arange(0, n, size, dtype=np.int64)
            cells, key_cells, time_cells = [], [], []
            for a in starts:
                owned = frozenset().union(*self.tile_cells[a:a + size])
                cells.append(len(owned))
                key_cells.append(len({k for k, _ in owned}))
                time_cells.append(len({t for _, t in owned}))
            names = [f'{kind}/{i}' for i in range(len(starts))]
            return [Level('leaf', names, parent=np.zeros(len(starts), dtype=np.int64), tiles=tile, starts=starts,
                          cells=np.array(cells), key_cells=np.array(key_cells), time_cells=np.array(time_cells)),
                    self._root(kind)]
        raise ValueError('Unknown tree kind: ' + str(kind))

    def _root(self, kind):
        return Level('root', [kind], parent=None, cells=np.array([self.cells.sum()]),
                     key_cells=np.array([self.key_units]), time_cells=np.array([self.time_atoms]))


class Level:
    """Nodes of one tree level.  `parent` indexes the next level (None for the root).

    A source-reading level has `tiles` (tile indices in read order) and `starts` (the
    first position in `tiles` of each node); a merge level has `child_starts` when its
    children are contiguous slices of the previous level.
    """

    def __init__(self, role, names, *, parent, cells, key_cells, time_cells, tiles=None, starts=None,
                 child_starts=None):
        self.role = role
        self.names = names
        self.count = len(names)
        self.parent = parent
        self.cells = cells
        self.key_cells = key_cells
        self.time_cells = time_cells
        self.tiles = tiles
        self.starts = starts
        self.child_starts = child_starts
        if tiles is not None:
            ends = np.concatenate((starts[1:], [len(tiles)]))
            self.sources = ends - starts
