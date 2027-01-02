"""Conforming triangle meshes with edge adjacency."""

import numpy as np

# The vertices of the three local edges. Edge i lies opposite vertex i.
EDGE_VERTICES = np.array([[1, 2], [2, 0], [0, 1]])


class Mesh:
    """A conforming mesh of triangles whose vertices are listed counterclockwise.

    points          (n_points, 2) coordinates
    triangles       (n_triangles, 3) point numbers
    jacobians       (n_triangles, 2, 2) derivative of the map from the reference triangle
    inverses        (n_triangles, 2, 2) the inverse matrices of the jacobians
    areas           (n_triangles,)
    edges           (n_edges, 2) point numbers, the smaller one first
    edge_lengths    (n_edges,)
    triangle_edges  (n_triangles, 3) edge numbers, edge i opposite vertex i
    edge_triangles  (n_edges, 2) the triangles that share the edge, -1 where there is no second one
    boundary_edges  numbers of the edges that belong to only one triangle
    """

    def __init__(self, points, triangles):
        self.points = np.asarray(points, dtype=float)
        # On large meshes the edge keys below do not fit in 32 bits.
        self.triangles = np.asarray(triangles, dtype=np.int64)
        if not np.array_equal(np.unique(self.triangles), np.arange(len(self.points))):
            raise ValueError("the triangles have to use every point, and only points that exist")

        a, b, c = np.moveaxis(self.points[self.triangles], 1, 0)
        self.jacobians = np.stack([b - a, c - a], axis=2)
        self.areas = np.linalg.det(self.jacobians) / 2
        if not np.all(self.areas > 0):
            raise ValueError("every triangle needs counterclockwise vertices and a positive area")
        self.inverses = np.linalg.inv(self.jacobians)

        # Each edge becomes one integer, because sorting integers is much faster than sorting pairs.
        pairs = np.sort(self.triangles[:, EDGE_VERTICES], axis=2)
        keys = pairs[:, :, 0] * len(self.points) + pairs[:, :, 1]
        keys, numbers, count = np.unique(keys, return_inverse=True, return_counts=True)
        if count.max() > 2:
            raise ValueError("an edge belongs to more than two triangles")
        self.edges = np.column_stack(np.divmod(keys, len(self.points)))
        self.edge_lengths = np.linalg.norm(np.diff(self.points[self.edges], axis=1)[:, 0], axis=1)
        self.triangle_edges = numbers.reshape(-1, 3)

        # After sorting by edge, the triangles of each edge stand next to each other.
        owners = np.argsort(self.triangle_edges, axis=None, kind="stable") // 3
        last = np.cumsum(count) - 1
        self.edge_triangles = np.column_stack([owners[last - count + 1], owners[last]])
        self.edge_triangles[count == 1, 1] = -1
        self.boundary_edges = np.flatnonzero(count == 1)

    def map(self, points, triangles=slice(None)):
        """Coordinates (n_triangles, n_points, 2) of reference points in all or some triangles."""
        first = self.points[self.triangles[triangles, :1]]
        return first + points @ self.jacobians[triangles].transpose(0, 2, 1)

    def map_edges(self, points, edges):
        """Coordinates (n_edges, n_points, 2) of points in [0, 1] along the given edges."""
        start, end = np.moveaxis(self.points[self.edges[edges]], 1, 0)
        return start[:, None] + points[:, None] * (end - start)[:, None]

    def boundary_edges_where(self, condition):
        """Numbers of the boundary edges whose midpoint satisfies condition(x, y)."""
        x, y = self.points[self.edges[self.boundary_edges]].mean(axis=1).T
        return self.boundary_edges[condition(x, y)]

    def boundary_edges_except(self, edges):
        """Numbers of the boundary edges that are not among the given ones."""
        if not np.all(np.isin(edges, self.boundary_edges)):
            raise ValueError("an edge with a flux or traction is not on the boundary")
        return np.setdiff1d(self.boundary_edges, edges)


def refine_uniformly(mesh):
    """Split every triangle into four similar ones by joining the midpoints of its edges.

    Each of them lists its vertices in the same order as the triangle it came from.
    """
    points = np.vstack([mesh.points, mesh.points[mesh.edges].mean(axis=1)])
    a, b, c = mesh.triangles.T
    d, e, f = len(mesh.points) + mesh.triangle_edges.T
    children = (a, f, e), (f, b, d), (e, d, c), (d, e, f)
    return Mesh(points, np.vstack([np.column_stack(child) for child in children]))


def bisect(mesh, marked):
    """Split every marked triangle into four, and others as far as this avoids hanging nodes.

    A triangle is always cut from its first vertex to the midpoint of the opposite edge, which
    becomes the first vertex of both halves. This is newest-vertex bisection. However often it is
    repeated, the triangles that come from one triangle have at most four different shapes.
    """
    split = np.zeros(len(mesh.edges), dtype=bool)
    split[mesh.triangle_edges[marked]] = True
    # A triangle with a midpoint on any edge also needs one on its first edge, which is cut first.
    # That midpoint can be new for the neighbour, so the rule is applied until nothing changes.
    while True:
        first = mesh.triangle_edges[split[mesh.triangle_edges].any(axis=1), 0]
        if split[first].all():
            break
        split[first] = True

    points = np.vstack([mesh.points, mesh.points[mesh.edges[split]].mean(axis=1)])
    middle = np.full(len(mesh.edges), -1)
    middle[split] = np.arange(len(mesh.points), len(points))

    # Each row holds the vertices a, b, c and the midpoints of the edges opposite to them, or -1.
    # The second round cuts the halves from the first one, whose first edges are ab and ca.
    rows = np.hstack([mesh.triangles, middle[mesh.triangle_edges]])
    for _ in range(2):
        cut = rows[:, 3] >= 0
        a, b, c, m, middle_ca, middle_ab = rows[cut].T
        none = np.full(len(m), -1)
        halves = (m, a, b, middle_ab, none, none), (m, c, a, middle_ca, none, none)
        rows = np.vstack([rows[~cut], *(np.column_stack(half) for half in halves)])
    return Mesh(points, rows[:, :3])


def unit_square(n, jitter=0.0, seed=0):
    """A mesh of n by n squares, each cut into two triangles that list their right angle first.

    With jitter, every interior point moves by up to that fraction of the square size in x and y.
    """
    x = np.linspace(0, 1, n + 1)
    points, triangles = grid(x, x)
    if jitter:
        interior = np.all((points > 0) & (points < 1), axis=1)
        shift = np.random.default_rng(seed).uniform(-jitter, jitter, (interior.sum(), 2))
        points[interior] += shift / n
    return Mesh(points, triangles)


def l_shape(n):
    """The square (-1, 1) x (-1, 1) without its quarter x > 0, y < 0, made like unit_square.

    The sides that meet at the corner (0, 0) consist of n edges each.
    """
    # Dividing integers gives coordinates of exactly 0 on the sides at the corner.
    x = np.arange(-n, n + 1) / n
    points, triangles = grid(x, x)
    x, y = points[triangles].mean(axis=1).T
    used, triangles = np.unique(triangles[(x < 0) | (y > 0)], return_inverse=True)
    return Mesh(points[used], triangles)


def grid(x, y):
    """All points (x_i, y_j), and two triangles with the right angle first in every rectangle."""
    points = np.stack(np.meshgrid(x, y, indexing="ij"), axis=2).reshape(-1, 2)
    n = len(y)
    low = np.add.outer(n * np.arange(len(x) - 1), np.arange(n - 1)).ravel()
    right, top, opposite = low + n, low + 1, low + n + 1
    lower, upper = np.column_stack([right, opposite, low]), np.column_stack([top, low, opposite])
    return points, np.vstack([lower, upper])
