"""
Tests for the minimal-distance clustering in downstream_analyses/get_clusters_max_diameter.py.

get_min_pdists_clustering cuts, one at a time, the edge that reduces the summed pairwise distance between leafs in the
same cluster the most. The score of an edge used to count the length of that edge twice for every pair of leafs that
it separates, so that long edges were cut too early.
"""
import random
from itertools import combinations

import pytest

from downstream_analyses.get_clusters_max_diameter import get_min_pdists_clustering_from_nwk_str


class RandomTree:
    """A random tree that is kept separately from the Cluster_Tree, so that distances can be calculated independently."""

    def __init__(self, n_leafs, seed, max_children=4):
        rng = random.Random(seed)
        self.parent = {'root': None}
        self.length = {}
        self.children = {'root': []}
        # Grow the tree by repeatedly giving a random node without children a set of new children
        open_nodes = ['root']
        n_internal = 0
        n_open = 1
        while n_open < n_leafs:
            node = open_nodes.pop(rng.randrange(len(open_nodes)))
            n_children = min(rng.randint(2, max_children), n_leafs - n_open + 1)
            for _ in range(n_children):
                n_internal += 1
                child = 'node_{}'.format(n_internal)
                self.parent[child] = node
                self.children[child] = []
                self.children[node].append(child)
                # Some edges are much longer than others, so that the length of an edge matters for the clustering
                self.length[child] = rng.choice([0.05, 0.3, 1.0, 4.0]) * rng.uniform(0.5, 1.5)
                open_nodes.append(child)
            n_open += n_children - 1
        self.leafs = [node for node, children in self.children.items() if not len(children)]

    def to_newick(self, node='root'):
        label = node if node == 'root' else '{}:{!r}'.format(node, self.length[node])
        if not len(self.children[node]):
            return label
        return '({}){}'.format(','.join(self.to_newick(child) for child in self.children[node]), label)

    def path_to_root(self, node):
        path = [node]
        while self.parent[path[-1]] is not None:
            path.append(self.parent[path[-1]])
        return path

    def distance(self, leaf1, leaf2):
        path1, path2 = self.path_to_root(leaf1), self.path_to_root(leaf2)
        shared = set(path1) & set(path2)
        return sum(self.length[node] for node in path1 + path2 if node not in shared)

    def leafs_below(self, node):
        return {leaf for leaf in self.leafs if node in self.path_to_root(leaf)}


def summed_distance_between(tree, leafs1, leafs2):
    return sum(tree.distance(leaf1, leaf2) for leaf1 in leafs1 for leaf2 in leafs2)


def summed_distance_within(tree, clusters):
    return sum(tree.distance(leaf1, leaf2) for cluster in clusters for leaf1, leaf2 in combinations(cluster, 2))


def largest_possible_saving(tree, clusters):
    """The largest reduction of the summed within-cluster distance that cutting one more edge can give."""
    largest = 0.0
    for cluster in clusters:
        cluster = set(cluster)
        for node in tree.length:
            below = cluster & tree.leafs_below(node)
            largest = max(largest, summed_distance_between(tree, below, cluster - below))
    return largest


def test_cuts_the_edge_that_saves_most_distance_rather_than_the_longest_edge():
    # Cutting off 'a' separates 3 pairs of leafs, with a summed distance of 28. Cutting above 'n1' separates 4 pairs,
    # with a summed distance of 36. The edge above 'a' is ten times as long as the one above 'n1', though.
    nwk_str = "(a:5,(c:4,d:4)n1:0.5,b:4)r;"
    clusterings, cut_edges = get_min_pdists_clustering_from_nwk_str(nwk_str, n_clusters=2, verbose=False)
    assert cut_edges == [('n1', 'r')]
    assert sorted(sorted(cluster) for cluster in clusterings['annot_bnsi_cluster_n2']) == [['a', 'b'], ['c', 'd']]


def test_footfall_clustering_still_cuts_the_edge_with_most_footfall():
    # The footfall of an edge is the number of leaf-pairs that are connected over it, times its length. That is 15 for
    # the edge above 'a' and 2 for the edge above 'n1'.
    nwk_str = "(a:5,(c:4,d:4)n1:0.5,b:4)r;"
    clusterings, cut_edges = get_min_pdists_clustering_from_nwk_str(nwk_str, n_clusters=2, verbose=False,
                                                                    footfall=True)
    assert cut_edges == [('a', 'r')]
    assert sorted(sorted(cluster) for cluster in clusterings['annot_bnsi_cluster_n2']) == [['a'], ['b', 'c', 'd']]


@pytest.mark.parametrize('seed', range(8))
def test_every_cut_gives_the_largest_possible_saving(seed):
    tree = RandomTree(n_leafs=14, seed=seed)
    n_leafs = len(tree.leafs)
    clusterings, cut_edges = get_min_pdists_clustering_from_nwk_str(tree.to_newick() + ';', n_clusters=n_leafs,
                                                                    verbose=False)
    assert len(cut_edges) == n_leafs - 1

    clusters = [tree.leafs]
    for n_clusters in range(2, n_leafs + 1):
        new_clusters = clusterings['annot_bnsi_cluster_n{}'.format(n_clusters)]
        assert sorted(leaf for cluster in new_clusters for leaf in cluster) == sorted(tree.leafs)
        saving = summed_distance_within(tree, clusters) - summed_distance_within(tree, new_clusters)
        assert saving == pytest.approx(largest_possible_saving(tree, clusters), rel=1e-9)
        clusters = new_clusters


@pytest.mark.parametrize('nwk_str, expected_edge', [
    # The two edges at a root with two children separate the same leafs, so they have the same saving
    ("((a:1,b:1)n1:3,(c:1,d:1)n2:0.5)r;", ('n1', 'r')),
    ("((a:1,b:1)n1:0.5,(c:1,d:1)n2:3)r;", ('n2', 'r')),
    # The same holds for the edges on both sides of an internal node with one child
    ("(((a:1,b:1)n1:0.5)n3:3,c:1,d:1)r;", ('n3', 'r')),
    ("(((a:1,b:1)n1:3)n3:0.5,c:1,d:1)r;", ('n1', 'n3')),
    # Edges that are equally long as well are taken in depth-first order
    ("((a:1,b:1)n1:2,(c:1,d:1)n2:2)r;", ('n1', 'r')),
])
def test_longest_edge_is_cut_among_edges_with_the_same_saving(nwk_str, expected_edge):
    clusterings, cut_edges = get_min_pdists_clustering_from_nwk_str(nwk_str, n_clusters=2, verbose=False)
    assert cut_edges == [expected_edge]
    assert sorted(sorted(cluster) for cluster in clusterings['annot_bnsi_cluster_n2']) == [['a', 'b'], ['c', 'd']]


def test_cells_on_the_same_node_count_as_separate_leafs():
    # With one cell per leaf, cutting above 'n1' saves 36 and cutting off 'a' saves 28. With 5 cells on 'a', cutting
    # off 'a' separates 15 pairs with a summed distance of 5 * 28 = 140, while cutting above 'n1' separates 12 pairs
    # with a summed distance of 5 * 9.5 * 2 + 8.5 * 2 = 112.
    nwk_str = "(a:5,(c:4,d:4)n1:0.5,b:4)r;"
    clusterings, cut_edges = get_min_pdists_clustering_from_nwk_str(nwk_str, n_clusters=2, verbose=False,
                                                                    node_id_to_n_cells={'a': 5})
    assert cut_edges == [('a', 'r')]
