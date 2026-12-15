import time
from typing import Any, Callable, Dict, Union

import networkx as nx
import pytest
from arango.exceptions import DocumentInsertError
from phenolrs.networkx.typings import (
    DiGraphAdjDict,
    GraphAdjDict,
    MultiDiGraphAdjDict,
    MultiGraphAdjDict,
)

import nx_arangodb as nxadb
from nx_arangodb.classes.dict.adj import AdjListOuterDict, EdgeAttrDict, EdgeKeyDict
from nx_arangodb.classes.dict.graph import GRAPH_FIELD
from nx_arangodb.classes.dict.node import NodeAttrDict, NodeDict

from .conftest import create_grid_graph, create_line_graph, db, get_db, run_gpu_tests

G_NX: nx.Graph = nx.karate_club_graph()
G_NX_digraph = nx.DiGraph(G_NX)
G_NX_multigraph = nx.MultiGraph(G_NX)
G_NX_multidigraph = nx.MultiDiGraph(G_NX)


def assert_remote_dict(G: nxadb.Graph) -> None:
    assert isinstance(G._node, NodeDict)
    assert isinstance(G._adj, AdjListOuterDict)


def extract_arangodb_key(adb_id: str) -> str:
    return adb_id.split("/")[1]


def assert_same_dict_values(
    d1: dict[str | int, float], d2: dict[str | int, float], digit: int
) -> None:
    if type(next(iter(d1.keys()))) == int:
        d1 = {f"person/{k}": v for k, v in d1.items()}

    if type(next(iter(d2.keys()))) == int:
        d2 = {f"person/{k}": v for k, v in d2.items()}

    d1_keys = set(d1.keys())
    d2_keys = set(d2.keys())
    difference = d1_keys ^ d2_keys
    assert difference == set(), "Dictionaries have different keys"

    for key in d1:
        m = f"Values for key '{key}' are not equal up to digit {digit}"
        assert round(d1[key], digit) == round(d2[key], digit), m


def assert_bc(d1: dict[str | int, float], d2: dict[str | int, float]) -> None:
    assert d1
    assert d2
    assert_same_dict_values(d1, d2, 14)


def assert_pagerank(
    d1: dict[str | int, float], d2: dict[str | int, float], digit: int = 15
) -> None:
    assert d1
    assert d2
    assert_same_dict_values(d1, d2, digit)


def test_db(load_karate_graph: Any) -> None:
    assert db.version()


@pytest.mark.parametrize(
    "graph_cls",
    [
        (nxadb.Graph),
        (nxadb.DiGraph),
        (nxadb.MultiGraph),
        (nxadb.MultiDiGraph),
    ],
)
def test_adb_graph_init(graph_cls: type[nxadb.Graph]) -> None:
    G = graph_cls(name="TestGraph")
    assert G.name == "TestGraph"

    # Rename of an adb graph is not allowed
    with pytest.raises(ValueError):
        G.name = "RenamedTestGraph"


def test_multiple_graph_sessions():
    db_1_name = "test_db_1"
    db_2_name = "test_db_2"

    db.delete_database(db_1_name, ignore_missing=True)
    db.delete_database(db_2_name, ignore_missing=True)

    db.create_database(db_1_name)
    db.create_database(db_2_name)

    db_1 = get_db(db_1_name)
    db_2 = get_db(db_2_name)

    G_1 = nxadb.Graph(name="TestGraph", db=db_1)
    G_2 = nxadb.Graph(name="TestGraph", db=db_2)

    G_1.add_node(1, foo="bar")
    G_1.add_node(2)
    G_1.add_edge(1, 2)

    G_2.add_node(1)
    G_2.add_node(2)
    G_2.add_node(3)
    G_2.add_edge(1, 2)
    G_2.add_edge(2, 3)

    res_1 = nx.pagerank(G_1)
    res_2 = nx.pagerank(G_2)

    assert len(res_1) == 2
    assert len(res_2) == 3


def test_load_graph_from_nxadb():
    graph_name = "KarateGraph"

    db.delete_graph(graph_name, drop_collections=True, ignore_missing=True)

    _ = nxadb.Graph(
        name=graph_name,
        incoming_graph_data=G_NX,
        default_node_type="person",
        write_async=False,
    )

    assert db.has_graph(graph_name)
    assert db.has_collection("person")
    assert db.has_collection("person_to_person")
    assert db.collection("person").count() == len(G_NX.nodes)
    assert db.collection("person_to_person").count() == len(G_NX.edges)

    db.delete_graph(graph_name, drop_collections=True)


def test_load_graph_from_nxadb_as_smart_graph():
    graph_name = "SmartKarateGraph"

    db.delete_graph(graph_name, drop_collections=True, ignore_missing=True)
    db.create_graph(
        graph_name,
        smart=True,
        smart_field="club",
        edge_definitions=[
            {
                "edge_collection": "smart_person_to_smart_person",
                "from_vertex_collections": ["smart_person"],
                "to_vertex_collections": ["smart_person"],
            }
        ],
    )

    # Small preprocessing to remove whitespaces from club names,
    # as smart graphs do not allow whitespaces in smart fields
    G_NX_copy = G_NX.copy()
    for _, node in G_NX_copy.nodes(data=True):
        node["club"] = node["club"].replace(" ", "")

    G = nxadb.Graph(
        name=graph_name,
        incoming_graph_data=G_NX_copy,
        write_async=False,
    )

    assert db.has_graph(graph_name)
    assert db.has_collection("smart_person")
    assert db.has_collection("smart_person_to_smart_person")
    assert db.collection("smart_person").count() == len(G_NX_copy.nodes)
    assert db.collection("smart_person_to_smart_person").count() == len(G_NX_copy.edges)

    assert db.has_document("smart_person/Mr.Hi:0")

    with pytest.raises(DocumentInsertError):
        G.add_node(35, club="Officer")

    with pytest.raises(DocumentInsertError):
        G.add_node("35", club="Officer")

    with pytest.raises(DocumentInsertError):
        G.add_node("smart_person/35", club="Officer")

    with pytest.raises(DocumentInsertError):
        G.add_node("smart_person/Officer:35", club="officer")

    with pytest.raises(DocumentInsertError):
        G.add_node("smart_person/Officer", club="Officer")

    assert G.nodes["Mr.Hi:0"]["club"] == "Mr.Hi"
    G.add_node("Officer:35", club="Officer")
    assert G.nodes["smart_person/Officer:35"]["club"] == "Officer"

    assert G["Mr.Hi:0"]["Mr.Hi:1"]["weight"] == 4
    G.add_edge("Mr.Hi:0", "Officer:35", weight=5)
    assert G["Mr.Hi:0"]["Officer:35"]["weight"] == 5

    G.add_nodes_from(
        [("Officer:36", {"club": "Officer"}), ("Mr.Hi:37", {"club": "Mr.Hi"})]
    )
    assert G.has_node("Officer:36")
    assert G.has_node("Mr.Hi:37")

    assert db.collection("smart_person").properties()["smart"]

    G = nxadb.Graph(
        name=graph_name,
        incoming_graph_data=G_NX_copy,
        write_async=False,
        overwrite_graph=True,
    )

    assert db.collection("smart_person").properties()["smart"]
    assert G.nodes["Mr.Hi:0"]["club"] == "Mr.Hi"

    db.delete_graph(graph_name, drop_collections=True)


def test_load_graph_from_nxadb_w_specific_edge_attribute():
    graph_name = "KarateGraph"

    db.delete_graph(graph_name, drop_collections=True, ignore_missing=True)

    graph = nxadb.Graph(
        name=graph_name,
        incoming_graph_data=G_NX,
        default_node_type="person",
        edge_collections_attributes={"weight"},
        write_async=False,
    )
    # TODO: re-enable this line as soon as CPU based data caching is implemented
    # graph._adj._fetch_all()

    for _from, adj in graph._adj.items():
        for _to, edge in adj.items():
            assert "weight" in edge
            assert isinstance(edge["weight"], (int, float))

    # call without specifying weight, fallback to weight: 1 for each
    nx.pagerank(graph)

    # call with specifying weight
    nx.pagerank(graph, weight="weight")

    db.delete_graph(graph_name, drop_collections=True)


def test_load_graph_from_nxadb_w_not_available_edge_attribute():
    graph_name = "KarateGraph"

    db.delete_graph(graph_name, drop_collections=True, ignore_missing=True)

    graph = nxadb.Graph(
        name=graph_name,
        incoming_graph_data=G_NX,
        default_node_type="person",
        # This will lead to weight not being loaded into the edge data
        edge_collections_attributes={"_id"},
        write_async=False,
    )

    # Should just succeed without any errors (fallback to weight: 1 as above)
    nx.pagerank(graph, weight="weight_does_not_exist")

    db.delete_graph(graph_name, drop_collections=True)


def test_load_graph_with_non_default_weight_attribute():
    graph_name = "LineGraph"

    db.delete_graph(graph_name, drop_collections=True, ignore_missing=True)

    graph = create_line_graph(load_attributes={"my_custom_weight"})
    res_custom = nx.pagerank(graph, weight="my_custom_weight")
    res_default = nx.pagerank(graph)

    # to check that the results are different in case of different weights
    # custom specified weights vs. fallback default weight to 1
    assert res_custom != res_default

    db.delete_graph(graph_name, drop_collections=True)


@pytest.mark.parametrize(
    "algorithm_func, assert_func, affected_by_symmetry",
    [
        (nx.betweenness_centrality, assert_bc, True),
        (nx.pagerank, assert_pagerank, False),
    ],
)
def test_algorithm(
    algorithm_func: Callable[..., Any],
    assert_func: Callable[..., Any],
    affected_by_symmetry: bool,
    load_karate_graph: Any,
) -> None:
    def assert_func_should_fail(
        r1: dict[str | int, float], r2: dict[str | int, float]
    ) -> None:
        assert r1 != r2
        assert len(r1) == len(r2)
        with pytest.raises(AssertionError):
            assert_func(r1, r2)

    def assert_symmetry_differences(
        r1: dict[str | int, float], r2: dict[str | int, float], should_be_equal: bool
    ) -> None:
        if should_be_equal:
            assert_func(r1, r2)
            return

        assert_func_should_fail(r1, r2)

    G_1 = G_NX
    G_2 = nxadb.Graph(incoming_graph_data=G_1)
    G_3 = nxadb.Graph(name="KarateGraph")
    G_4 = nxadb.DiGraph(name="KarateGraph", symmetrize_edges=True)
    G_5 = nxadb.DiGraph(name="KarateGraph", symmetrize_edges=False)
    G_6 = nxadb.MultiGraph(name="KarateGraph")
    G_7 = nxadb.MultiDiGraph(name="KarateGraph", symmetrize_edges=True)
    G_8 = nxadb.MultiDiGraph(name="KarateGraph", symmetrize_edges=False)

    for G in [G_3, G_4, G_5, G_6, G_7, G_8]:
        assert_remote_dict(G)

    r_1 = algorithm_func(G_1)
    r_2 = algorithm_func(G_2)
    r_3 = algorithm_func(G_1, backend="arangodb")
    r_4 = algorithm_func(G_2, backend="arangodb")

    assert all([r_1, r_2, r_3, r_4])
    assert_func(r_1, r_2)
    assert_func(r_2, r_3)
    assert_func(r_3, r_4)

    r_7 = algorithm_func(G_3)
    assert_remote_dict(G_3)
    r_7_orig = algorithm_func.orig_func(G_3)  # type: ignore
    assert_remote_dict(G_3)

    r_8 = algorithm_func(G_4)
    assert_remote_dict(G_4)
    r_8_orig = algorithm_func.orig_func(G_4)  # type: ignore
    assert_remote_dict(G_4)

    r_9 = algorithm_func(G_5)
    assert_remote_dict(G_5)
    r_9_orig = algorithm_func.orig_func(G_5)  # type: ignore
    assert_remote_dict(G_5)

    r_10 = algorithm_func(nx.DiGraph(incoming_graph_data=G_NX))

    r_11 = algorithm_func(G_6)
    assert_remote_dict(G_6)
    r_11_orig = algorithm_func.orig_func(G_6)  # type: ignore
    assert_remote_dict(G_6)

    r_12 = algorithm_func(G_7)
    assert_remote_dict(G_7)
    r_12_orig = algorithm_func.orig_func(G_7)  # type: ignore
    assert_remote_dict(G_7)

    r_13 = algorithm_func(G_8)
    assert_remote_dict(G_8)
    r_13_orig = algorithm_func.orig_func(G_8)  # type: ignore
    assert_remote_dict(G_8)

    assert_func(r_7, r_7_orig)
    assert_func(r_7, r_1)
    assert_func(r_7, r_8)

    assert_symmetry_differences(r_8, r_8_orig, should_be_equal=not affected_by_symmetry)
    assert_func_should_fail(r_8, r_9)

    assert_func(r_9, r_9_orig)
    assert_symmetry_differences(
        r_8_orig, r_9_orig, should_be_equal=affected_by_symmetry
    )

    assert_func(r_8, r_10)
    assert_symmetry_differences(
        r_8_orig, r_10, should_be_equal=not affected_by_symmetry
    )

    assert_func(r_11, r_7)
    assert_func(r_11, r_7)
    assert_func(r_11, r_11_orig)

    assert_symmetry_differences(
        r_12, r_12_orig, should_be_equal=not affected_by_symmetry
    )
    assert_func_should_fail(r_12, r_13)

    assert_func(r_13, r_13_orig)
    assert_symmetry_differences(
        r_12_orig, r_13_orig, should_be_equal=affected_by_symmetry
    )

    assert_func(r_12, r_8)
    assert_func(r_12_orig, r_8_orig)

    assert_func(r_13, r_9)
    assert_func(r_13_orig, r_9_orig)


def test_shortest_path(load_karate_graph: Any) -> None:
    G_1 = nxadb.Graph(name="KarateGraph")
    G_2 = nxadb.DiGraph(name="KarateGraph")

    r_1 = nx.shortest_path(G_1, source="person/0", target="person/33")
    r_2 = nx.shortest_path(G_1, source="person/0", target="person/33", weight="weight")
    r_3 = nx.shortest_path(G_2, source="person/0", target="person/33")
    r_4 = nx.shortest_path(G_2, source="person/0", target="person/33", weight="weight")

    r_5 = nx.shortest_path.orig_func(
        G_1, source="person/0", target="person/33", weight="weight"
    )
    r_6 = nx.shortest_path.orig_func(
        G_2, source="person/0", target="person/33", weight="weight"
    )

    assert r_1 == r_3
    assert r_2 == r_4 == r_5 == r_6
    assert r_1 != r_2
    assert r_3 != r_4


def create_graph_with_isolated_vertex(graph_cls: type[nxadb.Graph]) -> nxadb.Graph:
    graph_name = "IsolatedVertexGraph"
    db.delete_graph(graph_name, drop_collections=True, ignore_missing=True)
    G_nx = nx.Graph([(0, 1), (1, 2)])
    G_nx.add_node(3)  # no edges
    return graph_cls(
        name=graph_name,
        incoming_graph_data=G_nx,
        default_node_type="node",
        write_async=False,
    )


def test_add_isolated_vertices() -> None:
    graph = create_graph_with_isolated_vertex(nxadb.Graph)
    *_, vertex_ids_to_index, _ = nxadb.classes.function.get_arangodb_graph(
        adb_graph=graph.adb_graph,
        load_node_dict=False,
        load_adj_dict=False,
        load_coo=True,
        edge_collections_attributes=set(),
        load_all_vertex_attributes=False,
        load_all_edge_attributes=True,
        is_directed=False,
        is_multigraph=False,
        symmetrize_edges_if_directed=False,
        read_parallelism=graph.read_parallelism,
        read_batch_size=graph.read_batch_size,
    )
    assert "node/3" not in vertex_ids_to_index

    nxadb.classes.function.add_isolated_vertices(
        db, graph.adb_graph, vertex_ids_to_index
    )
    assert sorted(vertex_ids_to_index) == ["node/0", "node/1", "node/2", "node/3"]
    assert sorted(vertex_ids_to_index.values()) == [0, 1, 2, 3]

    db.delete_graph(graph.name, drop_collections=True)


@pytest.mark.parametrize("graph_cls", [nxadb.Graph, nxadb.DiGraph])
def test_gpu_pagerank_keeps_isolated_vertices(graph_cls: type[nxadb.Graph]) -> None:
    if not run_gpu_tests:
        pytest.skip("GPU tests are disabled")

    graph = create_graph_with_isolated_vertex(graph_cls)
    res_gpu = nx.pagerank(graph)
    res_cpu = nx.pagerank(graph, use_gpu=False)

    assert graph.nxcg_graph is not None
    assert graph.nxcg_graph.number_of_nodes() == 4
    assert_pagerank(res_gpu, res_cpu, 5)

    db.delete_graph(graph.name, drop_collections=True)


@pytest.mark.parametrize(
    "graph_cls",
    [
        (nxadb.Graph),
        (nxadb.DiGraph),
        (nxadb.MultiGraph),
        (nxadb.MultiDiGraph),
    ],
)
def test_gpu_pagerank(graph_cls: type[nxadb.Graph]) -> None:
    if not run_gpu_tests:
        pytest.skip("GPU tests are disabled")

    graph = create_grid_graph(graph_cls)

    assert nxadb.convert.GPU_AVAILABLE is True
    assert nx.config.backends.arangodb.use_gpu is True
    assert graph.nxcg_graph is None

    # 1. GPU
    start_gpu = time.time()
    res_gpu = nx.pagerank(graph)
    gpu_time = time.time() - start_gpu

    assert graph.nxcg_graph is not None
    assert graph.nxcg_graph.number_of_nodes() == 250000
    assert graph.nxcg_graph.number_of_edges() == 499000

    # 2. GPU (cached)
    assert graph.use_nxcg_cache is True

    start_gpu_cached = time.time()
    res_gpu_cached = nx.pagerank(graph)
    gpu_cached_time = time.time() - start_gpu_cached

    assert gpu_cached_time < gpu_time
    assert_pagerank(res_gpu, res_gpu_cached, 10)

    # 3. GPU (disable cache)
    graph.use_nxcg_cache = False

    start_gpu_no_cache = time.time()
    res_gpu_no_cache = nx.pagerank(graph)
    gpu_no_cache_time = time.time() - start_gpu_no_cache

    assert gpu_cached_time < gpu_no_cache_time
    assert_pagerank(res_gpu_cached, res_gpu_no_cache, 10)

    # 4. CPU (with use_gpu=False)
    start_cpu_force_no_gpu = time.time()
    res_cpu_force_no_gpu = nx.pagerank(graph, use_gpu=False)
    cpu_force_no_gpu_time = time.time() - start_cpu_force_no_gpu

    # 5. CPU
    assert graph.nxcg_graph is not None
    graph.clear_nxcg_cache()
    assert graph.nxcg_graph is None
    nx.config.backends.arangodb.use_gpu = False

    start_cpu = time.time()
    res_cpu = nx.pagerank(graph)
    cpu_time = time.time() - start_cpu
    assert_pagerank(res_cpu, res_cpu_force_no_gpu, 10)

    assert graph.nxcg_graph is None
    m = "GPU execution should be faster than CPU execution"
    assert gpu_time < cpu_time, m
    assert gpu_time < cpu_force_no_gpu_time, m
    assert gpu_no_cache_time < cpu_time, m
    assert gpu_no_cache_time < cpu_force_no_gpu_time, m
    assert_pagerank(res_gpu_no_cache, res_cpu, 10)


@pytest.mark.parametrize(
    "graph_cls",
    [
        (nxadb.Graph),
        (nxadb.DiGraph),
        (nxadb.MultiGraph),
        (nxadb.MultiDiGraph),
    ],
)
def test_node_dict_update_existing_single_collection(
    load_karate_graph: Any, graph_cls: type[nxadb.Graph]
) -> None:
    # This tests uses the existing nodes and updates each
    # of them using the update method using a single collection
    G_1 = nxadb.Graph(name="KarateGraph", foo="bar", use_arango_views=True)

    nodes_ids_list = G_1.nodes
    local_nodes_dict = {}

    for node_id in nodes_ids_list:
        local_nodes_dict[node_id] = {"extraValue": extract_arangodb_key(node_id)}

    G_1.nodes.update(local_nodes_dict)

    col = db.collection("person")
    col_docs = col.all()

    # Check if the extraValue attribute was added to each document in the database
    for doc in col_docs:
        assert "extraValue" in doc
        assert doc["extraValue"] == doc["_key"]

    # Check if the extraValue attribute was added to each document in the local cache
    for node_id in nodes_ids_list:
        assert "extraValue" in G_1._node.data[node_id]
        assert G_1.nodes[node_id]["extraValue"] == extract_arangodb_key(node_id)


@pytest.mark.parametrize(
    "graph_cls",
    [
        (nxadb.Graph),
        (nxadb.DiGraph),
        (nxadb.MultiGraph),
        (nxadb.MultiDiGraph),
    ],
)
def test_node_dict_update_multiple_collections(
    load_two_relation_graph: Any, graph_cls: type[nxadb.Graph]
) -> None:
    # This tests uses the existing nodes and updates each
    # of them using the update method using two collections
    graph_name = "IntegrationTestTwoRelationGraph"
    v_1_name = graph_name + "_v1"
    v_2_name = graph_name + "_v2"
    e_1_name = graph_name + "_e1"
    e_2_name = graph_name + "_e2"

    # assert that those collections are empty
    assert db.collection(v_1_name).count() == 0
    assert db.collection(v_2_name).count() == 0
    assert db.collection(e_1_name).count() == 0
    assert db.collection(e_2_name).count() == 0

    G_1 = graph_cls(name=graph_name, default_node_type=v_1_name, use_arango_views=True)
    assert len(G_1.nodes) == 0
    assert len(G_1.edges) == 0

    # inserts into first collection (by default)
    new_nodes_v1: Dict[str, Dict[str, Any]] = {"0": {}, "1": {}, "2": {}}
    # needs to be inserted into second collection
    new_nodes_v2: Dict[str, Dict[str, Any]] = {
        f"{v_2_name}/3": {},
        f"{v_2_name}/4": {},
        f"{v_2_name}/5": {},
    }

    G_1.nodes.update(new_nodes_v1)
    G_1.nodes.update(new_nodes_v2)

    assert db.collection(v_1_name).count() == 3
    assert db.collection(v_2_name).count() == 3

    # check that local nodes in cache must have 6 elements
    assert len(G_1.nodes) == 6
    # check that keys are present
    # loop three times
    for i in range(0, 3):
        assert f"{v_1_name}/{str(i)}" in G_1.nodes

    for i in range(3, 6):
        assert f"{v_2_name}/{i}" in G_1.nodes


@pytest.mark.parametrize(
    "graph_cls",
    [
        (nxadb.Graph),
        (nxadb.DiGraph),
    ],
)
def test_edge_adj_dict_update_existing_single_collection_graph_and_digraph(
    load_karate_graph: Any, graph_cls: type[nxadb.Graph]
) -> None:
    G_1 = graph_cls(name="KarateGraph", foo="bar", use_arango_views=True)

    local_adj = G_1.adj
    local_edges_dict: Union[GraphAdjDict | DiGraphAdjDict] = {}
    if graph_cls == nxadb.Graph:
        local_edges_dict = GraphAdjDict()
    elif graph_cls == nxadb.DiGraph:
        local_edges_dict = DiGraphAdjDict()

    for from_doc_id, target_dict in local_adj.items():
        for to_doc_id, edge_doc in target_dict.items():
            edge_doc_id = edge_doc["_id"]
            if from_doc_id not in local_edges_dict:
                local_edges_dict[from_doc_id] = {}

            local_edges_dict[from_doc_id][to_doc_id] = {
                "_id": edge_doc_id,
                "extraValue": edge_doc["_key"],
                "newDict": {"foo": "bar"},
            }

    G_1.adj.update(local_edges_dict)

    edge_col = db.collection("knows")
    edge_col_docs = edge_col.all()

    # Check if the attributes were added to each document in the database
    for doc in edge_col_docs:
        assert "extraValue" in doc
        assert doc["extraValue"] == doc["_key"]
        assert "newDict" in doc
        assert doc["newDict"] == {"foo": "bar"}
        assert "weight" in doc

    # Check if the attributes were added to each document in the local cache
    for from_doc_id, target_dict in local_edges_dict.items():
        for to_doc_id, edge_doc in target_dict.items():
            key = extract_arangodb_key(edge_doc["_id"])

            adj_edge = G_1._adj.data[from_doc_id].data[to_doc_id].data
            assert adj_edge["extraValue"] == key
            assert db.document(edge_doc["_id"])["extraValue"] == key
            assert "_rev" not in adj_edge

            assert isinstance(adj_edge["newDict"], EdgeAttrDict)
            G_1.adj[from_doc_id][to_doc_id]["newDict"]["foo"] = "foo"
            assert db.document(edge_doc["_id"])["newDict"] == {"foo": "foo"}

            if G_1.is_directed():
                pred_edge = G_1._pred.data[to_doc_id].data[from_doc_id].data
                assert pred_edge["extraValue"] == key
                assert "_rev" not in pred_edge

                assert isinstance(pred_edge["newDict"], EdgeAttrDict)
                assert pred_edge["newDict"]["foo"] == "foo"
            else:
                reverse_adj_edge = G_1._adj.data[to_doc_id].data[from_doc_id].data
                assert reverse_adj_edge["extraValue"] == key
                assert "_rev" not in reverse_adj_edge

                assert isinstance(reverse_adj_edge["newDict"], EdgeAttrDict)
                assert reverse_adj_edge["newDict"]["foo"] == "foo"


@pytest.mark.parametrize(
    "graph_cls",
    [
        (nxadb.MultiGraph),
        (nxadb.MultiDiGraph),
    ],
)
def test_edge_adj_dict_update_existing_single_collection_MultiGraph_and_MultiDiGraph(
    load_karate_graph: Any, graph_cls: type[nxadb.Graph]
) -> None:
    G_1 = graph_cls(name="KarateGraph", foo="bar", use_arango_views=True)

    local_adj = G_1.adj
    local_edges_dict: Union[MultiGraphAdjDict | MultiDiGraphAdjDict] = {}
    if graph_cls == nxadb.MultiGraph:
        local_edges_dict = MultiGraphAdjDict()
    elif graph_cls == nxadb.MultiDiGraph:
        local_edges_dict = MultiDiGraphAdjDict()

    for from_doc_id, target_dict in local_adj.items():
        for to_doc_id, edge_dict in target_dict.items():
            for edge_id, edge_doc in edge_dict.items():
                if from_doc_id not in local_edges_dict:
                    local_edges_dict[from_doc_id] = {}

                if to_doc_id not in local_edges_dict[from_doc_id]:
                    local_edges_dict[from_doc_id][to_doc_id] = {}

                local_edges_dict[from_doc_id][to_doc_id][edge_id] = {
                    "_id": edge_doc["_id"],
                    "extraValue": edge_doc["_key"],
                    "newDict": {"foo": "bar"},
                }

    G_1.adj.update(local_edges_dict)

    edge_col = db.collection("knows")
    edge_col_docs = edge_col.all()

    # Check if the attributes were added to each document in the database
    for doc in edge_col_docs:
        assert "extraValue" in doc
        assert doc["extraValue"] == doc["_key"]
        assert "newDict" in doc
        assert doc["newDict"] == {"foo": "bar"}
        assert "weight" in doc

    # Check if the attributes were added to each document in the local cache
    for from_doc_id, target_dict in local_edges_dict.items():
        for to_doc_id, edge_dict in target_dict.items():
            for edge_id, edge_doc in edge_dict.items():
                key = extract_arangodb_key(edge_doc["_id"])

                adj_edge = G_1._adj.data[from_doc_id].data[to_doc_id].data[edge_id].data
                assert adj_edge["extraValue"] == key
                assert db.document(edge_doc["_id"])["extraValue"] == key

                assert isinstance(adj_edge["newDict"], EdgeAttrDict)
                G_1.adj[from_doc_id][to_doc_id][edge_id]["newDict"]["foo"] = "foo"
                assert db.document(edge_doc["_id"])["newDict"] == {"foo": "foo"}

                if G_1.is_directed():
                    pred_edge = (
                        G_1._pred.data[to_doc_id].data[from_doc_id].data[edge_id].data
                    )
                    assert pred_edge["extraValue"] == key
                    assert "_rev" not in pred_edge

                    assert isinstance(pred_edge["newDict"], EdgeAttrDict)
                    assert pred_edge["newDict"]["foo"] == "foo"
                else:
                    reverse_adj_edge = (
                        G_1._adj.data[to_doc_id].data[from_doc_id].data[edge_id].data
                    )
                    assert reverse_adj_edge["extraValue"] == key
                    assert "_rev" not in reverse_adj_edge

                    assert isinstance(reverse_adj_edge["newDict"], EdgeAttrDict)
                    assert reverse_adj_edge["newDict"]["foo"] == "foo"


def test_edge_dict_update_multiple_collections(load_two_relation_graph: Any) -> None:
    graph_name = "IntegrationTestTwoRelationGraph"
    v_1_name = graph_name + "_v1"
    v_2_name = graph_name + "_v2"
    e_1_name = graph_name + "_e1"
    e_2_name = graph_name + "_e2"

    assert db.collection(v_1_name).count() == 0
    assert db.collection(v_2_name).count() == 0
    assert db.collection(e_1_name).count() == 0
    assert db.collection(e_2_name).count() == 0

    G_1 = nxadb.Graph(
        name=graph_name, default_node_type=v_1_name, use_arango_views=True
    )
    assert len(G_1.nodes) == 0
    assert len(G_1.edges) == 0

    # inserts into first collection (by default)
    new_edges_dict: GraphAdjDict = {
        graph_name
        + "_v1/1": {
            graph_name + "_v1/2": {"_id": e_1_name + "/1"},
            graph_name + "_v1/3": {"_id": e_1_name + "/2"},
        },
        graph_name
        + "_v2/1": {
            graph_name + "_v1/2": {"_id": e_2_name + "/1"},
            graph_name + "_v1/3": {"_id": e_2_name + "/2"},
        },
    }

    G_1.adj.update(new_edges_dict)

    # _adj list is not responsible for maintaining the vertex collections
    assert db.collection(v_1_name).count() == 0
    assert db.collection(v_2_name).count() == 0

    assert db.collection(e_1_name).count() == 2
    assert db.collection(e_2_name).count() == 2

    # Check that the edge ids are present in the database
    assert db.has_document({"_id": e_1_name + "/1"})
    assert db.has_document({"_id": e_1_name + "/2"})
    assert db.has_document({"_id": e_2_name + "/1"})
    assert db.has_document({"_id": e_2_name + "/2"})

    # Check local state
    assert len(G_1.nodes) == 0
    assert len(G_1.edges) == 4

    local_edge_cache = G_1._adj
    assert f"{v_1_name}/{1}" in local_edge_cache
    assert f"{v_2_name}/{1}" in local_edge_cache
    assert f"{v_1_name}/{2}" in local_edge_cache[f"{v_1_name}/{1}"]
    assert f"{v_1_name}/{3}" in local_edge_cache[f"{v_1_name}/{1}"]
    assert f"{v_1_name}/{2}" in local_edge_cache[f"{v_2_name}/{1}"]
    assert f"{v_1_name}/{3}" in local_edge_cache[f"{v_2_name}/{1}"]


@pytest.mark.parametrize(
    "graph_cls",
    [
        (nxadb.Graph),
        (nxadb.DiGraph),
    ],
)
def test_edge_adj_inner_dict_update_existing_single_collection(
    load_karate_graph: Any, graph_cls: type[nxadb.Graph]
) -> None:
    G_1 = graph_cls(name="KarateGraph", foo="bar", use_arango_views=True)

    local_adj = G_1.adj
    local_inner_edges_dict: GraphAdjDict = {}
    from_doc_id_to_use: str = "person/9"

    target_dict = local_adj[from_doc_id_to_use]
    for to_doc_id, edge_doc in target_dict.items():
        # will contain three items/documents
        edge_doc_id = edge_doc["_id"]
        local_inner_edges_dict[to_doc_id] = {
            "_id": edge_doc_id,
            "extraValue": edge_doc["_key"],
        }

    G_1.adj[from_doc_id_to_use].update(local_inner_edges_dict)

    edge_col = db.collection("knows")
    edge_col_docs = edge_col.all()

    # Check if the extraValue attribute was added to requested docs in ADB
    for doc in edge_col_docs:
        if doc["_from"] == from_doc_id_to_use:
            assert "extraValue" in doc
            assert doc["extraValue"] == doc["_key"]

    # Check if the extraValue attribute was added to each document in the local cache
    for to_doc_id in local_inner_edges_dict.keys():
        assert "extraValue" in G_1._adj[from_doc_id_to_use][to_doc_id]
        assert G_1.adj[from_doc_id_to_use][to_doc_id][
            "extraValue"
        ] == extract_arangodb_key(local_inner_edges_dict[to_doc_id]["_id"])
    return


@pytest.mark.parametrize(
    "graph_cls",
    [
        (nxadb.MultiGraph),
        (nxadb.MultiDiGraph),
    ],
)
def test_edge_adj_inner_dict_update_existing_single_collection_multi_graphs(
    load_karate_graph: Any, graph_cls: type[nxadb.Graph]
) -> None:
    G_1 = graph_cls(name="KarateGraph", foo="bar", use_arango_views=True)

    local_adj = G_1.adj
    local_inner_edges_dict: GraphAdjDict = {}
    from_doc_id_to_use: str = "person/9"

    target_dict = local_adj[from_doc_id_to_use]
    for outer_to_doc_id, edge_key_dict in target_dict.items():
        assert isinstance(edge_key_dict, EdgeKeyDict)

        for to_doc_id, edge_doc in edge_key_dict.items():
            edge_doc_id = edge_doc["_id"]
            local_inner_edges_dict[to_doc_id] = {
                "_id": edge_doc_id,
                "extraValue": edge_doc["_key"],
            }

    G_1.adj[from_doc_id_to_use].update(local_inner_edges_dict)

    edge_col = db.collection("knows")
    edge_col_docs = edge_col.all()

    # Check if the extraValue attribute was added to requested docs in ADB
    for doc in edge_col_docs:
        if doc["_from"] == from_doc_id_to_use:
            assert "extraValue" in doc
            assert doc["extraValue"] == doc["_key"]

    # Check if the extraValue attribute was added to each document in the local cache
    for to_doc_id in local_inner_edges_dict.keys():
        assert to_doc_id in G_1.adj[from_doc_id_to_use][to_doc_id]

        assert "extraValue" in G_1.adj[from_doc_id_to_use][to_doc_id][to_doc_id]
        assert G_1.adj[from_doc_id_to_use][to_doc_id][to_doc_id][
            "extraValue"
        ] == extract_arangodb_key(local_inner_edges_dict[to_doc_id]["_id"])


@pytest.mark.parametrize(
    "graph_cls",
    [
        (nxadb.Graph),
        (nxadb.DiGraph),
        (nxadb.MultiGraph),
        (nxadb.MultiDiGraph),
    ],
)
def test_nodes_crud(load_karate_graph: Any, graph_cls: type[nxadb.Graph]) -> None:
    G_1 = graph_cls(name="KarateGraph", foo="bar")
    G_2 = nx.Graph(G_NX)

    assert G_1.name == "KarateGraph"
    assert G_1.graph["foo"] == "bar"

    assert len(G_1.nodes) == len(G_2.nodes)

    for k, v in G_1.nodes(data=True):
        doc = db.document(k)
        del doc["_rev"]
        assert doc == v

    for k, v in G_1.nodes(data="club"):
        assert db.document(k)["club"] == v

    for k, v in G_1.nodes(data="bad_key", default="boom!"):
        doc = db.document(k)
        assert "bad_key" not in doc
        assert v == "boom!"

    G_1.clear()  # clear cache

    person_1 = G_1.nodes["person/0"]
    assert person_1["_key"] == "0"
    assert person_1["_id"] == "person/0"
    assert person_1["club"] == "Mr. Hi"

    assert G_1.nodes["person/1"]["club"]
    assert set(G_1._node.data.keys()) == {"person/0", "person/1"}

    G_1.nodes["person/2"]["club"] = "foo"
    assert db.document("person/2")["club"] == "foo"
    G_1.nodes["person/2"]["club"] = "bar"
    assert db.document("person/2")["club"] == "bar"

    for k in G_1:
        doc = db.document(k)
        del doc["_rev"]
        assert G_1.nodes[k] == doc

    for v in G_1.nodes.values():
        assert v

    G_1.clear()

    assert not G_1._node.data

    for k, v in G_1.nodes.items():
        assert k == v["_id"]

    with pytest.raises(KeyError):
        G_1.nodes["person/unknown"]

    assert G_1.nodes["person/0"]["club"] == "Mr. Hi"
    G_1.add_node("person/0", club="updated value")
    assert G_1.nodes["person/0"]["club"] == "updated value"
    len(G_1.nodes) == len(G_2.nodes)

    G_1.add_node("person/35", foo={"bar": "baz"})
    len(G_1.nodes) == len(G_2.nodes) + 1
    G_1.clear()
    assert G_1.nodes["person/35"]["foo"] == {"bar": "baz"}

    col_count = db.collection(G_1.default_node_type).count()
    G_1.add_nodes_from(["a", "b", "c"], foo="bar")
    G_1.clear()
    assert G_1.nodes["a"]["foo"] == "bar"
    assert G_1.nodes["b"]["foo"] == "bar"
    assert G_1.nodes["c"]["foo"] == "bar"

    assert db.collection(G_1.default_node_type).count() == col_count + 3
    assert db.collection(G_1.default_node_type).has("a")
    assert db.collection(G_1.default_node_type).has("b")
    assert db.collection(G_1.default_node_type).has("c")

    G_1.remove_node("a")
    assert not db.collection(G_1.default_node_type).has("a")
    with pytest.raises(KeyError):
        G_1.nodes["a"]

    with pytest.raises(KeyError):
        G_1.adj["a"]

    G_1.remove_nodes_from(["b", "c"])
    assert not db.collection(G_1.default_node_type).has("a")
    assert not db.collection(G_1.default_node_type).has("c")

    with pytest.raises(KeyError):
        G_1.nodes["b"]

    with pytest.raises(KeyError):
        G_1.adj["b"]

    assert len(G_1.adj["person/0"]) > 0
    assert G_1.adj["person/0"]["person/1"]
    edge_id = "knows/0"
    G_1.remove_node("person/0")
    assert not db.has_document("person/0")
    assert not db.has_document(edge_id)

    G_1.nodes["person/1"]["object"] = {"foo": "bar", "bar": "foo"}
    assert "_rev" not in G_1.nodes["person/1"]["object"]
    assert isinstance(G_1.nodes["person/1"]["object"], NodeAttrDict)
    assert db.document("person/1")["object"] == {"foo": "bar", "bar": "foo"}

    G_1.nodes["person/1"]["object"]["foo"] = "baz"
    assert db.document("person/1")["object"]["foo"] == "baz"

    del G_1.nodes["person/1"]["object"]["foo"]
    assert "_rev" not in G_1.nodes["person/1"]["object"]
    assert isinstance(G_1.nodes["person/1"]["object"], NodeAttrDict)
    assert "foo" not in db.document("person/1")["object"]

    G_1.nodes["person/1"]["object"].update({"sub_object": {"foo": "bar"}})
    assert "_rev" not in G_1.nodes["person/1"]["object"]["sub_object"]
    assert isinstance(G_1.nodes["person/1"]["object"]["sub_object"], NodeAttrDict)
    assert db.document("person/1")["object"]["sub_object"]["foo"] == "bar"

    G_1.clear()

    assert G_1.nodes["person/1"]["object"]["sub_object"]["foo"] == "bar"
    G_1.nodes["person/1"]["object"]["sub_object"]["foo"] = "baz"
    assert "_rev" not in G_1.nodes["person/1"]["object"]["sub_object"]
    assert db.document("person/1")["object"]["sub_object"]["foo"] == "baz"


def test_graph_edges_crud(load_karate_graph: Any) -> None:
    G_1 = nxadb.Graph(name="KarateGraph")
    G_2 = G_NX

    assert len(G_1.adj) == len(G_2.adj)
    assert len(G_1.edges) == len(G_2.edges)
    assert G_1.number_of_edges() == G_2.number_of_edges()

    for src, dst, w in G_1.edges.data("weight"):
        assert G_1.adj[src][dst]["weight"] == w

    for src, dst, w in G_1.edges.data("bad_key", default="boom!"):
        assert "bad_key" not in G_1.adj[src][dst]
        assert w == "boom!"

    for k, edge in G_1.adj["person/0"].items():
        assert db.has_document(k)
        assert db.has_document(edge["_id"])

    G_1.add_edge("person/0", "person/0", foo="bar", _edge_type="knows")
    edge_id = G_1.adj["person/0"]["person/0"]["_id"]
    doc = db.document(edge_id)
    assert doc["foo"] == "bar"
    assert G_1.adj["person/0"]["person/0"]["foo"] == "bar"

    del G_1.adj["person/0"]["person/0"]["foo"]
    doc = db.document(edge_id)
    assert "foo" not in doc

    G_1.adj["person/0"]["person/0"].update({"bar": "foo"})
    doc = db.document(edge_id)
    del doc["_rev"]
    assert doc["bar"] == "foo"

    assert len(G_1.adj["person/0"]["person/0"]) == len(doc)
    adj_count = len(G_1.adj["person/0"])
    G_1.remove_edge("person/0", "person/0")
    assert len(G_1.adj["person/0"]) == adj_count - 1
    assert not db.has_document(edge_id)
    assert "person/0" in G_1

    assert not db.has_document("person/new_node_1")
    col_count = db.collection("knows").count()

    G_1.add_edge("new_node_1", "new_node_2", foo="bar")
    assert db.document(G_1["new_node_1"]["new_node_2"]["_id"])["foo"] == "bar"
    G_1.add_edge("new_node_1", "new_node_2", foo="bar", bar="foo")
    doc = db.document(G_1["new_node_1"]["new_node_2"]["_id"])
    assert doc["foo"] == "bar"
    assert doc["bar"] == "foo"

    bind_vars = {
        "src": f"{G_1.default_node_type}/new_node_1",
        "dst": f"{G_1.default_node_type}/new_node_2",
    }

    result = list(
        db.aql.execute(
            f"FOR e IN knows FILTER e._from == @src AND e._to == @dst RETURN e",  # noqa
            bind_vars=bind_vars,
        )
    )

    assert len(result) == 1

    result = list(
        db.aql.execute(
            f"FOR e IN knows FILTER e._from == @dst AND e._to == @src RETURN e",  # noqa
            bind_vars=bind_vars,
        )
    )

    assert len(result) == 0

    assert db.collection("knows").count() == col_count + 1
    assert G_1.adj["new_node_1"]["new_node_2"]
    assert G_1.adj["new_node_1"]["new_node_2"]["foo"] == "bar"
    assert G_1.adj["new_node_2"]["new_node_1"]
    assert (
        G_1.adj["new_node_2"]["new_node_1"]["_id"]
        == G_1.adj["new_node_1"]["new_node_2"]["_id"]
    )
    edge_id = G_1.adj["new_node_1"]["new_node_2"]["_id"]
    doc = db.document(edge_id)
    assert db.has_document(doc["_from"])
    assert db.has_document(doc["_to"])
    assert G_1.nodes["new_node_1"]
    assert G_1.nodes["new_node_2"]

    G_1.remove_edge("new_node_1", "new_node_2")
    G_1.clear()
    assert "new_node_1" in G_1
    assert "new_node_2" in G_1
    assert "new_node_2" not in G_1.adj["new_node_1"]

    G_1.add_edges_from(
        [("new_node_1", "new_node_2"), ("new_node_1", "new_node_3")], foo="bar"
    )
    G_1.clear()
    assert "new_node_1" in G_1
    assert "new_node_2" in G_1
    assert "new_node_3" in G_1
    assert G_1.adj["new_node_1"]["new_node_2"]["foo"] == "bar"
    assert G_1.adj["new_node_1"]["new_node_3"]["foo"] == "bar"

    G_1.remove_edges_from([("new_node_1", "new_node_2"), ("new_node_1", "new_node_3")])
    assert "new_node_1" in G_1
    assert "new_node_2" in G_1
    assert "new_node_3" in G_1
    assert "new_node_2" not in G_1.adj["new_node_1"]
    assert "new_node_3" not in G_1.adj["new_node_1"]

    assert G_1["person/0"]["person/1"] == G_1["person/1"]["person/0"]
    new_weight = 1000
    G_1["person/0"]["person/1"]["weight"] = new_weight
    assert G_1["person/0"]["person/1"]["weight"] == new_weight
    assert G_1["person/1"]["person/0"]["weight"] == new_weight
    G_1.clear()
    assert G_1["person/0"]["person/1"]["weight"] == new_weight
    assert G_1["person/1"]["person/0"]["weight"] == new_weight

    edge_id = G_1["person/0"]["person/1"]["_id"]
    G_1["person/0"]["person/1"]["object"] = {"foo": "bar", "bar": "foo"}
    assert "_rev" not in G_1["person/0"]["person/1"]["object"]
    assert isinstance(G_1["person/0"]["person/1"]["object"], EdgeAttrDict)
    assert db.document(edge_id)["object"] == {"foo": "bar", "bar": "foo"}

    G_1["person/0"]["person/1"]["object"]["foo"] = "baz"
    assert db.document(edge_id)["object"]["foo"] == "baz"

    del G_1["person/0"]["person/1"]["object"]["foo"]
    assert "_rev" not in G_1["person/0"]["person/1"]["object"]
    assert isinstance(G_1["person/0"]["person/1"]["object"], EdgeAttrDict)
    assert "foo" not in db.document(edge_id)["object"]

    G_1["person/0"]["person/1"]["object"].update({"sub_object": {"foo": "bar"}})
    assert "_rev" not in G_1["person/0"]["person/1"]["object"]["sub_object"]
    assert isinstance(G_1["person/0"]["person/1"]["object"]["sub_object"], EdgeAttrDict)
    assert db.document(edge_id)["object"]["sub_object"]["foo"] == "bar"

    G_1.clear()

    assert G_1["person/0"]["person/1"]["object"]["sub_object"]["foo"] == "bar"
    G_1["person/0"]["person/1"]["object"]["sub_object"]["foo"] = "baz"
    assert "_rev" not in G_1["person/0"]["person/1"]["object"]["sub_object"]
    assert db.document(edge_id)["object"]["sub_object"]["foo"] == "baz"


def test_digraph_edges_crud(load_karate_graph: Any) -> None:
    G_1 = nxadb.DiGraph(name="KarateGraph")
    G_2 = G_NX

    assert len(G_1.adj) == len(G_2.adj)
    assert len(G_1.edges) == len(G_2.edges)
    assert G_1.number_of_edges() == G_2.number_of_edges()

    for src, dst, w in G_1.edges.data("weight"):
        assert G_1.adj[src][dst]["weight"] == w

    for src, dst, w in G_1.edges.data("bad_key", default="boom!"):
        assert "bad_key" not in G_1.adj[src][dst]
        assert w == "boom!"

    for k, edge in G_1.adj["person/0"].items():
        assert db.has_document(k)
        assert db.has_document(edge["_id"])

    G_1.add_edge("person/0", "person/0", foo="bar", _edge_type="knows")
    edge_id = G_1.adj["person/0"]["person/0"]["_id"]
    doc = db.document(edge_id)
    assert doc["foo"] == "bar"
    assert G_1.adj["person/0"]["person/0"]["foo"] == "bar"

    del G_1.adj["person/0"]["person/0"]["foo"]
    doc = db.document(edge_id)
    assert "foo" not in doc

    G_1.adj["person/0"]["person/0"].update({"bar": "foo"})
    doc = db.document(edge_id)
    del doc["_rev"]
    assert doc["bar"] == "foo"

    assert len(G_1.adj["person/0"]["person/0"]) == len(doc)
    adj_count = len(G_1.adj["person/0"])
    G_1.remove_edge("person/0", "person/0")
    assert len(G_1.adj["person/0"]) == adj_count - 1
    assert not db.has_document(edge_id)
    assert "person/0" in G_1

    assert not db.has_document("person/new_node_1")
    col_count = db.collection("knows").count()

    G_1.add_edge("new_node_1", "new_node_2", foo="bar")
    assert db.document(G_1["new_node_1"]["new_node_2"]["_id"])["foo"] == "bar"
    G_1.add_edge("new_node_1", "new_node_2", foo="bar", bar="foo")
    doc = db.document(G_1["new_node_1"]["new_node_2"]["_id"])
    assert doc["foo"] == "bar"
    assert doc["bar"] == "foo"

    bind_vars = {
        "src": f"{G_1.default_node_type}/new_node_1",
        "dst": f"{G_1.default_node_type}/new_node_2",
    }

    result = list(
        db.aql.execute(
            f"FOR e IN knows FILTER e._from == @src AND e._to == @dst RETURN e",  # noqa
            bind_vars=bind_vars,
        )
    )

    assert len(result) == 1

    result = list(
        db.aql.execute(
            f"FOR e IN knows FILTER e._from == @dst AND e._to == @src RETURN e",  # noqa
            bind_vars=bind_vars,
        )
    )

    assert len(result) == 0

    assert db.collection("knows").count() == col_count + 1
    assert G_1.adj["new_node_1"]["new_node_2"]
    assert G_1.adj["new_node_1"]["new_node_2"]["foo"] == "bar"
    assert G_1.pred["new_node_2"]["new_node_1"]
    assert "new_node_1" not in G_1.adj["new_node_2"]
    assert (
        G_1.adj["new_node_1"]["new_node_2"]["_id"]
        == G_1.pred["new_node_2"]["new_node_1"]["_id"]
    )
    edge_id = G_1.adj["new_node_1"]["new_node_2"]["_id"]
    doc = db.document(edge_id)
    assert db.has_document(doc["_from"])
    assert db.has_document(doc["_to"])
    assert G_1.nodes["new_node_1"]
    assert G_1.nodes["new_node_2"]

    G_1.remove_edge("new_node_1", "new_node_2")
    G_1.clear()
    assert "new_node_1" in G_1
    assert "new_node_2" in G_1
    assert "new_node_2" not in G_1.adj["new_node_1"]

    G_1.add_edges_from(
        [("new_node_1", "new_node_2"), ("new_node_1", "new_node_3")], foo="bar"
    )
    G_1.clear()
    assert "new_node_1" in G_1
    assert "new_node_2" in G_1
    assert "new_node_3" in G_1
    assert G_1.adj["new_node_1"]["new_node_2"]["foo"] == "bar"
    assert G_1.adj["new_node_1"]["new_node_3"]["foo"] == "bar"

    G_1.remove_edges_from([("new_node_1", "new_node_2"), ("new_node_1", "new_node_3")])
    assert "new_node_1" in G_1
    assert "new_node_2" in G_1
    assert "new_node_3" in G_1
    assert "new_node_2" not in G_1.adj["new_node_1"]
    assert "new_node_3" not in G_1.adj["new_node_1"]

    assert "person/0" not in G_1["person/1"]
    assert G_1.succ["person/0"]["person/1"] == G_1.pred["person/1"]["person/0"]
    new_weight = 1000
    G_1["person/0"]["person/1"]["weight"] = new_weight
    assert G_1.succ["person/0"]["person/1"]["weight"] == new_weight
    assert G_1.pred["person/1"]["person/0"]["weight"] == new_weight
    G_1.clear()
    assert G_1.succ["person/0"]["person/1"]["weight"] == new_weight
    assert G_1.pred["person/1"]["person/0"]["weight"] == new_weight

    edge_id = G_1["person/0"]["person/1"]["_id"]
    G_1["person/0"]["person/1"]["object"] = {"foo": "bar", "bar": "foo"}
    assert "_rev" not in G_1["person/0"]["person/1"]["object"]
    assert isinstance(G_1["person/0"]["person/1"]["object"], EdgeAttrDict)
    assert db.document(edge_id)["object"] == {"foo": "bar", "bar": "foo"}

    G_1["person/0"]["person/1"]["object"]["foo"] = "baz"
    assert db.document(edge_id)["object"]["foo"] == "baz"

    del G_1["person/0"]["person/1"]["object"]["foo"]
    assert "_rev" not in G_1["person/0"]["person/1"]["object"]
    assert isinstance(G_1["person/0"]["person/1"]["object"], EdgeAttrDict)
    assert "foo" not in db.document(edge_id)["object"]

    G_1["person/0"]["person/1"]["object"].update({"sub_object": {"foo": "bar"}})
    assert "_rev" not in G_1["person/0"]["person/1"]["object"]["sub_object"]
    assert isinstance(G_1["person/0"]["person/1"]["object"]["sub_object"], EdgeAttrDict)
    assert db.document(edge_id)["object"]["sub_object"]["foo"] == "bar"

    G_1.clear()

    assert G_1["person/0"]["person/1"]["object"]["sub_object"]["foo"] == "bar"
    G_1["person/0"]["person/1"]["object"]["sub_object"]["foo"] = "baz"
    assert "_rev" not in G_1["person/0"]["person/1"]["object"]["sub_object"]
    assert db.document(edge_id)["object"]["sub_object"]["foo"] == "baz"


def test_multigraph_edges_crud(load_karate_graph: Any) -> None:
    G_1 = nxadb.MultiGraph(name="KarateGraph")
    G_2 = G_NX

    assert len(G_1.adj) == len(G_2.adj)
    assert len(G_1.edges) == len(G_2.edges)
    assert G_1.number_of_edges() == G_2.number_of_edges()

    for src, dst, w in G_1.edges.data("weight"):
        assert G_1.adj[src][dst][0]["weight"] == w

    for src, dst, w in G_1.edges.data("bad_key", default="boom!"):
        assert "bad_key" not in G_1.adj[src][dst][0]
        assert w == "boom!"

    for k, edge_key_dict in G_1.adj["person/0"].items():
        assert db.has_document(k)
        assert db.has_document(edge_key_dict[0]["_id"])

    G_1.add_edge("person/0", "person/0", foo="bar", _edge_type="knows")
    edge_id = G_1.adj["person/0"]["person/0"][0]["_id"]
    doc = db.document(edge_id)
    assert doc["foo"] == "bar"
    assert G_1.adj["person/0"]["person/0"][0]["foo"] == "bar"

    del G_1.adj["person/0"]["person/0"][0]["foo"]
    doc = db.document(edge_id)
    assert "foo" not in doc

    G_1.adj["person/0"]["person/0"][0].update({"bar": "foo"})
    doc = db.document(edge_id)
    del doc["_rev"]
    assert doc["bar"] == "foo"

    assert len(G_1.adj["person/0"]["person/0"][0]) == len(doc)
    adj_count = len(G_1.adj["person/0"])
    G_1.remove_edge("person/0", "person/0")
    assert len(G_1.adj["person/0"]) == adj_count - 1
    assert not db.has_document(edge_id)
    assert "person/0" in G_1

    assert not db.has_document("person/new_node_1")
    col_count = db.collection("knows").count()

    G_1.add_edge("new_node_1", "new_node_2", foo="bar")
    assert db.document(G_1["new_node_1"]["new_node_2"][0]["_id"])["foo"] == "bar"
    G_1.add_edge("new_node_1", "new_node_2", foo="bar", bar="foo")
    doc = db.document(G_1["new_node_1"]["new_node_2"][1]["_id"])
    assert doc["foo"] == "bar"
    assert doc["bar"] == "foo"

    bind_vars = {
        "src": f"{G_1.default_node_type}/new_node_1",
        "dst": f"{G_1.default_node_type}/new_node_2",
    }

    result = list(
        db.aql.execute(
            f"FOR e IN knows FILTER e._from == @src AND e._to == @dst RETURN e",  # noqa
            bind_vars=bind_vars,
        )
    )

    assert len(result) == 2

    result = list(
        db.aql.execute(
            f"FOR e IN knows FILTER e._from == @dst AND e._to == @src RETURN e",  # noqa
            bind_vars=bind_vars,
        )
    )

    assert len(result) == 0

    assert db.collection("knows").count() == col_count + 2
    assert G_1.adj["new_node_1"]["new_node_2"][0]
    assert G_1.adj["new_node_1"]["new_node_2"][0]["foo"] == "bar"
    assert G_1.adj["new_node_2"]["new_node_1"][0]
    assert (
        G_1.adj["new_node_2"]["new_node_1"][0]["_id"]
        == G_1.adj["new_node_1"]["new_node_2"][0]["_id"]
    )
    edge_id = G_1.adj["new_node_1"]["new_node_2"][0]["_id"]
    doc = db.document(edge_id)
    assert db.has_document(doc["_from"])
    assert db.has_document(doc["_to"])
    assert G_1.nodes["new_node_1"]
    assert G_1.nodes["new_node_2"]

    assert len(G_1.adj["new_node_1"]["new_node_2"]) == 2
    G_1.remove_edge("new_node_1", "new_node_2")
    G_1.clear()
    assert "new_node_1" in G_1
    assert "new_node_2" in G_1
    assert "new_node_2" in G_1.adj["new_node_1"]
    assert len(G_1.adj["new_node_1"]["new_node_2"]) == 1

    G_1.add_edges_from(
        [("new_node_1", "new_node_2"), ("new_node_1", "new_node_3")], foo="bar"
    )
    G_1.clear()
    assert "new_node_1" in G_1
    assert "new_node_2" in G_1
    assert "new_node_3" in G_1

    for k in G_1.adj["new_node_1"]["new_node_2"]:
        assert G_1.adj["new_node_1"]["new_node_2"][k]["foo"] == "bar"

    for k in G_1.adj["new_node_1"]["new_node_3"]:
        assert G_1.adj["new_node_1"]["new_node_3"][k]["foo"] == "bar"

    assert len(G_1.adj["new_node_1"]["new_node_2"]) == 2
    assert len(G_1.adj["new_node_1"]["new_node_3"]) == 1
    G_1.remove_edges_from([("new_node_1", "new_node_2"), ("new_node_1", "new_node_3")])
    assert len(G_1.adj["new_node_1"]["new_node_2"]) == 1

    assert "new_node_1" in G_1
    assert "new_node_2" in G_1
    assert "new_node_3" in G_1
    assert "new_node_2" in G_1.adj["new_node_1"]
    assert "new_node_3" not in G_1.adj["new_node_1"]

    edge_id = "knows/0"
    assert G_1["person/0"]["person/1"][edge_id] == G_1["person/1"]["person/0"][edge_id]
    new_weight = 1000
    G_1["person/0"]["person/1"][edge_id]["weight"] = new_weight
    assert G_1["person/0"]["person/1"][edge_id]["weight"] == new_weight
    assert G_1["person/1"]["person/0"][edge_id]["weight"] == new_weight
    G_1.clear()
    assert G_1["person/0"]["person/1"][edge_id]["weight"] == new_weight
    assert G_1["person/1"]["person/0"][edge_id]["weight"] == new_weight

    edge_id = G_1["person/0"]["person/1"][edge_id]["_id"]
    G_1["person/0"]["person/1"][edge_id]["object"] = {"foo": "bar", "bar": "foo"}
    assert "_rev" not in G_1["person/0"]["person/1"][edge_id]["object"]
    assert isinstance(G_1["person/0"]["person/1"][edge_id]["object"], EdgeAttrDict)
    assert db.document(edge_id)["object"] == {"foo": "bar", "bar": "foo"}

    G_1["person/0"]["person/1"][edge_id]["object"]["foo"] = "baz"
    assert db.document(edge_id)["object"]["foo"] == "baz"

    del G_1["person/0"]["person/1"][edge_id]["object"]["foo"]
    assert "_rev" not in G_1["person/0"]["person/1"][edge_id]["object"]
    assert isinstance(G_1["person/0"]["person/1"][edge_id]["object"], EdgeAttrDict)
    assert "foo" not in db.document(edge_id)["object"]

    G_1["person/0"]["person/1"][edge_id]["object"].update(
        {"sub_object": {"foo": "bar"}}
    )
    assert "_rev" not in G_1["person/0"]["person/1"][edge_id]["object"]["sub_object"]
    assert isinstance(
        G_1["person/0"]["person/1"][edge_id]["object"]["sub_object"], EdgeAttrDict
    )
    assert db.document(edge_id)["object"]["sub_object"]["foo"] == "bar"

    G_1.clear()

    assert G_1["person/0"]["person/1"][edge_id]["object"]["sub_object"]["foo"] == "bar"
    G_1["person/0"]["person/1"][edge_id]["object"]["sub_object"]["foo"] = "baz"
    assert "_rev" not in G_1["person/0"]["person/1"][edge_id]["object"]["sub_object"]
    assert db.document(edge_id)["object"]["sub_object"]["foo"] == "baz"


def test_multidigraph_edges_crud(load_karate_graph: Any) -> None:
    G_1 = nxadb.MultiDiGraph(name="KarateGraph")
    G_2 = G_NX

    assert len(G_1.adj) == len(G_2.adj)
    assert len(G_1.edges) == len(G_2.edges)
    assert G_1.number_of_edges() == G_2.number_of_edges()

    for src, dst, w in G_1.edges.data("weight"):
        assert G_1.adj[src][dst][0]["weight"] == w

    for src, dst, w in G_1.edges.data("bad_key", default="boom!"):
        assert "bad_key" not in G_1.adj[src][dst][0]
        assert w == "boom!"

    for k, edge_key_dict in G_1.adj["person/0"].items():
        assert db.has_document(k)
        assert db.has_document(edge_key_dict[0]["_id"])

    G_1.add_edge("person/0", "person/0", foo="bar", _edge_type="knows")
    edge_id = G_1.adj["person/0"]["person/0"][0]["_id"]
    doc = db.document(edge_id)
    assert doc["foo"] == "bar"
    assert G_1.adj["person/0"]["person/0"][0]["foo"] == "bar"

    del G_1.adj["person/0"]["person/0"][0]["foo"]
    doc = db.document(edge_id)
    assert "foo" not in doc

    G_1.adj["person/0"]["person/0"][0].update({"bar": "foo"})
    doc = db.document(edge_id)
    del doc["_rev"]
    assert doc["bar"] == "foo"

    assert len(G_1.adj["person/0"]["person/0"][0]) == len(doc)
    adj_count = len(G_1.adj["person/0"])
    G_1.remove_edge("person/0", "person/0")
    assert len(G_1.adj["person/0"]) == adj_count - 1
    assert not db.has_document(edge_id)
    assert "person/0" in G_1

    assert not db.has_document("person/new_node_1")
    col_count = db.collection("knows").count()

    G_1.add_edge("new_node_1", "new_node_2", foo="bar")
    assert db.document(G_1["new_node_1"]["new_node_2"][0]["_id"])["foo"] == "bar"
    G_1.add_edge("new_node_1", "new_node_2", foo="bar", bar="foo")
    doc = db.document(G_1["new_node_1"]["new_node_2"][1]["_id"])
    assert doc["foo"] == "bar"
    assert doc["bar"] == "foo"

    bind_vars = {
        "src": f"{G_1.default_node_type}/new_node_1",
        "dst": f"{G_1.default_node_type}/new_node_2",
    }

    result = list(
        db.aql.execute(
            f"FOR e IN knows FILTER e._from == @src AND e._to == @dst RETURN e",  # noqa
            bind_vars=bind_vars,
        )
    )

    assert len(result) == 2

    result = list(
        db.aql.execute(
            f"FOR e IN knows FILTER e._from == @dst AND e._to == @src RETURN e",  # noqa
            bind_vars=bind_vars,
        )
    )

    assert len(result) == 0

    assert db.collection("knows").count() == col_count + 2
    assert G_1.adj["new_node_1"]["new_node_2"][0]
    assert G_1.adj["new_node_1"]["new_node_2"][0]["foo"] == "bar"
    assert G_1.pred["new_node_2"]["new_node_1"][0]
    assert "new_node_1" not in G_1.adj["new_node_2"]
    assert (
        G_1.adj["new_node_1"]["new_node_2"][0]["_id"]
        == G_1.pred["new_node_2"]["new_node_1"][0]["_id"]
    )
    edge_id = G_1.adj["new_node_1"]["new_node_2"][0]["_id"]
    doc = db.document(edge_id)
    assert db.has_document(doc["_from"])
    assert db.has_document(doc["_to"])
    assert G_1.nodes["new_node_1"]
    assert G_1.nodes["new_node_2"]

    assert len(G_1.adj["new_node_1"]["new_node_2"]) == 2
    G_1.remove_edge("new_node_1", "new_node_2")
    G_1.clear()
    assert "new_node_1" in G_1
    assert "new_node_2" in G_1
    assert "new_node_2" in G_1.adj["new_node_1"]
    assert len(G_1.adj["new_node_1"]["new_node_2"]) == 1

    G_1.add_edges_from(
        [("new_node_1", "new_node_2"), ("new_node_1", "new_node_3")], foo="bar"
    )
    G_1.clear()
    assert "new_node_1" in G_1
    assert "new_node_2" in G_1
    assert "new_node_3" in G_1

    for k in G_1.adj["new_node_1"]["new_node_2"]:
        assert G_1.adj["new_node_1"]["new_node_2"][k]["foo"] == "bar"
        assert G_1.pred["new_node_2"]["new_node_1"][k]["foo"] == "bar"

    for k in G_1.adj["new_node_1"]["new_node_3"]:
        assert G_1.adj["new_node_1"]["new_node_3"][k]["foo"] == "bar"
        assert G_1.pred["new_node_3"]["new_node_1"][k]["foo"] == "bar"

    assert len(G_1.adj["new_node_1"]["new_node_2"]) == 2
    assert len(G_1.adj["new_node_1"]["new_node_3"]) == 1
    G_1.remove_edges_from([("new_node_1", "new_node_2"), ("new_node_1", "new_node_3")])
    assert len(G_1.adj["new_node_1"]["new_node_2"]) == 1

    assert "new_node_1" in G_1
    assert "new_node_2" in G_1
    assert "new_node_3" in G_1
    assert "new_node_2" in G_1.adj["new_node_1"]
    assert "new_node_3" not in G_1.adj["new_node_1"]

    edge_id = "knows/0"
    assert "person/0" not in G_1["person/1"]
    assert (
        G_1.succ["person/0"]["person/1"][edge_id]
        == G_1.pred["person/1"]["person/0"][edge_id]
    )
    new_weight = 1000
    G_1["person/0"]["person/1"][edge_id]["weight"] = new_weight
    assert G_1.succ["person/0"]["person/1"][edge_id]["weight"] == new_weight
    assert G_1.pred["person/1"]["person/0"][edge_id]["weight"] == new_weight
    G_1.clear()
    assert G_1.succ["person/0"]["person/1"][edge_id]["weight"] == new_weight
    G_1.clear()
    assert G_1.pred["person/1"]["person/0"][edge_id]["weight"] == new_weight

    edge_id = G_1["person/0"]["person/1"][edge_id]["_id"]
    G_1["person/0"]["person/1"][edge_id]["object"] = {"foo": "bar", "bar": "foo"}
    assert "_rev" not in G_1["person/0"]["person/1"][edge_id]["object"]
    assert isinstance(G_1["person/0"]["person/1"][edge_id]["object"], EdgeAttrDict)
    assert db.document(edge_id)["object"] == {"foo": "bar", "bar": "foo"}

    G_1["person/0"]["person/1"][edge_id]["object"]["foo"] = "baz"
    assert db.document(edge_id)["object"]["foo"] == "baz"

    del G_1["person/0"]["person/1"][edge_id]["object"]["foo"]
    assert "_rev" not in G_1["person/0"]["person/1"][edge_id]["object"]
    assert isinstance(G_1["person/0"]["person/1"][edge_id]["object"], EdgeAttrDict)
    assert "foo" not in db.document(edge_id)["object"]

    G_1["person/0"]["person/1"][edge_id]["object"].update(
        {"sub_object": {"foo": "bar"}}
    )
    assert "_rev" not in G_1["person/0"]["person/1"][edge_id]["object"]["sub_object"]
    assert isinstance(
        G_1["person/0"]["person/1"][edge_id]["object"]["sub_object"], EdgeAttrDict
    )
    assert db.document(edge_id)["object"]["sub_object"]["foo"] == "bar"

    G_1.clear()

    assert G_1["person/0"]["person/1"][edge_id]["object"]["sub_object"]["foo"] == "bar"
    G_1["person/0"]["person/1"][edge_id]["object"]["sub_object"]["foo"] = "baz"
    assert "_rev" not in G_1["person/0"]["person/1"][edge_id]["object"]["sub_object"]
    assert db.document(edge_id)["object"]["sub_object"]["foo"] == "baz"


def test_graph_dict_init(load_karate_graph: Any) -> None:
    G = nxadb.Graph(name="KarateGraph", default_node_type="person")
    assert db.collection("_graphs").has("KarateGraph")
    graph_document = db.document(f"_graphs/{G.name}")
    assert graph_document["_key"] == "KarateGraph"
    assert graph_document["edgeDefinitions"] == [
        {"collection": "knows", "from": ["person"], "to": ["person"]},
    ]
    assert graph_document["orphanCollections"] == []

    graph_doc_id = G.graph.graph_id
    assert db.has_document(graph_doc_id)


def test_graph_dict_init_extended(load_karate_graph: Any) -> None:
    # Tests that available data (especially dicts) will be properly
    # stored as GraphDicts in the internal cache.
    G = nxadb.Graph(name="KarateGraph", foo="bar", bar={"baz": True})
    G.graph["foo"] = "!!!"
    G.graph["bar"]["baz"] = False
    assert db.document(G.graph.graph_id)[GRAPH_FIELD]["foo"] == "!!!"
    assert db.document(G.graph.graph_id)[GRAPH_FIELD]["bar"]["baz"] is False
    assert "baz" not in db.document(G.graph.graph_id)[GRAPH_FIELD]


def test_graph_dict_clear_will_not_remove_remote_data(load_karate_graph: Any) -> None:
    G = nxadb.Graph(
        name="KarateGraph",
        foo="bar",
        bar={"a": 4},
    )

    G.graph["ant"] = {"b": 5}
    G.graph["ant"]["b"] = 6
    G.clear()
    try:
        G.graph["ant"]
    except KeyError:
        raise AssertionError("Not allowed to fail.")

    assert db.document(G.graph.graph_id)[GRAPH_FIELD]["ant"] == {"b": 6}


def test_graph_dict_set_item(load_karate_graph: Any) -> None:
    G = nxadb.Graph(name="KarateGraph", default_node_type="person")

    json_values = [
        "aString",
        1,
        1.0,
        True,
        False,
        {"a": "b"},
        ["a", "b", "c"],
        {"a": "b", "c": ["a", "b", "c"]},
        None,
    ]

    for value in json_values:
        G.graph["json"] = value

        if value is None:
            assert "json" not in db.document(G.graph.graph_id)[GRAPH_FIELD]
        else:
            assert G.graph["json"] == value
            assert db.document(G.graph.graph_id)[GRAPH_FIELD]["json"] == value


def test_graph_dict_update(load_karate_graph: Any) -> None:
    G = nxadb.Graph(name="KarateGraph", default_node_type="person")

    G.graph["a"] = "b"
    to_update = {"c": "d"}
    G.graph.update(to_update)

    # local
    assert G.graph.data["a"] == G.graph["a"] == "b"
    assert G.graph.data["c"] == G.graph["c"] == "d"

    # remote
    adb_doc = db.document(f"_graphs/{G.name}")[GRAPH_FIELD]
    assert adb_doc["a"] == "b"
    assert adb_doc["c"] == "d"


def test_graph_attr_dict_nested_update(load_karate_graph: Any) -> None:
    G = nxadb.Graph(name="KarateGraph", default_node_type="person")

    G.graph["a"] = {"b": "c"}
    G.graph["a"].update({"d": "e"})
    assert G.graph["a"]["b"] == "c"
    assert G.graph["a"]["d"] == "e"
    assert db.document(G.graph.graph_id)[GRAPH_FIELD]["a"]["b"] == "c"
    assert db.document(G.graph.graph_id)[GRAPH_FIELD]["a"]["d"] == "e"


def test_graph_dict_nested_1(load_karate_graph: Any) -> None:
    G = nxadb.Graph(name="KarateGraph", default_node_type="person")
    icon = {"football_icon": "MJ7"}

    G.graph["a"] = {"b": icon}
    assert G.graph["a"]["b"] == icon
    assert db.document(G.graph.graph_id)[GRAPH_FIELD]["a"]["b"] == icon


def test_graph_dict_nested_2(load_karate_graph: Any) -> None:
    G = nxadb.Graph(name="KarateGraph", default_node_type="person")
    icon = {"football_icon": "MJ7"}

    G.graph["x"] = {"y": icon}
    G.graph["x"]["y"]["amount_of_goals"] = 1337

    assert G.graph["x"]["y"]["amount_of_goals"] == 1337
    assert (
        db.document(G.graph.graph_id)[GRAPH_FIELD]["x"]["y"]["amount_of_goals"] == 1337
    )


def test_graph_dict_empty_values(load_karate_graph: Any) -> None:
    G = nxadb.Graph(name="KarateGraph", default_node_type="person")

    G.graph["empty"] = {}
    assert G.graph["empty"] == {}
    assert db.document(G.graph.graph_id)[GRAPH_FIELD]["empty"] == {}

    G.graph["none"] = None
    assert "none" not in db.document(G.graph.graph_id)[GRAPH_FIELD]
    assert "none" not in G.graph


def test_graph_dict_nested_overwrite(load_karate_graph: Any) -> None:
    G = nxadb.Graph(name="KarateGraph", default_node_type="person")
    icon1 = {"football_icon": "MJ7"}
    icon2 = {"basketball_icon": "MJ23"}

    G.graph["a"] = {"b": icon1}
    G.graph["a"]["b"]["football_icon"] = "ChangedIcon"
    assert G.graph["a"]["b"]["football_icon"] == "ChangedIcon"
    assert (
        db.document(G.graph.graph_id)[GRAPH_FIELD]["a"]["b"]["football_icon"]
        == "ChangedIcon"
    )

    # Overwrite entire nested dictionary
    G.graph["a"] = {"b": icon2}
    assert G.graph["a"]["b"]["basketball_icon"] == "MJ23"
    assert (
        db.document(G.graph.graph_id)[GRAPH_FIELD]["a"]["b"]["basketball_icon"]
        == "MJ23"
    )


def test_graph_dict_complex_nested(load_karate_graph: Any) -> None:
    G = nxadb.Graph(name="KarateGraph", default_node_type="person")

    complex_structure = {"level1": {"level2": {"level3": {"key": "value"}}}}

    G.graph["complex"] = complex_structure
    assert G.graph["complex"]["level1"]["level2"]["level3"]["key"] == "value"
    assert (
        db.document(G.graph.graph_id)[GRAPH_FIELD]["complex"]["level1"]["level2"][
            "level3"
        ]["key"]
        == "value"
    )


def test_graph_dict_nested_deletion(load_karate_graph: Any) -> None:
    G = nxadb.Graph(name="KarateGraph", default_node_type="person")
    icon = {"football_icon": "MJ7", "amount_of_goals": 1337}

    G.graph["x"] = {"y": icon}
    del G.graph["x"]["y"]["amount_of_goals"]
    assert "amount_of_goals" not in G.graph["x"]["y"]
    assert "amount_of_goals" not in db.document(G.graph.graph_id)[GRAPH_FIELD]["x"]["y"]

    # Delete top-level key
    del G.graph["x"]
    assert "x" not in G.graph
    assert "x" not in db.document(G.graph.graph_id)[GRAPH_FIELD]


def test_readme(load_karate_graph: Any) -> None:
    G = nxadb.Graph(name="KarateGraph", default_node_type="person")

    assert len(G.nodes) == len(G_NX.nodes)
    assert len(G.adj) == len(G_NX.adj)
    assert len(G.edges) == len(G_NX.edges)

    G.nodes(data="club", default="unknown")
    G.edges(data="weight", default=1000)

    G.nodes["person/0"]
    G.adj["person/0"]
    G.edges[("person/0", "person/2")]

    assert G.nodes["0"] == G.nodes["person/0"] == G.nodes[0]

    G.nodes["person/0"]["name"] = "John Doe"
    G.nodes["person/0"].update({"age": 40})
    del G.nodes["person/0"]["name"]

    G.adj["person/0"]["person/2"]["weight"] = 2
    G.adj["person/0"]["person/2"].update({"weight": 3})
    del G.adj["person/0"]["person/2"]["weight"]

    G.edges[("person/0", "person/2")]["weight"] = 0.5
    assert G.adj["person/0"]["person/2"]["weight"] == 0.5

    G.add_node("person/35", name="Jane Doe")
    G.add_nodes_from(
        [("person/36", {"name": "Jack Doe"}), ("person/37", {"name": "Jill Doe"})]
    )
    G.add_edge("person/0", "person/35", weight=1.5, _edge_type="knows")
    G.add_edges_from(
        [
            ("person/0", "person/36", {"weight": 2}),
            ("person/0", "person/37", {"weight": 3}),
        ],
        _edge_type="knows",
    )

    G.remove_edge("person/0", "person/35")
    G.remove_edges_from([("person/0", "person/36"), ("person/0", "person/37")])
    G.remove_node("person/35")
    G.remove_nodes_from(["person/36", "person/37"])

    G.clear()

    assert len(G.nodes) == len(G_NX.nodes)
    assert len(G.adj) == len(G_NX.adj)
    assert len(G.edges) == len(G_NX.edges)


@pytest.mark.parametrize(
    "data_type, incoming_graph_data, has_club, has_weight",
    [
        ("dict of dicts", nx.karate_club_graph()._adj, False, True),
        (
            "dict of lists",
            {k: list(v) for k, v in G_NX._adj.items()},
            False,
            False,
        ),
        ("container of edges", list(G_NX.edges), False, False),
        ("iterator of edges", iter(G_NX.edges), False, False),
        ("generator of edges", (e for e in G_NX.edges), False, False),
        ("2D numpy array", nx.to_numpy_array(G_NX), False, True),
        (
            "scipy sparse array",
            nx.to_scipy_sparse_array(G_NX),
            False,
            True,
        ),
        ("Pandas EdgeList", nx.to_pandas_edgelist(G_NX), False, True),
        ("Pandas Adjacency", nx.to_pandas_adjacency(G_NX), False, True),
    ],
)
def test_incoming_graph_data_not_nx_graph(
    data_type: str, incoming_graph_data: Any, has_club: bool, has_weight: bool
) -> None:
    # See nx.convert.to_networkx_graph for the official supported types
    name = "KarateGraph"
    db.delete_graph(name, drop_collections=True, ignore_missing=True)

    G = nxadb.Graph(
        incoming_graph_data=incoming_graph_data, name=name, write_async=False
    )

    assert len(G.adj) == len(G_NX.adj) == db.collection(G.default_node_type).count()
    assert (
        len(G.nodes)
        == len(G_NX.nodes)
        == db.collection(G.default_node_type).count()
        == G.number_of_nodes()
    )
    edge_col = G.edge_type_func(G.default_node_type, G.default_node_type)
    assert (
        len(G.edges)
        == len(G_NX.edges)
        == db.collection(edge_col).count()
        == G.number_of_edges()
    )
    assert has_club == ("club" in G.nodes["0"])
    assert has_weight == ("weight" in G.adj["0"]["1"])


@pytest.mark.parametrize(
    "data_type, incoming_graph_data, has_club, has_weight",
    [
        ("dict of dicts", G_NX_digraph._adj, False, True),
        (
            "dict of lists",
            {k: list(v) for k, v in G_NX_digraph._adj.items()},
            False,
            False,
        ),
        ("container of edges", list(G_NX_digraph.edges), False, False),
        ("iterator of edges", iter(G_NX_digraph.edges), False, False),
        ("generator of edges", (e for e in G_NX_digraph.edges), False, False),
        ("2D numpy array", nx.to_numpy_array(G_NX_digraph), False, True),
        (
            "scipy sparse array",
            nx.to_scipy_sparse_array(G_NX_digraph),
            False,
            True,
        ),
        ("Pandas EdgeList", nx.to_pandas_edgelist(G_NX_digraph), False, True),
        ("Pandas Adjacency", nx.to_pandas_adjacency(G_NX_digraph), False, True),
    ],
)
def test_incoming_graph_data_not_nx_graph_digraph(
    data_type: str, incoming_graph_data: Any, has_club: bool, has_weight: bool
) -> None:
    # See nx.convert.to_networkx_graph for the official supported types
    name = "KarateGraph"
    db.delete_graph(name, drop_collections=True, ignore_missing=True)

    G = nxadb.DiGraph(
        incoming_graph_data=incoming_graph_data, name=name, write_async=False
    )

    assert (
        len(G.adj)
        == len(G_NX_digraph.adj)
        == db.collection(G.default_node_type).count()
    )
    assert (
        len(G.nodes)
        == len(G_NX_digraph.nodes)
        == db.collection(G.default_node_type).count()
        == G.number_of_nodes()
    )
    edge_col = G.edge_type_func(G.default_node_type, G.default_node_type)
    assert (
        len(G.edges)
        == len(G_NX_digraph.edges)
        == db.collection(edge_col).count()
        == G.number_of_edges()
    )
    assert has_club == ("club" in G.nodes["0"])
    assert has_weight == ("weight" in G.adj["0"]["1"])
