"""Smoke tests for the end-to-end pipeline."""
from __future__ import annotations

from cluster_text.loader import load_texts
from cluster_text.pipeline import PipelineConfig, run_pipeline


FOOD = [
    "The pasta was perfectly cooked and the sauce was incredible.",
    "Loved the cozy atmosphere and the friendly waiter.",
    "Pizza arrived cold and the cheese was rubbery.",
    "Best tiramisu I've had outside of Italy.",
    "Great wine selection and the sommelier was knowledgeable.",
    "The steak was overcooked and dry, very disappointing.",
]
TECH = [
    "The new MacBook is incredibly fast and the screen is gorgeous.",
    "Battery life on this phone is terrible, dies by lunch.",
    "Setting up the router took hours and the app is buggy.",
    "This wireless mouse pairs instantly and tracks beautifully.",
    "Camera quality on the new phone is a huge upgrade.",
    "USB-C everywhere finally, no more dongle hunting.",
]
TRAVEL = [
    "Flight was delayed three hours with no explanation.",
    "The hotel room had a stunning view of the harbor.",
    "Lost my luggage on the connecting flight, still missing.",
    "Beach was pristine and the snorkeling was unreal.",
    "The resort breakfast buffet had endless options.",
    "Our taxi driver took the scenic route to inflate the fare.",
]


def test_kmeans_pipeline_runs_and_separates_topics():
    docs = load_texts(FOOD + TECH + TRAVEL)
    cfg = PipelineConfig(
        vectorizer="tfidf",
        algorithm="kmeans",
        n_clusters=3,
    )
    result = run_pipeline(docs, cfg)

    assert len(result.documents) == len(FOOD) + len(TECH) + len(TRAVEL)
    assert result.clustering.n_clusters == 3
    assert len([s for s in result.summaries if s.cluster_id != -1]) == 3
    # every cluster has at least one keyword and one exemplar
    for s in result.summaries:
        assert s.size > 0
        assert len(s.exemplars) >= 1


def test_dbscan_pipeline_runs():
    docs = load_texts(FOOD + TECH + TRAVEL)
    cfg = PipelineConfig(
        vectorizer="tfidf",
        algorithm="dbscan",
        dbscan_eps=0.9,
        dbscan_min_samples=2,
        dbscan_metric="cosine",
    )
    result = run_pipeline(docs, cfg)
    # DBSCAN should succeed and produce labels for every doc
    assert len(result.clustering.labels) == len(docs)


def test_auto_k_selection():
    docs = load_texts(FOOD + TECH + TRAVEL)
    cfg = PipelineConfig(
        vectorizer="tfidf",
        algorithm="kmeans",
        n_clusters=None,
        auto_k_range=(2, 5),
    )
    result = run_pipeline(docs, cfg)
    assert 2 <= result.clustering.n_clusters <= 5


def test_auto_k_on_large_input_uses_sampled_silhouette():
    """Above the sample threshold auto-K still finds well-separated blobs."""
    import numpy as np
    from cluster_text.clustering import SILHOUETTE_SAMPLE_SIZE, suggest_kmeans_k

    rng = np.random.default_rng(0)
    centers = np.array([[0, 0], [10, 10], [0, 10]])
    X = np.vstack([c + rng.normal(scale=0.5, size=(2000, 2)) for c in centers])
    assert X.shape[0] > SILHOUETTE_SAMPLE_SIZE
    assert suggest_kmeans_k(X, 2, 6) == 3


def test_sampled_silhouette_keeps_tiny_clusters():
    """A 5-point cluster among 20k points must not vanish from the sample."""
    import numpy as np
    from cluster_text.clustering import _silhouette

    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(size=(20000, 2)), rng.normal(loc=50, size=(5, 2))])
    labels = np.array([0] * 20000 + [1] * 5)
    assert _silhouette(X, labels) > 0


def test_sampled_silhouette_stays_bounded():
    """The sample passed to silhouette_score never exceeds the fixed budget."""
    import numpy as np
    import sklearn.metrics
    from cluster_text.clustering import SILHOUETTE_SAMPLE_SIZE, _silhouette

    rng = np.random.default_rng(0)
    # n above the budget, few clusters: sampling actually happens.
    X = np.vstack([c + rng.normal(scale=0.5, size=(4000, 2))
                   for c in np.array([[0, 0], [10, 10], [0, 10]])])
    labels = np.repeat(np.arange(3), 4000)

    sizes = []
    real = sklearn.metrics.silhouette_score
    sklearn.metrics.silhouette_score = lambda Xs, ls, *a, **k: sizes.append(Xs.shape[0]) or 0.0
    try:
        _silhouette(X, labels)
    finally:
        sklearn.metrics.silhouette_score = real
    assert sizes and sizes[-1] <= SILHOUETTE_SAMPLE_SIZE


def test_sampled_silhouette_unavailable_when_budget_cannot_fit_clusters():
    """When clusters can't each keep >=2 sampled members, report unavailable,
    not a misleadingly low score from singleton-reduced clusters."""
    import numpy as np
    from cluster_text.clustering import _silhouette_safe

    rng = np.random.default_rng(0)
    # 4,999 well-separated clusters of two coincident points each: the exact
    # silhouette is 1.0, but it cannot be sampled within the budget. The old
    # one-rep-per-cluster fill made 4,998 of them singletons and returned ~0.
    centers = rng.normal(scale=100, size=(4999, 2))
    X = np.repeat(centers, 2, axis=0)
    labels = np.repeat(np.arange(4999), 2)
    assert _silhouette_safe(X, labels) is None


def test_sampled_silhouette_many_tiny_clusters_is_bounded_or_unavailable():
    """A huge number of tiny clusters never blows the sample past the budget."""
    import numpy as np
    from cluster_text.clustering import _silhouette_safe

    rng = np.random.default_rng(0)
    X = rng.normal(size=(100000, 2))
    labels = np.repeat(np.arange(20000), 5)  # 20k clusters, far above the budget
    # Can't keep two members of every cluster within 5,000, so: unavailable.
    assert _silhouette_safe(X, labels) is None

    # When clusters outnumber the budget the estimate is undefined, not a crash.
    assert _silhouette_safe(X, labels) is None


def test_tfidf_stays_sparse_and_matches_dense_results():
    """TF-IDF is kept as a CSR matrix end to end, with the same clustering,
    silhouette and exemplars as the densified matrix."""
    import numpy as np
    import pytest
    from scipy import sparse
    from cluster_text.clustering import _silhouette_safe
    from cluster_text.summarize import _pick_exemplars, _top_tfidf_keywords

    docs = load_texts(FOOD + TECH + TRAVEL)
    result = run_pipeline(docs, PipelineConfig(vectorizer="tfidf", n_clusters=3))
    X = result.vectorization.matrix
    assert sparse.issparse(X)
    dense = X.toarray()
    labels = result.clustering.labels

    assert result.clustering.silhouette == pytest.approx(_silhouette_safe(dense, labels))
    texts = [d.text for d in docs]
    for s in result.summaries:
        idx = np.flatnonzero(labels == s.cluster_id)
        assert s.exemplars == _pick_exemplars(dense, idx, texts, 3)[1]

    # Keyword ranking reads the same from sparse and dense rows (no ties here).
    M = np.array([[0.0, 0.3, 0.1, 0.6], [0.2, 0.4, 0.0, 0.5]])
    names = ["a", "b", "c", "d"]
    idx = np.array([0, 1])
    assert _top_tfidf_keywords(sparse.csr_matrix(M), names, idx, 3) == \
        _top_tfidf_keywords(M, names, idx, 3) == ["d", "b", "a"]


def test_same_named_files_get_distinct_ids(tmp_path):
    """Record ids stay unique when files in different folders share a name."""
    from cluster_text.loader import load_text_files

    for year in ("2024", "2025"):
        (tmp_path / "corpus" / year).mkdir(parents=True)
        (tmp_path / "corpus" / year / "notes.txt").write_text(f"first {year}\nsecond {year}\n")
    (tmp_path / "corpus" / "top.txt").write_text("only\n")

    ids = [d.id for d in load_text_files([tmp_path / "corpus"])]
    assert ids == ["2024/notes.txt:0", "2024/notes.txt:1",
                   "2025/notes.txt:0", "2025/notes.txt:1", "top.txt:0"]

    # Passed directly, a unique file keeps its bare name; colliding names
    # fall back to the path as given.
    a = tmp_path / "corpus" / "2024" / "notes.txt"
    b = tmp_path / "corpus" / "2025" / "notes.txt"
    top = tmp_path / "corpus" / "top.txt"
    ids = [d.id for d in load_text_files([a, b, top])]
    assert len(set(ids)) == len(ids) == 5
    assert ids[0] == f"{a.as_posix()}:0" and ids[-1] == "top.txt:0"


def test_documents_without_shared_terms_are_not_a_cluster():
    """Documents with an empty TF-IDF vector used to form one large cluster
    with a flattering silhouette."""
    import numpy as np
    import pytest

    docs = load_texts([
        "red apple pie", "red apple tart", "blue ocean wave", "blue ocean tide",
        "quantum chromodynamics", "medieval tapestry", "volcanic glass",
    ])
    for cfg in (PipelineConfig(n_clusters=2),
                PipelineConfig(algorithm="dbscan", dbscan_eps=1.0, dbscan_min_samples=2)):
        result = run_pipeline(docs, cfg)
        labels = result.clustering.labels
        assert (labels[4:] == -1).all()
        assert result.clustering.n_noise == 3
    result = run_pipeline(docs, PipelineConfig(n_clusters=2))
    labels = result.clustering.labels
    assert labels[0] == labels[1] != labels[2] == labels[3]
    assert result.clustering.n_clusters == 2
    assert result.clustering.silhouette == pytest.approx(1.0)
    assert np.sum([s.size for s in result.summaries]) == len(docs)


def test_sample_tickets_separate_by_topic():
    from pathlib import Path

    import numpy as np
    from sklearn.metrics import adjusted_rand_score
    from cluster_text.loader import load_text_files

    docs = load_text_files([Path(__file__).parent.parent / "samples" / "tickets.txt"])
    result = run_pipeline(docs, PipelineConfig(n_clusters=3))
    labels = result.clustering.labels
    kept = labels != -1
    assert kept.sum() >= 22
    topics = np.repeat([0, 1, 2], 8)
    assert adjusted_rand_score(topics[kept], labels[kept]) > 0.5


def _cli(capsys, *args):
    from cluster_text.cli import main
    code = main([str(a) for a in args])
    return code, capsys.readouterr()


def test_cli_reports_bad_input_without_a_traceback(tmp_path, capsys):
    stop_words = tmp_path / "stop.txt"
    stop_words.write_text("the and\nof it\n")
    good = tmp_path / "good.txt"
    good.write_text("red apple\nred pear\n")
    for args in ([stop_words], [good, "-k", 0], [good, "--algorithm", "dbscan", "--eps", 0]):
        code, out = _cli(capsys, *args)
        assert code == 2
        assert out.err.startswith("Could not cluster: ")


def test_report_is_utf8_and_ignores_a_byte_order_mark(tmp_path, capsys):
    import json

    src = tmp_path / "in.txt"
    src.write_bytes("\ufeffcrème brûlée 日本\ncrème caramel\n".encode("utf-8"))
    report = tmp_path / "out" / "report.json"
    code, _ = _cli(capsys, src, "-k", 1, "--output", report)
    assert code == 0
    raw = report.read_bytes().decode("utf-8")
    assert "crème" in raw and "\ufeff" not in raw
    assert json.loads(raw)["n_documents"] == 2


def test_cli_survives_a_console_that_cannot_print_the_text(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    src = tmp_path / "in.txt"
    src.write_text("日本 apple\n日本 pear\n", encoding="utf-8")
    env = {**os.environ, "PYTHONIOENCODING": "ascii",
           "PYTHONPATH": str(Path(__file__).parent.parent / "src")}
    done = subprocess.run([sys.executable, "-m", "cluster_text.cli", str(src), "-k", "1"],
                          env=env, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
