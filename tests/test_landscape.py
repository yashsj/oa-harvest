from oa_harvest.landscape import compute_landscape


def test_compute_landscape_empty():
    result = compute_landscape([], [])
    assert result.empty
    assert list(result.columns) == ["claim_id", "x", "y", "cluster"]


def test_compute_landscape_shape_and_columns():
    claim_ids = [f"c{i}" for i in range(6)]
    texts = [
        "The model achieves 92% accuracy on ImageNet.",
        "Our encoder uses a ResNet-50 backbone.",
        "This approach may not generalize to video data.",
        "The model achieves 94% accuracy on CIFAR.",
        "Our encoder uses a Vision Transformer backbone.",
        "Prior work found limitations in low-data regimes.",
    ]

    result = compute_landscape(claim_ids, texts, n_clusters=2)

    assert len(result) == 6
    assert set(result["claim_id"]) == set(claim_ids)
    assert result["cluster"].nunique() <= 2
    assert result["x"].notna().all()
    assert result["y"].notna().all()


def test_compute_landscape_never_exceeds_n_claims_clusters():
    claim_ids = ["a", "b", "c"]
    texts = ["alpha text", "beta text", "gamma text"]

    result = compute_landscape(claim_ids, texts, n_clusters=10)

    assert result["cluster"].nunique() <= 3
