from pmo_benchmark.population import initial_population, load_zinc


def test_load_zinc_returns_many_smiles():
    molecules = load_zinc()
    assert len(molecules) > 100_000
    assert all(isinstance(item, str) for item in molecules[:100])


def test_initial_population_is_deterministic_for_same_seed():
    first = initial_population(seed=0, size=100)
    second = initial_population(seed=0, size=100)
    assert first == second


def test_initial_population_differs_across_seeds():
    assert initial_population(seed=0, size=100) != initial_population(seed=1, size=100)


def test_initial_population_has_no_duplicates_and_exact_size():
    population = initial_population(seed=3, size=100)
    assert len(population) == 100
    assert len(set(population)) == 100
