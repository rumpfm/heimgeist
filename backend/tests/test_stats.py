from heimgeist.core.data.stats import auto_histogram


def test_histogram_fits_the_data() -> None:
    short = auto_histogram([3, 5, 8, 12, 20] * 20)
    lengths = list(range(0, 5000, 7))
    long = auto_histogram(lengths)
    assert short["bin_width"] == 1 and short["overflow_from"] == 21  # every length has its own bar
    assert long["bin_width"] == 200 and long["overflow_from"] == 5000  # 99% fall before the last bin
    assert len(long["counts"]) <= 32 and sum(long["counts"]) == len(lengths)
