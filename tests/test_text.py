from __future__ import annotations

import pytest

from mia_lite.text import (
    escape_markdown_cell,
    idf_table,
    keyword_overlap,
    keyword_score,
    normalize_number,
    query_keywords,
    tokenize,
    truncate_text,
)


def test_english_stopwords_and_punctuation():
    toks = tokenize("When did Caroline go to the LGBTQ support group?")
    assert "caroline" in toks
    assert "lgbtq" in toks
    assert "support" in toks
    assert "group" in toks
    for stop in ["when", "did", "to", "the"]:
        assert stop not in toks


def test_possessive_and_case_normalisation():
    assert tokenize("Zhang Xiaohong’s brother") == ["zhang", "xiaohong", "brother"]
    assert tokenize("Caroline's DOG") == ["caroline", "dog"]


def test_numeric_normalisation():
    assert normalize_number("05") == "5"
    assert normalize_number("5.0") == "5"
    assert normalize_number("2023") == "2023"
    assert normalize_number("12.50") == "12.5"
    assert normalize_number("0.00") == "0"
    toks = tokenize("On 05/05/2023 she paid 5.0 dollars.")
    assert "2023" in toks and "5" in toks
    assert "05" not in toks


def test_chinese_tokenisation_removes_stopwords():
    toks = tokenize("张小红的性别是什么？")
    joined = "".join(toks)
    assert "张小红" in joined or "小红" in joined
    assert "性别" in joined
    for stop in ["的", "是", "什么"]:
        assert stop not in toks


def test_mixed_language():
    toks = tokenize("Caroline 参加了 LGBTQ support group")
    assert "caroline" in toks
    assert "lgbtq" in toks
    assert "support" in toks
    assert any("参加" in t for t in toks)


def test_empty_query_keywords():
    assert query_keywords("") == []
    assert query_keywords("the and of") == []


def test_keyword_overlap_formula():
    q = ["caroline", "lgbtq", "support", "group"]
    m = ["caroline", "attended", "lgbtq", "support", "group", "2023"]
    score, matched = keyword_overlap(q, m)
    assert score == pytest.approx(1.0)
    assert matched == ["caroline", "group", "lgbtq", "support"]
    score2, _ = keyword_overlap(q, ["caroline", "met", "friends"])
    assert score2 == pytest.approx(0.25)
    score3, _ = keyword_overlap([], m)
    assert score3 == 0.0


def test_idf_and_length_normalised_scores():
    docs = [["a", "b"], ["a"], ["b", "c"], ["d"], ["a", "x", "y", "z"]]
    idf = idf_table(docs)
    assert all(v > 0 for v in idf.values())
    q = ["a", "b"]
    s_idf, _ = keyword_score(q, ["a"], mode="idf", idf=idf)
    s_len, _ = keyword_score(q, ["a"], mode="idf_len", idf=idf)
    assert 0 < s_idf <= 1.0
    assert 0 < s_len <= 1.0
    # longer memory with the same matched term gets a smaller cosine score
    s_len_long, _ = keyword_score(q, ["a", "x", "y", "z"], mode="idf_len", idf=idf)
    assert s_len_long < s_len


def test_unknown_keyword_mode_raises():
    with pytest.raises(ValueError):
        keyword_score(["a"], ["a"], mode="nope", idf={"a": 1.0})
    with pytest.raises(ValueError):
        keyword_score(["a"], ["a"], mode="idf", idf=None)


def test_table_helpers():
    assert escape_markdown_cell("a|b\nc") == "a\\|b<br>c"
    assert truncate_text("a" * 20, 10).endswith("…")
    assert len(truncate_text("a" * 20, 10)) == 10
