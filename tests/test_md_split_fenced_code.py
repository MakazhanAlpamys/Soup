"""Regression for #3063: headings inside fenced code blocks are not sections."""

from soup_cli.utils.data_pipeline import split_markdown_by_headings

DOC = """# Title

Intro paragraph.

## Section A

Content A line 1.
Content A line 2.

```python
# not a heading
print("x")
```

## Section B

Content B.
"""


def test_backtick_fence_comment_is_not_a_section():
    records = split_markdown_by_headings(DOC)
    sections = [rec["section"] for rec in records]
    assert sections == ["Title", "Section A", "Section B"]
    section_a = records[1]["text"]
    assert "# not a heading" in section_a
    assert 'print("x")' in section_a


def test_tilde_fence_comment_is_not_a_section():
    text = "## Setup\n\n~~~bash\n# install deps\npip install x\n~~~\n\n## Next\n\nDone.\n"
    records = split_markdown_by_headings(text)
    assert [rec["section"] for rec in records] == ["Setup", "Next"]
    assert "# install deps" in records[0]["text"]


def test_info_string_line_does_not_close_fence():
    text = "## Code\n\n```\n```python\n# still code\n```\n\n## Next\n\nDone.\n"
    records = split_markdown_by_headings(text)
    assert [rec["section"] for rec in records] == ["Code", "Next"]
    assert "# still code" in records[0]["text"]


def test_unclosed_fence_does_not_swallow_later_headings():
    text = "## One\n\n```\nstray marker\n\n## Two\n\nBody two.\n"
    records = split_markdown_by_headings(text)
    assert [rec["section"] for rec in records] == ["One", "Two"]
