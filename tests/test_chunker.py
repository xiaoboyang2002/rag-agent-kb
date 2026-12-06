"""切片器单测：标题路径、长度约束、重叠、代码块不拆。"""
from app.services.chunker import chunk_text

SAMPLE = """# FastAPI 教程

前言一段。

## Path Parameters

你可以在路径中声明参数：

```python
@app.get("/items/{item_id}")
async def read_item(item_id: int):
    return {"item_id": item_id}
```

路径参数会自动做类型转换和校验。

### Order Matters

路由声明顺序很重要，固定路径要放在动态路径前面。
"""


def test_title_path_and_count():
    chunks = chunk_text("tutorial/path-params.md", "Path Parameters", SAMPLE, size=400, overlap=50)
    assert len(chunks) >= 2
    assert all(c.doc_id == "tutorial/path-params.md" for c in chunks)
    assert chunks[0].title.startswith("Path Parameters")
    # 子标题带层级路径
    sub = [c for c in chunks if "Order Matters" in c.title]
    assert sub, "子标题应出现在标题路径中"
    assert ">" in sub[0].title


def test_ordinal_is_sequential():
    chunks = chunk_text("a.md", "A", SAMPLE, size=300, overlap=30)
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))


def test_code_block_not_split():
    chunks = chunk_text("a.md", "A", SAMPLE, size=400, overlap=50)
    joined = "\n".join(c.text for c in chunks)
    assert '```python' in joined and 'read_item' in joined
    # 任一切片内，代码块的开头和结尾成对
    for c in chunks:
        assert c.text.count("```") % 2 == 0


def test_long_paragraph_hard_split():
    long_text = "# T\n\n" + ("句子。" * 1000)
    chunks = chunk_text("b.md", "T", long_text, size=500, overlap=100)
    assert len(chunks) > 1
    assert all(len(c.text) <= 500 for c in chunks)
    # 相邻块有重叠
    assert chunks[1].text[:20] in chunks[0].text


def test_empty_text():
    assert chunk_text("c.md", "C", "", size=100, overlap=0) == []


def test_heading_anchor_stripped_and_doc_title_not_duplicated():
    text = "# WebSockets\n\nintro\n\n## WebSockets { #websockets }\n\nbody here\n"
    chunks = chunk_text("advanced/websockets.md", "WebSockets", text)
    titles = {c.title for c in chunks}
    assert all("{ #" not in t for t in titles), titles
    # 文档标题与一级标题同名时不重复拼接
    assert "WebSockets > WebSockets" not in " ".join(titles)
    assert "WebSockets" in titles  # 一级标题同名 → 只保留文档标题
