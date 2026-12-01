"""Live-backend conformance: needs `docker compose up -d` and `pip install -e '.[postgres,opensearch]'`. Run: pytest -m integration"""
import pytest

from bond import ingest
from bond.stores import create_store
from bond.testing import HashEmbedder
from tests.test_core import DOCS

pytestmark = pytest.mark.integration
CASES = {"qdrant": dict(url="http://localhost:6334", collection="bond_it"),
         "opensearch": dict(hosts=["http://localhost:9201"], index="bond_it"),
         "postgres": dict(dsn="postgresql://postgres:bond@localhost:5433/bond", table="bond_it")}


@pytest.mark.parametrize("kind", CASES)
async def test_backend(kind):
    e = HashEmbedder()
    s = create_store(kind, e.dim, **CASES[kind])
    await s.delete([d for d, _ in DOCS]) if kind != "opensearch" else None
    await ingest(s, e, DOCS)
    if kind == "opensearch":
        await s._c.indices.refresh(index="bond_it")
    top = await s.query((await e.embed(["programming language"]))[0], 2)
    assert {c.document_id for c, _ in top} == {"python", "rust"}
    assert (await s.text_query("Guido", 2))[0][0].document_id == "python"
    assert {c.document_id for c, _ in await s.query((await e.embed(["x"]))[0], 4, document_ids=["cats"])} == {"cats"}
    await s.delete(["cats"])
    await s.close()
