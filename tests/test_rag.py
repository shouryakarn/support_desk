"""SupportDesk AI - Tests for the Day 3 RAG pipeline and its agent integration.

- Document processing tests need nothing external.
- Indexing tests use a tiny fake embedding function, so they are fast and can count
  exactly how many texts were embedded (to prove nothing is re-indexed).
- Retrieval quality and agent tests use the REAL local embedding model on the REAL
  knowledge_base/ documents, stored in a temporary database (never in chroma_db/).
- The LLM is always a fake LangChain chat model: no API key, network or credits needed.
  (The first run downloads the free embedding model once, about 80 MB.)
"""

import gc
import shutil
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import MagicMock, patch

from chromadb.api.client import SharedSystemClient
from chromadb.api.types import EmbeddingFunction

import agent
import main
import rag
from prompts import KNOWLEDGE_AGENT_PROMPT
from tests.helpers import CLASSIFICATION, KNOWLEDGE, call_response, function_responses, route, text_response
from tests.test_agent import AgentTestCase
from tools import execute_tool

KB_FILES = ["faq.md", "refund_policy.md", "return_policy.md", "shipping_policy.md", "warranty_policy.md"]


# 1. Helpers
class CountingEmbedding(EmbeddingFunction):
    """A fake, deterministic embedding (word hashing). It counts how many texts it embeds."""

    def __init__(self):
        self.embedded = 0

    def __call__(self, input):
        self.embedded += len(input)
        vectors = []
        for text in input:
            vector = [0.0] * 64
            for word in text.lower().split():
                vector[zlib.crc32(word.encode()) % 64] += 1.0
            vector[0] += 0.01  # never an all-zero vector
            vectors.append(vector)
        return vectors

    @staticmethod
    def name():
        return "counting_test_embedding"

    def get_config(self):
        return {}

    @staticmethod
    def build_from_config(config):
        return CountingEmbedding()


# 2. Every temporary folder lives under one root, deleted when all tests have finished.
#    (ChromaDB keeps its files open while a client exists, so on Windows they can only be
#    deleted after its cached clients are closed.)
TEMP_ROOT = None
REAL_KB = None


def make_temp_dir():
    """Create a new, empty temporary folder for one test."""
    return Path(tempfile.mkdtemp(dir=TEMP_ROOT))


def setUpModule():
    # 2a. One real index (real model + real documents) shared by the retrieval and agent tests
    global TEMP_ROOT, REAL_KB
    # Remove folders left by earlier runs (ChromaDB can keep a few files locked until exit)
    for old_root in Path(tempfile.gettempdir()).glob("supportdesk_test_*"):
        shutil.rmtree(old_root, ignore_errors=True)
    TEMP_ROOT = tempfile.mkdtemp(prefix="supportdesk_test_")
    REAL_KB = rag.get_collection(path=make_temp_dir())
    rag.build_index(REAL_KB)


def tearDownModule():
    global REAL_KB
    REAL_KB = None
    gc.collect()
    SharedSystemClient.clear_system_cache()
    shutil.rmtree(TEMP_ROOT, ignore_errors=True)


def use_real_kb(test_case):
    """Make search_knowledge_base use the temporary real index for this test."""
    patcher = patch.object(rag, "_knowledge_base", REAL_KB)
    patcher.start()
    test_case.addCleanup(patcher.stop)


def sources(result):
    return [hit["source"] for hit in result["results"]]


# ---------------------------------------------------------------------------
# Document processing
# ---------------------------------------------------------------------------


class TestDocumentProcessing(unittest.TestCase):
    # 3. All sample documents are loaded, in a stable order
    def test_load_knowledge_base(self):
        documents = rag.load_documents()
        self.assertEqual([d["source"] for d in documents], KB_FILES)
        self.assertTrue(all(d["text"] for d in documents))

    # 4. Only .md/.txt files are loaded; empty files are skipped; a missing folder is an error
    def test_load_filters_files(self):
        folder = make_temp_dir()
        (folder / "a.md").write_text("# A\nhello", encoding="utf-8")
        (folder / "b.txt").write_text("plain text", encoding="utf-8")
        (folder / "c.pdf").write_text("ignored", encoding="utf-8")
        (folder / "empty.md").write_text("   ", encoding="utf-8")
        self.assertEqual([d["source"] for d in rag.load_documents(folder)], ["a.md", "b.txt"])
        with self.assertRaises(FileNotFoundError):
            rag.load_documents(folder / "missing")

    # 5. Chunks respect the size limit and neighbouring chunks share exactly `overlap` words
    def test_chunk_size_and_overlap(self):
        words = [f"w{i}" for i in range(23)]
        chunks = rag.chunk_text(" ".join(words), chunk_size=10, overlap=3)
        self.assertEqual(len(chunks), 3)
        split = [chunk.split() for chunk in chunks]
        self.assertTrue(all(len(c) <= 10 for c in split))
        self.assertEqual(split[0][-3:], split[1][:3])  # overlap
        self.assertEqual(split[1][-3:], split[2][:3])
        self.assertEqual(split[0][0], "w0")
        self.assertEqual(split[-1][-1], "w22")  # nothing lost at the end

    # 6. Edge cases: short text, empty text, invalid settings
    def test_chunk_edge_cases(self):
        self.assertEqual(rag.chunk_text("only five words in here", 10, 3), ["only five words in here"])
        self.assertEqual(rag.chunk_text("a b c d e f g h", 5, 2), ["a b c d e", "d e f g h"])
        self.assertEqual(rag.chunk_text("   ", 10, 3), [])
        with self.assertRaises(ValueError):
            rag.chunk_text("text", 10, 10)
        with self.assertRaises(ValueError):
            rag.chunk_text("text", 0, 0)

    # 7. Markdown is split into sections; chunks carry title, heading and metadata
    def test_chunk_document(self):
        text = "# Shipping Policy\n\n## Free Shipping\nFree over $50.\n\n## Express\nTwo days."
        chunks = rag.chunk_document({"source": "ship.md", "text": text})
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0]["text"], "Shipping Policy - Free Shipping\nFree over $50.")
        self.assertEqual(chunks[1]["metadata"]["section"], "Express")
        self.assertEqual(chunks[1]["metadata"]["source"], "ship.md")

    # 8. Chunk IDs are unique and stable (the same document always gives the same IDs)
    def test_chunk_ids_stable_and_unique(self):
        documents = rag.load_documents()
        first = [c["id"] for d in documents for c in rag.chunk_document(d)]
        second = [c["id"] for d in documents for c in rag.chunk_document(d)]
        self.assertEqual(first, second)
        self.assertEqual(len(first), len(set(first)))
        # Every real chunk fits the word limit (+ the title/heading line)
        for document in documents:
            for chunk in rag.chunk_document(document):
                body = chunk["text"].split("\n", 1)[1]
                self.assertLessEqual(len(body.split()), rag.CHUNK_SIZE)


# ---------------------------------------------------------------------------
# Indexing (fake embedding)
# ---------------------------------------------------------------------------


class TestIndexing(unittest.TestCase):
    def setUp(self):
        # 9. A private copy of the knowledge base and an empty temporary database
        self.docs = make_temp_dir()
        for name in KB_FILES:
            shutil.copy(rag.KNOWLEDGE_BASE_DIR / name, self.docs / name)
        self.db = make_temp_dir()
        self.embedding = CountingEmbedding()
        self.collection = rag.get_collection(path=self.db, embedding_function=self.embedding)

    # 10. The collection uses cosine distance
    def test_cosine_space(self):
        self.assertEqual(self.collection.configuration["hnsw"]["space"], "cosine")

    # 11. First run indexes everything; the second run embeds nothing and adds no duplicates
    def test_no_reindexing_and_no_duplicates(self):
        first = rag.build_index(self.collection, self.docs)
        self.assertEqual(first["added"], first["total_chunks"])
        self.assertEqual(first["documents"], 5)
        embedded_after_first = self.embedding.embedded

        second = rag.build_index(self.collection, self.docs)
        self.assertEqual((second["added"], second["removed"]), (0, 0))
        self.assertEqual(second["unchanged"], first["total_chunks"])
        self.assertEqual(self.embedding.embedded, embedded_after_first)  # nothing re-embedded
        self.assertEqual(self.collection.count(), first["total_chunks"])  # no duplicates

    # 12. The index persists on disk: reopening the database finds everything already indexed
    def test_index_persists(self):
        first = rag.build_index(self.collection, self.docs)
        reopened = rag.get_collection(path=self.db, embedding_function=CountingEmbedding())
        self.assertEqual(reopened.count(), first["total_chunks"])
        self.assertEqual(rag.build_index(reopened, self.docs)["added"], 0)

    # 13. Editing a document re-indexes only the changed chunks and removes the old ones
    def test_changed_document_updates_only_changes(self):
        first = rag.build_index(self.collection, self.docs)
        path = self.docs / "faq.md"
        path.write_text(path.read_text(encoding="utf-8") + "\n## New Question\nA brand new answer.\n", encoding="utf-8")

        before = self.embedding.embedded
        second = rag.build_index(self.collection, self.docs)
        self.assertEqual((second["added"], second["removed"]), (1, 0))
        self.assertEqual(self.embedding.embedded - before, 1)  # only the new chunk was embedded
        self.assertEqual(self.collection.count(), first["total_chunks"] + 1)

        # Edit an existing section: its old chunk is replaced, not duplicated
        path.write_text(path.read_text(encoding="utf-8").replace("A brand new answer.", "An edited answer."), encoding="utf-8")
        third = rag.build_index(self.collection, self.docs)
        self.assertEqual((third["added"], third["removed"]), (1, 1))
        self.assertEqual(self.collection.count(), third["total_chunks"])

    # 14. Deleting a document removes its chunks from the index
    def test_deleted_document_removed(self):
        rag.build_index(self.collection, self.docs)
        (self.docs / "warranty_policy.md").unlink()
        stats = rag.build_index(self.collection, self.docs)
        self.assertGreater(stats["removed"], 0)
        stored = self.collection.get(include=["metadatas"])["metadatas"]
        self.assertNotIn("warranty_policy.md", {m["source"] for m in stored})

    # 15. search_knowledge_base indexes an EMPTY database once, and never re-indexes otherwise
    def test_search_does_not_reindex(self):
        # 15a. Database already has data: three searches, zero indexing runs
        rag.build_index(self.collection, self.docs)
        embedded = self.embedding.embedded
        with patch.object(rag, "_knowledge_base", self.collection), \
             patch.object(rag, "build_index") as build:
            for _ in range(3):
                rag.search_knowledge_base("refunds")
            build.assert_not_called()
        self.assertEqual(self.embedding.embedded - embedded, 3)  # only the 3 queries were embedded

        # 15b. Empty database: the first search triggers indexing exactly once

        empty = rag.get_collection(path=make_temp_dir(), embedding_function=CountingEmbedding())
        with patch.object(rag, "_knowledge_base", empty), \
             patch.object(rag, "sync_knowledge_base") as sync:
            rag.search_knowledge_base("refunds")
            sync.assert_called_once()


# ---------------------------------------------------------------------------
# Retrieval quality (real embedding model, real documents)
# ---------------------------------------------------------------------------


class TestRetrievalQuality(unittest.TestCase):
    def setUp(self):
        use_real_kb(self)

    def assertTopSource(self, query, expected):
        result = rag.search_knowledge_base(query)
        self.assertTrue(result["found"], f"Nothing found for {query!r}")
        self.assertTrue(result["results"][0]["source"].startswith(expected), f"{query!r} -> {sources(result)}")
        return result

    # 16. Direct policy questions find the matching document
    def test_direct_questions(self):
        self.assertTopSource("What is your return policy?", "return_policy.md")
        self.assertTopSource("What is your refund processing time?", "refund_policy.md (Refund Processing Times)")
        self.assertTopSource("What payment methods do you accept?", "faq.md (Which payment methods")
        self.assertTopSource("How much does express shipping cost?", "shipping_policy.md (Shipping Methods")

    # 17. Semantic search: differently worded questions, with few shared keywords
    def test_semantic_paraphrases(self):
        result = rag.search_knowledge_base("How long until I get my money back?")
        self.assertIn("refund_policy.md (Refund Processing Times)", sources(result))
        self.assertTopSource("Can I send back earbuds after opening them?", "return_policy.md (Items That Cannot Be Returned)")
        self.assertTopSource("Do you take Apple Pay?", "faq.md (Which payment methods")
        self.assertTopSource("My keyboard stopped working after a year, is it covered?", "warranty_policy.md")

    # 18. Multi-part questions retrieve several different chunks that together hold the answer
    def test_multi_chunk_question(self):
        result = rag.search_knowledge_base(
            "If I return a broken item, who pays for return shipping and how fast is the refund?"
        )
        found = sources(result)
        self.assertIn("return_policy.md (Return Shipping Costs)", found)
        self.assertIn("refund_policy.md (Refund Processing Times)", found)
        self.assertGreaterEqual(len({s.split(" ")[0] for s in found}), 2)  # 2+ different documents

    # 19. Questions the documents do not answer return found=False instead of weak matches
    def test_unavailable_information(self):
        for query in [
            "Do you offer a student discount?",
            "Do you offer gift wrapping?",
            "Do you have a loyalty rewards program?",
            "What is the capital of France?",
        ]:
            result = rag.search_knowledge_base(query)
            self.assertTrue(result["success"])
            self.assertFalse(result["found"], f"{query!r} unexpectedly matched {sources(result)}")
            self.assertEqual(result["results"], [])

    # 20. Results: at most TOP_K, most similar first, above the threshold, with a source
    def test_result_format(self):
        result = rag.search_knowledge_base("refund for a cancelled order")
        similarities = [hit["similarity"] for hit in result["results"]]
        self.assertLessEqual(len(similarities), rag.TOP_K)
        self.assertEqual(similarities, sorted(similarities, reverse=True))
        self.assertTrue(all(s >= rag.MIN_SIMILARITY for s in similarities))
        self.assertTrue(all(hit["source"] and hit["text"] for hit in result["results"]))

    # 21. Invalid queries are rejected
    def test_invalid_query(self):
        for query in ["", "   ", None, 42]:
            self.assertFalse(rag.search_knowledge_base(query)["success"])


# ---------------------------------------------------------------------------
# Agent integration (fake Gemini, real retrieval)
# ---------------------------------------------------------------------------


class TestAgentIntegration(AgentTestCase):
    """Day 6: knowledge questions are routed to the Knowledge Agent (the only agent with the RAG tool)."""

    def setUp(self):
        super().setUp()
        use_real_kb(self)

    def use_llm(self, *responses, classification=KNOWLEDGE):
        return super().use_llm(*responses, classification=classification)

    # 22. The tool is registered, bound to the Knowledge Agent's model and explained in its prompt
    def test_tool_registered(self):
        self.assertIn("search_knowledge_base", self.use_llm().bound_tools[0])  # knowledge agent binding
        self.assertIn("search_knowledge_base", KNOWLEDGE_AGENT_PROMPT)
        self.assertIn("Source:", KNOWLEDGE_AGENT_PROMPT)
        self.assertTrue(execute_tool("search_knowledge_base", {"query": "refund time"}, self.alice_ctx)["found"])
        self.assertFalse(execute_tool("search_knowledge_base", {"question": "x"}, self.alice_ctx)["success"])

    # 23. The LLM calls the tool, the chunks go back as a ToolMessage, then the answer
    def test_knowledge_question(self):
        llm = self.use_llm(
            call_response(("search_knowledge_base", {"query": "How long do refunds take?"})),
            text_response("Refunds are issued within 5 to 7 business days. Source: refund_policy.md"),
        )
        result = self.turn("How long do refunds take?")

        self.assertIn("Source: refund_policy.md", result.reply)
        self.assertIn("refund_policy.md (Refund Processing Times)", result.sources)
        sent = function_responses(self.messages())[0]
        self.assertEqual(sent.name, "search_knowledge_base")
        self.assertTrue(sent.response["found"])
        self.assertIn("refund_policy.md (Refund Processing Times)", [hit["source"] for hit in sent.response["results"]])
        self.assertIn("5 to 7 business days", " ".join(hit["text"] for hit in sent.response["results"]))
        # The second LLM call received the retrieved chunks
        self.assertEqual(function_responses(llm.sent_histories[1])[0].response, sent.response)
        state = self.state()
        self.assertEqual(state["tool_results"][0]["tool"], "search_knowledge_base")
        self.assertIsNone(state["current_order_id"])
        self.assertIsNone(state["pending_approval"])

    # 24. Unanswerable question: the LLM receives found=False (so it can say it does not know)
    def test_unavailable_information(self):
        self.use_llm(
            call_response(("search_knowledge_base", {"query": "student discount"})),
            text_response("I'm sorry, I don't have information about student discounts."),
        )
        self.turn("Do you offer a student discount?")
        sent = function_responses(self.messages())[0].response
        self.assertTrue(sent["success"])
        self.assertFalse(sent["found"])
        self.assertIn("No relevant information", sent["message"])

    # 25. Knowledge + order facts in one turn: Day 6 = two agents in sequence, both results sent back
    def test_knowledge_and_order_in_one_turn(self):
        self.use_llm(
            call_response(("get_order_status", {"order_id": "101"})),
            text_response("Order #101 has shipped."),
            call_response(("search_knowledge_base", {"query": "What can I do if my package is delayed?"})),
            text_response("If it is late, contact us after 5 business days. Source: shipping_policy.md"),
            text_response("Order #101 has shipped. If it is late, contact us after 5 business days. Source: shipping_policy.md"),
            classification=route("operations", "knowledge"),
        )
        result = self.turn("Order 101 is late, what is your policy?")
        sent = function_responses(self.messages())
        self.assertEqual([r.name for r in sent], ["get_order_status", "search_knowledge_base"])
        self.assertEqual(sent[0].response["status"], "Shipped")
        self.assertIn("shipping_policy.md (Delayed or Lost Packages)", [h["source"] for h in sent[1].response["results"]])
        self.assertEqual(self.state()["current_order_id"], "101")
        self.assertEqual(result.agents_used, ["operations", "knowledge"])
        self.assertIn("shipping_policy.md (Delayed or Lost Packages)", result.sources)

    # 26. Existing features still work after a knowledge question: tracking + cancellation approval
    def test_order_flow_after_knowledge_question(self):
        self.use_llm(
            call_response(("search_knowledge_base", {"query": "cancel order refund"})),
            text_response("Pending orders can be cancelled. Source: faq.md"),
            call_response(("get_order_status", {"order_id": "102"})),
            call_response(("cancel_order", {"order_id": "102"})),
            classification=[KNOWLEDGE, CLASSIFICATION],  # Knowledge Agent, then Operations Agent
        )
        self.turn("Can I cancel an order?")
        reply = self.turn("Cancel order 102").reply
        self.assertIn("yes or no", reply)
        self.assertEqual(self.stored_order(102).status, "Pending")  # not cancelled before approval

        reply = self.turn("yes").reply
        self.assertIn("has been cancelled", reply)
        self.assertEqual(self.stored_order(102).status, "Cancelled")  # committed to the database

    # 27. A broken vector database does not crash the agent: the LLM receives an error result
    def test_knowledge_base_failure(self):
        broken = MagicMock()
        broken.count.side_effect = RuntimeError("database unavailable")
        with patch.object(rag, "_knowledge_base", broken), patch("builtins.print"):
            self.use_llm(
                call_response(("search_knowledge_base", {"query": "refunds"})),
                text_response("Sorry, I can't look that up right now."),
            )
            self.turn("How do refunds work?")
        sent = function_responses(self.messages())[0].response
        self.assertFalse(sent["success"])
        self.assertEqual(sent["error_code"], "tool_error")
        self.assertNotIn("database unavailable", sent["error"])  # internal details stay in the server log

    # 28. The trace shows sources and scores instead of whole chunks
    def test_trace_summary(self):
        result = rag.search_knowledge_base("express shipping price")
        summary = agent.describe_result("search_knowledge_base", result)
        self.assertIn("shipping_policy.md", summary)
        self.assertNotIn("\n", summary)
        self.assertEqual(agent.describe_result("search_knowledge_base", {"success": True, "found": False}),
                         "no relevant chunks found")

    # 29. Startup indexing problems only print a warning (order features keep working)
    def test_startup_indexing_failure(self):
        with patch.object(rag, "sync_knowledge_base", side_effect=RuntimeError("disk full")), \
             patch("builtins.print") as fake_print:
            main.prepare_knowledge_base()
        self.assertIn("disk full", fake_print.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
