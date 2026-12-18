from collections import defaultdict
import csv
import io
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch, MagicMock

from app.intent import classify_intent
from app.timetable import PAIR, SCHEDULE, plan, validate_rows, lookup, valid_docs, valid_live
from scripts.import_timetable import records


class TimetableTests(unittest.TestCase):
    def test_classifier_and_station_resolution(self):
        for q in ("Trains from BZA to HYB?", "Trains between Vijayawada Junction and Hyderabad Deccan Nampally"):
            self.assertEqual(plan(q, classify_intent(q)), (PAIR, ("BZA", "HYB")))
        q = "schedule of 17225"
        self.assertEqual(plan(q, classify_intent(q)), (SCHEDULE, ("17225",)))

    def test_semantic_live_and_ambiguous_fallback(self):
        for q in ("Cancellation rules for sleeper class", "Where is 17225 now?",
                  "Trains from BZA to BZA", "Trains from BZA to unknown-station"):
            self.assertIsNone(plan(q, classify_intent(q)))

    def test_direction_and_identity(self):
        args = PAIR, ("BZA", "HYB")
        row = ("17225", "BZA", 1, "12:00", "HYB", 3, "16:00", 1)
        self.assertEqual(validate_rows(args, [row])[0]["origin"], "BZA")
        self.assertFalse(validate_rows((PAIR, ("HYB", "BZA")), [row]))
        self.assertFalse(validate_rows(args, [row[:2] + (4,) + row[3:]]))
        self.assertFalse(validate_rows((SCHEDULE, ("17225",)), [
            ("17225", "BZA", 1, None, None, 1), ("17226", "HYB", 2, None, None, 1)]))

    def test_live_and_semantic_evidence(self):
        self.assertFalse(valid_live({"success": True, "train_no": "17226"}, "train_no", "17225"))
        self.assertFalse(valid_live({"success": False, "pnr": "123"}, "pnr", "123"))
        good = SimpleNamespace(page_content="schedule", metadata={"train_no": "17225"})
        wrong = SimpleNamespace(page_content="schedule", metadata={"train_no": "17226"})
        empty = SimpleNamespace(page_content=" ", metadata={})
        self.assertEqual(valid_docs([good, wrong, empty], "17225"), [good])

    def test_import_preserves_variants(self):
        data = io.StringIO()
        writer = csv.writer(data)
        writer.writerow(["train_number", "stops"])
        for _ in range(2):
            writer.writerow(["07201", json.dumps([{"station_code":"BZA", "arrival":"First"},
                                                  {"station_code":"HYB", "arrival":"12:05"}])])
        data.seek(0)
        self.assertEqual([r[:3] for r in records(data)], [
            ("07201", 1, 1), ("07201", 1, 2), ("07201", 2, 1), ("07201", 2, 2)])

    @patch.dict(os.environ, {"RAILWAY_DATABASE_URL":"postgresql://test"})
    def test_binding_and_database_failure(self):
        import psycopg
        q = "Trains from BZA to HYB"
        with patch("psycopg.connect") as connect:
            db = connect.return_value.__enter__.return_value
            db.execute.return_value.fetchall.return_value = []
            rows, warning = lookup(q, classify_intent(q))
            db.execute.assert_called_with(PAIR, ("BZA", "HYB"))
            self.assertTrue(warning)
            connect.side_effect = psycopg.OperationalError("private details")
            rows, warning = lookup(q, classify_intent(q))
            self.assertFalse(rows)
            self.assertNotIn("private details", warning)


class SmartEndpointTests(unittest.IsolatedAsyncioTestCase):
    async def ask(self, question, rows, docs=(), live=None):
        from app import main
        from starlette.requests import Request
        import sys

        provider = MagicMock()
        provider.get_active_key.return_value = ("test", 0)
        provider.is_exhausted.return_value = (False, 0)
        rag = MagicMock()
        rag.get_sources.side_effect = lambda items: [{"type":"rule"} for _ in items]
        rag.smart_format_docs.return_value = "verified rule"
        retriever = MagicMock()
        retriever.retrieve.return_value = docs
        prompts = MagicMock()
        contexts = []

        async def stream(inputs):
            contexts.append(inputs["context"])
            yield "test answer"

        prompts.ChatPromptTemplate.from_messages.return_value.__or__.return_value.astream = stream
        ntes = MagicMock()
        ntes.get_train_running_status.return_value = live
        ntes.format_live_status_for_llm.return_value = "verified live status"
        fake = {"app.key_manager": provider, "app.rag":rag, "app.ntes_client":ntes,
                "app.pnr_client":MagicMock(), "app.analytics":MagicMock(),
                "app.mongodb":MagicMock(), "langchain_core.prompts":prompts}
        with patch.dict(sys.modules, fake), patch("app.timetable.lookup", return_value=(rows, "")), \
             patch.object(main, "rag_chain", SimpleNamespace(retriever=retriever)), \
             patch.object(main, "_session_history", {}), patch.object(main, "_session_last_train", {}), \
             patch.object(main, "_response_cache", {}), patch.object(main, "_rate_limiter", defaultdict(list)):
            response = await main.ask_question_smart(main.QuestionRequest(question=question),
                                                     Request({"type":"http"}))
            events = [json.loads(msg[6:]) async for msg in response.body_iterator]
        self.assertEqual(events[-1]["type"], "done", events)
        return events[0]["evidence_types"], contexts, retriever.retrieve.called

    async def test_sql_bypasses_vector_search(self):
        kinds, ctx, called = await self.ask("Schedule of 17225", [{"train_no":"17225","variant":1}])
        self.assertEqual(kinds, ["postgresql"])
        self.assertIn("17225", ctx[0])
        self.assertFalse(called)

    async def test_semantic(self):
        kinds, ctx, called = await self.ask("Cancellation rules for sleeper class", [],
                                           [SimpleNamespace(page_content="rule", metadata={})])
        self.assertEqual(kinds, ["chromadb"])
        self.assertIn("verified rule", ctx[0])
        self.assertTrue(called)

    async def test_live(self):
        kinds, ctx, called = await self.ask("Where is 17225 now?", [],
                                           live={"success":True,"train_no":"17225"})
        self.assertEqual(kinds, ["live"])
        self.assertIn("verified live status", ctx[0])
        self.assertFalse(called)

    async def test_no_evidence_skips_generation(self):
        kinds, ctx, _ = await self.ask("Where is 17225 now?", [],
                                      live={"success":True,"train_no":"17226"})
        self.assertEqual((kinds, ctx), ([], []))
