"""SupportDesk AI - Local tests for Pydantic validation and routing.

These tests use sample JSON and a fake LangChain model only. They make NO Gemini API calls.
Run with:  python -m unittest -v  (from the project folder)
"""

import unittest
from pydantic import ValidationError

from main import route_query
from llm import classify_query, validate_classification
from schemas import CustomerQuery
from tests.helpers import fake_llm


class TestValidation(unittest.TestCase):
    # 1. Valid JSON is converted into a CustomerQuery object
    def test_valid_json(self):
        result = validate_classification(
            '{"category": "operations", "intent": "order_tracking", "priority": "medium"}'
        )
        self.assertEqual(result.category, "operations")
        self.assertEqual(result.intent, "order_tracking")
        self.assertEqual(result.priority, "medium")

    # 2. Invalid JSON samples are rejected with a ValidationError
    def test_invalid_json(self):
        invalid_samples = {
            "unknown category": '{"category": "billing", "intent": "refund", "priority": "low"}',
            "unknown priority": '{"category": "sales", "intent": "pricing", "priority": "urgent"}',
            "missing field": '{"category": "knowledge", "intent": "return_policy"}',
            "empty intent": '{"category": "knowledge", "intent": "", "priority": "low"}',
            "wrong type": '{"category": "sales", "intent": 42, "priority": "low"}',
            "malformed JSON": '{"category": "sales", "intent": "pricing",',
            "not JSON at all": "Sure! The category is sales.",
        }
        for name, raw_json in invalid_samples.items():
            with self.subTest(name):
                with self.assertRaises(ValidationError):
                    validate_classification(raw_json)


class TestRouting(unittest.TestCase):
    # 3. Each validated category is routed to the right agent
    def test_routes(self):
        expected = {
            "knowledge": "Knowledge Agent",
            "operations": "Operations Agent",
            "sales": "Sales Agent",
            "other": "Fallback / Human Support",
        }
        for category, agent in expected.items():
            with self.subTest(category):
                classification = validate_classification(
                    f'{{"category": "{category}", "intent": "test", "priority": "low"}}'
                )
                self.assertEqual(route_query(classification), agent)


class TestStructuredOutput(unittest.TestCase):
    # 4. An empty structured-output response raises ValueError (fake LangChain model, no API call)
    def test_empty_response(self):
        with self.assertRaises(ValueError):
            classify_query(fake_llm(classification=None), "Where is my order?")

    # 5. Day 5: the structured output is validated into a CustomerQuery, and the prompt template
    #    sends the customer's text as the human message
    def test_structured_output(self):
        llm = fake_llm()
        result = classify_query(llm, "Where is my order #4521?")
        self.assertIsInstance(result, CustomerQuery)
        self.assertEqual(result.intent, "order_tracking")
        self.assertEqual(llm.classification_inputs, ["Where is my order #4521?"])
        with self.assertRaises(ValidationError):
            classify_query(fake_llm(classification={"category": "billing", "intent": "x", "priority": "low"}), "x")


if __name__ == "__main__":
    unittest.main()
