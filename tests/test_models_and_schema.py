import json
import unittest

from skydive_agy.models import ACTION_PLAN_JSON_SCHEMA, parse_assistant_step


class TestModelsAndSchema(unittest.TestCase):
    def test_schema_contains_required_top_level_fields(self) -> None:
        self.assertEqual(ACTION_PLAN_JSON_SCHEMA["type"], "object")
        self.assertIn("spoken_response", ACTION_PLAN_JSON_SCHEMA["required"])
        self.assertIn("actions", ACTION_PLAN_JSON_SCHEMA["required"])
        self.assertIn("done", ACTION_PLAN_JSON_SCHEMA["required"])

    def test_parse_valid_step_from_fenced_json(self) -> None:
        raw = """```json
        {
          "spoken_response": "Clicking Search.",
          "status_summary": "Click Search button",
          "done": false,
          "actions": [
            {"type": "click", "x": 120, "y": 240, "label": "Search"},
            {"type": "type_text", "text": "hello world"}
          ]
        }
        ```"""
        step = parse_assistant_step(raw)
        self.assertEqual(step.spoken_response, "Clicking Search.")
        self.assertFalse(step.done)
        self.assertEqual(len(step.actions), 2)
        self.assertEqual(step.actions[0].type, "click")
        self.assertEqual((step.actions[0].x, step.actions[0].y), (120, 240))
        self.assertEqual(step.actions[1].text, "hello world")

    def test_parse_rejects_missing_coordinates_for_click(self) -> None:
        payload = json.dumps(
            {
                "spoken_response": "Bad",
                "status_summary": "Bad",
                "done": True,
                "actions": [{"type": "click", "x": 10}],
            }
        )
        with self.assertRaises(ValueError):
            parse_assistant_step(payload)

    def test_parse_rejects_unknown_action_type(self) -> None:
        with self.assertRaises(ValueError):
            parse_assistant_step(
                {
                    "spoken_response": "Bad",
                    "status_summary": "Bad",
                    "done": True,
                    "actions": [{"type": "format_disk"}],
                }
            )


if __name__ == "__main__":
    unittest.main()
