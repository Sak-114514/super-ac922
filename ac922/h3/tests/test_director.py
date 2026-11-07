import unittest

from service.director import DirectorPlanError, PLAN_SCHEMA, compile_plan, plan_once


REFS = [
    {"order": i, "asset_id": f"asset_{i:032x}", "role": role}
    for i, role in enumerate(("brand", "stage", "cat", "dog"))
]


def reference_plan():
    subjects = [
        {"id": "brand", "asset_orders": [0], "description": "the red emblem and wordmark", "retention": "fully_preserved", "preserve": ["emblem geometry", "letterforms"]},
        {"id": "stage", "asset_orders": [1], "description": "a new black mirrored stage", "retention": "weak_reference", "preserve": ["black mirror material"]},
        {"id": "cat", "asset_orders": [2], "description": "a white brown cat", "retention": "fully_preserved", "preserve": ["face", "coat"]},
        {"id": "dog", "asset_orders": [3], "description": "an orange dog", "retention": "fully_preserved", "preserve": ["face", "coat"]},
    ]
    refs = [
        {"asset_order": i, "asset_id": item["asset_id"], "role": item["role"],
         "use": "identity source" if i != 1 else "material mood only",
         "description": subject["description"], "retention": subject["retention"]}
        for i, (item, subject) in enumerate(zip(REFS, subjects))
    ]
    return {"schema": PLAN_SCHEMA, "summary": "A polished museum display.",
            "references": refs, "subjects": subjects,
            "shots": [{"start_frame": 0, "end_frame": 124, "description": "The complete display holds in one shot.",
                       "subject_ids": ["brand", "stage", "cat", "dog"], "text_ids": ["slogan"],
                       "beats": [{"start_frame": 70, "end_frame": 84, "action": "The cat turns toward the dog."}]}],
            "text_elements": [{"id": "slogan", "text": "石头，让生活更简单", "placement": "across the lower stage", "start_frame": 0, "end_frame": 124}],
            "locked_text": [{"id": "slogan", "text": "石头，让生活更简单"}],
            "dialogue": [], "soundscape": "A quiet room tone and one soft chime.", "music": "N/A"}


class DirectorCompileTests(unittest.TestCase):
    def test_ref2va_uses_ordered_picture_labels_and_six_sections(self):
        prompt = compile_plan(reference_plan(), mode="reference-video", frames=124, fps=24,
                             references=REFS, locked_text=[{"id": "slogan", "text": "石头，让生活更简单"}])
        fields = ["subject_definitions:", "summary:", "retention_analysis:", "detailed_description:",
                  "overall_soundscape:", "non_diegetic_music:"]
        self.assertEqual([prompt.index(field) for field in fields], sorted(prompt.index(field) for field in fields))
        self.assertEqual(prompt.count('"石头，让生活更简单"'), 3)
        self.assertIn("<Picture 3>", prompt)
        self.assertIn("[Shot 1]", prompt)

    def test_short_text_prompt_compiles_to_native_three_fields(self):
        plan = {"schema": PLAN_SCHEMA, "summary": "A tiny astronaut walks on a paper moon.",
                "references": [], "subjects": [],
                "shots": [{"start_frame": 0, "end_frame": 124, "description": "A tiny astronaut moves slowly.", "subject_ids": [],
                           "beats": [{"start_frame": 24, "end_frame": 48, "action": "The astronaut raises a hand."}]}],
                "text_elements": [], "locked_text": [], "dialogue": [], "soundscape": "Soft wind.", "music": "N/A"}
        prompt = compile_plan(plan, mode="text-video", frames=124, fps=24, references=[], locked_text=[])
        self.assertTrue(prompt.startswith("integrated_multimodal_description:"))
        self.assertEqual(sum(prompt.count(name + ":") for name in ("subject_definitions", "summary", "retention_analysis")), 0)
        self.assertEqual(prompt.count("overall_soundscape:"), 1)
        self.assertIn("The astronaut raises a hand.", prompt)
        self.assertIn(plan["summary"], prompt)

    def test_locked_literal_rejects_rewrite_and_unrequested_text(self):
        plan = reference_plan()
        plan["text_elements"][0]["text"] = "石头，让家更干净"
        plan["locked_text"][0]["text"] = "石头，让家更干净"
        with self.assertRaises(DirectorPlanError):
            compile_plan(plan, mode="reference-video", frames=124, fps=24,
                         references=REFS, locked_text=[{"id": "slogan", "text": "石头，让生活更简单"}])

    def test_reference_order_and_identity_are_mandatory(self):
        plan = reference_plan()
        plan["references"][0]["asset_id"] = REFS[1]["asset_id"]
        with self.assertRaisesRegex(DirectorPlanError, "asset_id"):
            compile_plan(plan, mode="reference-video", frames=124, fps=24, references=REFS)

    def test_frame_gaps_and_unknown_reference_tags_fail(self):
        plan = reference_plan()
        plan["shots"][0]["end_frame"] = 123
        with self.assertRaisesRegex(DirectorPlanError, "end"):
            compile_plan(plan, mode="reference-video", frames=124, fps=24, references=REFS)
        plan = reference_plan()
        plan["shots"][0]["description"] = "Draw <Picture 9> in the scene."
        with self.assertRaisesRegex(DirectorPlanError, "reference label"):
            compile_plan(plan, mode="reference-video", frames=124, fps=24, references=REFS)

    def test_dialogue_stays_timed_and_inside_h3_d_tags(self):
        plan = reference_plan()
        plan["dialogue"] = [{"subject_id": "dog", "start_frame": 50, "end_frame": 80,
                              "language": "English", "line": "Hello there.", "delivery": "calmly"}]
        out = compile_plan(plan, mode="reference-video", frames=124, fps=24, references=REFS)
        self.assertIn("<Subject 4> (S1) calmly says <d>[English] Hello there.</d>", out)

    def test_plan_once_calls_provider_once_and_compiles_the_response(self):
        calls = []
        def provider(brief, context):
            calls.append((brief, context["response_schema"]))
            return reference_plan()
        context = {"mode": "reference-video", "frames": 124, "fps": 24, "references": REFS,
                   "locked_text": [{"id": "slogan", "text": "石头，让生活更简单"}]}
        result = plan_once(provider, "Show our four references in a refined display.", context)
        self.assertEqual(len(calls), 1)
        self.assertEqual(result["director_calls"], 1)
        self.assertIn("retention_analysis:", result["prompt"])


if __name__ == "__main__":
    unittest.main()
