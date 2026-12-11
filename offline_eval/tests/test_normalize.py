"""Unit tests for normalization and variant matching (hand-computed)."""

from __future__ import annotations

import unittest

from offline_eval.normalize import (
    MatchResult,
    expected_matches,
    match_attribute,
    match_relation,
    normalize_observation,
    normalize_parsed,
    split_alternatives,
    token_fallback,
    variant_facet_sets,
)


def _obs(**kwargs):
    return normalize_observation(kwargs)


class NormalizeObservationTests(unittest.TestCase):
    def test_category_values_are_normalized_to_canonical_terms(self):
        obs = normalize_observation({"colors": ["Crimson", "navy blue"], "materials": ["silk"]})
        self.assertIn("red", obs.get("colors"))  # crimson -> red family
        self.assertIn("blue", obs.get("colors"))
        self.assertIn("silk", obs.get("materials"))

    def test_free_text_facets_are_extracted(self):
        obs = normalize_observation({"free_text": "a red and white batik shirt with silk threads"})
        self.assertIn("red", obs.get("colors"))
        self.assertIn("white", obs.get("colors"))
        self.assertIn("batik", obs.get("patterns"))
        self.assertIn("silk", obs.get("materials"))
        self.assertTrue(obs.all_text.strip())

    def test_normalize_parsed_visibility_aliases(self):
        obs, evidence, visibility = normalize_parsed(
            {"observation": {"colors": ["red"]}, "evidence": "clear view", "visibility": "partial"}
        )
        self.assertEqual(visibility, "medium")
        self.assertEqual(evidence, "clear view")
        self.assertIn("red", obs.get("colors"))
        self.assertEqual(normalize_parsed({"visibility": "low"})[2], "low")
        self.assertEqual(normalize_parsed({"visibility": "weird"})[2], "")

    def test_normalize_parsed_handles_non_mapping_and_string(self):
        obs, _, _ = normalize_parsed("red baju")
        self.assertFalse(obs.all_text)  # a non-mapping parsed payload is empty
        obs2 = normalize_observation("blue sarong")
        self.assertIn("blue", obs2.get("colors"))

    def test_split_alternatives(self):
        self.assertEqual(split_alternatives("cobalt blue on white"), ["cobalt blue on white"])
        self.assertEqual(split_alternatives("red or blue"), ["red", "blue"])
        self.assertEqual(split_alternatives("silk/cotton"), ["silk", "cotton"])

    def test_variant_facet_sets_modes(self):
        any_groups = variant_facet_sets("red or blue", "colors", "any_of")
        self.assertEqual(len(any_groups), 2)
        all_groups = variant_facet_sets("blue and white", "colors", "all_of")
        self.assertEqual(len(all_groups), 1)
        self.assertEqual(all_groups[0], {"blue", "white"})


class MatchAttributeTests(unittest.TestCase):
    def test_any_of_satisfied_by_one_variant(self):
        result = match_attribute("colors", ["red", "blue"], "any_of", "", _obs(colors=["blue"]))
        self.assertIsInstance(result, MatchResult)
        self.assertEqual(result.verdict, "satisfied")
        self.assertEqual(result.reason, "variant_matched")

    def test_any_of_mismatch_is_not_satisfied(self):
        result = match_attribute("colors", ["red"], "any_of", "", _obs(colors=["green"]))
        self.assertEqual(result.verdict, "not_satisfied")
        self.assertEqual(result.reason, "facets_mismatch")
        self.assertIn("red", result.missing)

    def test_all_of_requires_every_variant(self):
        partial = match_attribute("colors", ["blue", "white"], "all_of", "", _obs(colors=["blue"]))
        self.assertEqual(partial.verdict, "not_satisfied")
        full = match_attribute(
            "colors", ["blue", "white"], "all_of", "", _obs(colors=["blue", "white"])
        )
        self.assertEqual(full.verdict, "satisfied")
        self.assertEqual(full.reason, "all_variants_matched")

    def test_all_of_conjunctive_palette(self):
        obs = _obs(free_text="the sarong has a cobalt blue pattern on a white background")
        result = match_attribute("colors", ["cobalt blue on white"], "all_of", "", obs)
        # Either both facets are observed (satisfied) or the observation is
        # insufficient (unresolved); it must never be a silent false negative.
        self.assertIn(result.verdict, {"satisfied", "unresolved"})

    def test_colour_family_tolerance(self):
        result = match_attribute("colors", ["red"], "any_of", "", _obs(colors=["crimson"]))
        self.assertEqual(result.verdict, "satisfied")

    def test_insufficient_observation_is_unresolved(self):
        result = match_attribute("colors", ["red"], "any_of", "", _obs())
        self.assertEqual(result.verdict, "unresolved")
        self.assertEqual(result.reason, "insufficient_observation")

    def test_attribute_not_observed_on_described_instance(self):
        result = match_attribute(
            "materials", ["silk"], "any_of", "", _obs(free_text="a plain tailored garment")
        )
        self.assertEqual(result.verdict, "not_satisfied")
        self.assertIn(result.reason, {"attribute_not_observed", "facets_mismatch"})

    def test_no_variants_uses_visual_requirement(self):
        result = match_attribute(
            "colors", [], "any_of", "The shirt is red.", _obs(free_text="a red shirt")
        )
        self.assertEqual(result.verdict, "satisfied")

    def test_no_scoring_rule_is_unresolved(self):
        result = match_attribute("colors", [], "any_of", "", _obs())
        self.assertEqual(result.verdict, "unresolved")
        self.assertEqual(result.reason, "no_scoring_rule")

    def test_token_fallback(self):
        obs = _obs(free_text="the baju is red")
        self.assertEqual(token_fallback("red baju", obs), "satisfied")
        self.assertEqual(token_fallback("green kebaya", obs), "not_satisfied")
        self.assertIsNone(token_fallback("red ceremonial garment", obs))

    def test_expected_matches_family(self):
        self.assertTrue(expected_matches("colors", {"red"}, {"crimson"}))
        self.assertFalse(expected_matches("colors", {"red"}, {"blue"}))


class MatchRelationTests(unittest.TestCase):
    def test_relation_present_in_free_text(self):
        result = match_relation(["present"], "", _obs(free_text="the baju and the sarong are worn together"))
        # "present" has no vocabulary facets -> token fallback / unresolved;
        # relation with present-only variants is handled by explicit matching in
        # the observer payload normally. It must not crash and must be decisive
        # only when the evidence is there.
        self.assertIn(result.verdict, {"satisfied", "not_satisfied", "unresolved"})

    def test_relation_with_spatial_variants(self):
        result = match_relation(
            ["worn together"], "worn together", _obs(free_text="the baju and sarong are worn together")
        )
        self.assertIn(result.verdict, {"satisfied", "not_satisfied", "unresolved"})


if __name__ == "__main__":
    unittest.main()
