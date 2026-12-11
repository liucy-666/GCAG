"""Hand-computed unit tests for deterministic item classification and scoring."""

from __future__ import annotations

import unittest

from offline_eval.checklist import CFF, PRESENCE, RELATION, Checklist
from offline_eval.score import (
    MISSING,
    NOT_SATISFIED,
    SATISFIED,
    UNRESOLVED,
    ItemOutcome,
    classify_item,
    resolve_scene,
    score_scene,
)
from fixtures import build_checklist_payload

P = "P0001"
PRES_BAJU = f"{P}/Baju/presence/0"
PRES_SARONG = f"{P}/Sarong/presence/0"
BAJU_COLOR = f"{P}/Baju/color/0"
BAJU_MAT = f"{P}/Baju/material/0"
SARONG_COLOR = f"{P}/Sarong/color/0"
SARONG_MAT = f"{P}/Sarong/material/0"
RELATION = f"{P}/Baju+Sarong/relation/0"
ALL_IDS = [PRES_BAJU, PRES_SARONG, BAJU_COLOR, BAJU_MAT, SARONG_COLOR, SARONG_MAT, RELATION]


def _out(item_id, status, reason=""):
    return ItemOutcome(item_id, status, reason)


def _all(status=SATISFIED):
    return {item_id: _out(item_id, status) for item_id in ALL_IDS}


class ClassifyItemTests(unittest.TestCase):
    def setUp(self):
        self.checklist = Checklist.from_payload(build_checklist_payload())

    def _item(self, item_id):
        return self.checklist.item(item_id)

    def test_presence_visible(self):
        parsed = {"instance_state": "unique", "observation": {"components": ["Baju"]}, "visibility": "high"}
        result = classify_item(self._item(PRES_BAJU), parsed)
        self.assertEqual(result.verdict, SATISFIED)
        self.assertEqual(result.reason, "presence_visible")

    def test_explicit_absent(self):
        parsed = {"instance_state": "absent", "observation": {}, "visibility": "high"}
        result = classify_item(self._item(PRES_BAJU), parsed)
        self.assertEqual(result.verdict, NOT_SATISFIED)
        self.assertEqual(result.reason, "explicit_absent")

    def test_uncertain_and_multiple_candidates_are_unresolved(self):
        for state, reason in (("uncertain", "instance_uncertain"), ("multiple_candidates", "instance_multiple_candidates")):
            result = classify_item(self._item(BAJU_COLOR), {"instance_state": state, "observation": {"colors": ["red"]}})
            self.assertEqual(result.verdict, UNRESOLVED)
            self.assertEqual(result.reason, reason)

    def test_low_visibility_is_unresolved(self):
        parsed = {"instance_state": "unique", "observation": {"colors": ["red"]}, "visibility": "low"}
        result = classify_item(self._item(BAJU_COLOR), parsed)
        self.assertEqual(result.verdict, UNRESOLVED)
        self.assertEqual(result.reason, "visibility_low")

    def test_cff_any_of_satisfied(self):
        parsed = {"instance_state": "unique", "observation": {"materials": ["silk"]}, "visibility": "high"}
        result = classify_item(self._item(BAJU_MAT), parsed)
        self.assertEqual(result.verdict, SATISFIED)
        self.assertEqual(result.reason, "variant_matched")

    def test_cff_all_of_partial_not_satisfied(self):
        parsed = {"instance_state": "unique", "observation": {"colors": ["blue"]}, "visibility": "high"}
        result = classify_item(self._item(SARONG_COLOR), parsed)
        self.assertEqual(result.verdict, NOT_SATISFIED)

    def test_cff_all_of_full_satisfied(self):
        parsed = {"instance_state": "unique", "observation": {"colors": ["blue", "white"]}, "visibility": "high"}
        result = classify_item(self._item(SARONG_COLOR), parsed)
        self.assertEqual(result.verdict, SATISFIED)

    def test_unparsed_is_unresolved(self):
        self.assertEqual(classify_item(self._item(BAJU_COLOR), None).reason, "unparsed")
        self.assertEqual(classify_item(self._item(BAJU_COLOR), {"evidence": ""}).reason, "missing_observation")


class SceneScoreTests(unittest.TestCase):
    def setUp(self):
        self.checklist = Checklist.from_payload(build_checklist_payload())
        self.scene = self.checklist.scene(P)
        self.items = self.checklist.by_id

    def _score(self, outcomes, policy="complete_case"):
        return score_scene(self.scene, self.items, outcomes, policy=policy)

    def test_all_satisfied(self):
        score = self._score(_all())
        self.assertAlmostEqual(score.cff_l, 1.0)
        self.assertAlmostEqual(score.cff_u, 1.0)
        self.assertAlmostEqual(score.srf_l, 1.0)
        self.assertAlmostEqual(score.srf_u, 1.0)
        self.assertAlmostEqual(score.complete_l, 1.0)
        self.assertAlmostEqual(score.complete_u, 1.0)
        self.assertEqual(score.n_slots, 7)
        self.assertEqual(score.n_missing, 0)
        self.assertEqual(score.n_unresolved, 0)
        self.assertAlmostEqual(score.unresolved_rate, 0.0)

    def test_one_cff_not_satisfied(self):
        outcomes = _all()
        outcomes[BAJU_COLOR] = _out(BAJU_COLOR, NOT_SATISFIED, "facets_mismatch")
        score = self._score(outcomes)
        # Baju: 1/2 = 0.5, Sarong: 1.0 -> scene mean 0.75
        self.assertAlmostEqual(score.cff_l, 0.75)
        self.assertAlmostEqual(score.cff_u, 0.75)
        self.assertAlmostEqual(score.complete_l, 0.5)
        self.assertAlmostEqual(score.srf_l, 1.0)

    def test_absent_presence_propagates_to_entity_and_relation(self):
        outcomes = _all()
        outcomes[PRES_BAJU] = _out(PRES_BAJU, NOT_SATISFIED, "explicit_absent")
        score = self._score(outcomes)
        # Baju features forced to entity_absent -> 0.0; Sarong stays 1.0.
        self.assertAlmostEqual(score.cff_l, 0.5)
        self.assertAlmostEqual(score.cff_u, 0.5)
        # SRF: baju presence 0, sarong presence 1, relation participant_absent 0.
        self.assertAlmostEqual(score.srf_l, 1.0 / 3.0)
        self.assertAlmostEqual(score.srf_u, 1.0 / 3.0)
        self.assertAlmostEqual(score.complete_l, 0.5)
        self.assertEqual(score.n_unresolved, 0)

    def test_unresolved_cff_gives_band(self):
        outcomes = _all()
        outcomes[SARONG_COLOR] = _out(SARONG_COLOR, UNRESOLVED, "insufficient_observation")
        score = self._score(outcomes)
        # Sarong: L = 1/2, U = 2/2; scene L = (1.0 + 0.5)/2, U = 1.0.
        self.assertAlmostEqual(score.cff_l, 0.75)
        self.assertAlmostEqual(score.cff_u, 1.0)
        self.assertAlmostEqual(score.complete_l, 0.5)
        self.assertAlmostEqual(score.complete_u, 1.0)
        self.assertEqual(score.n_unresolved, 1)
        self.assertAlmostEqual(score.unresolved_rate, 1.0 / 7.0)

    def test_unresolved_presence_propagates_to_cff(self):
        outcomes = _all()
        outcomes[PRES_SARONG] = _out(PRES_SARONG, UNRESOLVED, "instance_uncertain")
        score = self._score(outcomes)
        # Sarong CFFs become dependency_unresolved: L=0, U=1 per feature -> 0/1.
        sarong = [e for e in score.entities if e.entity_id == "Sarong"][0]
        self.assertEqual(sarong.cff_l, 0.0)
        self.assertEqual(sarong.cff_u, 1.0)
        self.assertAlmostEqual(score.cff_l, 0.5)
        self.assertAlmostEqual(score.cff_u, 1.0)
        # SRF: sarong presence unresolved -> 0/1; relation participant_unresolved -> 0/1.
        self.assertAlmostEqual(score.srf_l, 1.0 / 3.0)
        self.assertAlmostEqual(score.srf_u, 1.0)

    def test_missing_relation_complete_case(self):
        outcomes = _all()
        outcomes[RELATION] = _out(RELATION, MISSING, "judge_missing")
        score = self._score(outcomes)
        self.assertEqual(score.n_missing, 1)
        self.assertEqual(score.n_executed, 6)
        self.assertAlmostEqual(score.cff_l, 1.0)
        self.assertAlmostEqual(score.srf_l, 1.0)  # relation excluded from denominator
        self.assertAlmostEqual(score.complete_l, 1.0)
        self.assertEqual(score.missing_by_kind, {"relation": 1})

    def test_missing_relation_all_scene(self):
        outcomes = _all()
        outcomes[RELATION] = _out(RELATION, MISSING, "judge_missing")
        score = self._score(outcomes, policy="all_scene")
        self.assertEqual(score.n_missing, 1)
        self.assertAlmostEqual(score.srf_l, 2.0 / 3.0)  # missing counted as 0 in L
        self.assertAlmostEqual(score.srf_u, 1.0)

    def test_relation_participant_absent(self):
        outcomes = _all()
        outcomes[PRES_BAJU] = _out(PRES_BAJU, NOT_SATISFIED, "explicit_absent")
        effective = resolve_scene(self.scene, self.items, outcomes)
        self.assertEqual(effective[RELATION].status, NOT_SATISFIED)
        self.assertEqual(effective[RELATION].reason, "participant_absent")
        self.assertEqual(effective[BAJU_COLOR].reason, "entity_absent")

    def test_skipped_slots_stay_in_denominator(self):
        outcomes = _all()
        outcomes[BAJU_MAT] = _out(BAJU_MAT, NOT_SATISFIED, "entity_absent")
        outcomes[BAJU_MAT] = ItemOutcome(BAJU_MAT, NOT_SATISFIED, "entity_absent", skipped=True)
        score = self._score(outcomes)
        self.assertEqual(score.n_skipped, 1)
        self.assertEqual(score.n_slots, 7)


if __name__ == "__main__":
    unittest.main()
