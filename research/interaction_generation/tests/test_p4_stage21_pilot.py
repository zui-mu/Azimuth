from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import unittest
from unittest.mock import patch

from interaction_generation import p4_stage2_pilot as stage2
from interaction_generation import p4_stage21_pilot as pilot


def path(arm, physical, complete, *, stamp='end', down=2, worse=0, support=None):
    protected = {'B0': 'P', 'J': 'PJ'}[arm]
    result = dict(physical=physical, intent=complete, complete=complete, selected_step=1, terminal_step=1,
                  reason='direct_pass' if complete else 'intent_incomplete' if physical else 'failed')
    start = dict(pose_sha256='start', physical=False, intent={}, metrics={}, exact_s=.1, score_s=.1)
    end = dict(pose_sha256=stamp, physical=physical, intent={'intent': complete},
               metrics={'checks': {'support': 'pass'}, 'blocking_self': 0}, exact_s=.1, score_s=.1)
    if support is None:
        support = dict(trial_steps=6, support_checks=3, support_rejected=1)
    return dict(arms={arm: result, protected: result.copy()}, steps=[start, end], ledger=support,
                decreasing_steps=down, decreasing_but_worse=worse, accepted_steps=1,
                support=stage2.support_stats(support) if arm == 'J' else None, search_s=.3, exact_s=.2,
                scorer_s=.2, objective_audit_s=.1, wall_s=.9)


def rows_for_gate():
    ids = [*stage2.CHAIRS, *(case[0] for case in stage2.PROBES)]
    original = {'squat_neutral', 'squat_shaped', 'task4_table_structured-022'}
    new = original | {'sit_shaped'}
    rows = []
    for index, key in enumerate(ids):
        chair = index < 2
        row = dict(id=key, family='chair_witness' if chair else 'probe',
                   baseline=path('B0', key in original, key == 'task4_table_structured-022', worse=1),
                   joint=path('J', chair or key in new, chair or key == 'sit_shaped'))
        if chair:
            row['joint']['steps'][0].update(physical=True, metrics=row['joint']['steps'][-1]['metrics'])
        row['archived_joint'] = path('J', chair or key in original, index == 0)
        rows.append(row)
    return rows


class Stage21Tests(unittest.TestCase):
    def test_input_identity_allows_joint_changes_and_identical_model_at_another_path(self):
        old = dict(engine_sha256={'p4_joint_search.py': 'old', 'geometry.py': 'frozen'},
                   model='old.npz', model_sha256='same', command='old', cases=[{'q': [[0]], 't': [0]}])
        new = deepcopy(old)
        new['model'] = Path('local.npz')
        new['engine_sha256']['p4_joint_search.py'] = 'new'
        del new['command']
        pilot.verify_input_lock(old, new)
        for changed in ('geometry', 'scorer', 'iterations_each', 'cases'):
            with self.subTest(changed=changed):
                drifted = deepcopy(new)
                if changed == 'geometry':
                    drifted['engine_sha256']['geometry.py'] = 'changed'
                elif changed == 'cases':
                    drifted['cases'][0]['t'][0] = 1
                else:
                    drifted[changed] = 'changed'
                with self.assertRaises(ValueError):
                    pilot.verify_input_lock(old, drifted)

    def test_archive_rejects_changed_receipt_even_when_json_remains_valid(self):
        original = b'{"id":"fixture"}'
        digest = sha256(f'fixture:{sha256(original).hexdigest()}\n'.encode()).hexdigest()
        with patch.object(Path, 'read_bytes', return_value=original):
            self.assertEqual(pilot.archived_receipts(Path('archive'), ['fixture'], digest)['fixture']['id'], 'fixture')
        with patch.object(Path, 'read_bytes', return_value=b'{"id":"changed"}'), \
             self.assertRaisesRegex(ValueError, 'archived case receipts'):
            pilot.archived_receipts(Path('archive'), ['fixture'], digest)

    def test_fresh_b0_requires_same_trace_and_decisions_but_allows_timing_drift(self):
        frozen = path('B0', True, True)
        replay = deepcopy(frozen)
        replay['steps'][1]['exact_s'] += .5
        replay['wall_s'] += .5
        self.assertTrue(pilot.same_baseline(frozen, replay))
        replay['steps'][1]['pose_sha256'] = 'other terminal'
        self.assertFalse(pilot.same_baseline(frozen, replay))
        replay = deepcopy(frozen)
        replay['arms']['B0']['complete'] = False
        self.assertFalse(pilot.same_baseline(frozen, replay))

    def test_mismatched_fresh_b0_stops_before_joint_and_writes_failure_receipt(self):
        row = rows_for_gate()[0]
        case = type('Case', (), {'id': row['id'], 'family': row['family']})()
        receipts = {case.id: row}
        drifted = deepcopy(row['baseline'])
        drifted['steps'][-1]['pose_sha256'] = 'different'
        output = Path('new-audit')
        with patch.object(stage2, 'run_path', return_value=drifted) as run_path, \
             patch.object(stage2, '_write') as write, patch.object(Path, 'mkdir'), \
             patch.object(Path, 'write_text'), patch('builtins.print'):
            status = pilot.replay([case], object(), {}, receipts, output, 0., official=True, render=False)
        self.assertEqual(status, 1)
        self.assertEqual(run_path.call_count, 1)
        self.assertFalse(run_path.call_args.args[2])
        reports = {call.args[0].name: call.args[1] for call in write.call_args_list}
        self.assertIn('fresh B0 differs', reports['summary.json']['interrupted'])
        self.assertIn(f'{case.id}.partial.json', reports)

    def test_recovery_requires_original_pass_set_and_chairs_without_rollback(self):
        rows = rows_for_gate()
        preset = dict(before_feasible=True, trial_feasible=False, rejected=True)
        split = dict(triggered=False, state='not_applicable')
        good = pilot.summarize_replay(rows, preset, 60., split, official=True)
        self.assertEqual(good['recommendation'], 'GO_PENDING_REGRESSIONS')
        self.assertEqual(good['recovered'], ['sit_shaped'])
        self.assertEqual(good['lost'], [])
        self.assertEqual(good['probe_outcomes']['joint']['PJ']['complete'], 1)
        rows[1]['joint']['arms']['J'].update(intent=False, complete=False)
        rows[5]['joint']['arms']['J']['physical'] = False
        bad = pilot.summarize_replay(rows, preset, 60., split, official=True)
        self.assertEqual(bad['recommendation'], 'NO_GO')
        self.assertEqual(bad['lost'], ['squat_shaped'])
        self.assertFalse(bad['pilot_gates']['chairs_direct'])
        self.assertFalse(bad['pilot_gates']['recovery'])

    def test_focus_never_reports_official_counts_and_partial_full_run_is_no_go(self):
        rows = rows_for_gate()[:1]
        split = dict(triggered=False, state='not_applicable')
        focused = pilot.summarize_replay(rows, None, 2., split, official=False)
        self.assertEqual(focused['recommendation'], 'FOCUSED_DIAGNOSTIC')
        for key in ('pilot_gates', 'arm_outcomes', 'probe_outcomes', 'stage3_forecast'):
            self.assertNotIn(key, focused)
        partial = pilot.summarize_replay(rows, None, 2., split, official=True)
        self.assertEqual(partial['recommendation'], 'NO_GO')
        self.assertIsNone(partial['stage3_forecast'])

    def test_unsupported_stability_claim_and_time_overrun_block_go(self):
        rows = rows_for_gate()
        split = dict(triggered=False, state='not_applicable')
        preset = dict(before_feasible=True, trial_feasible=False, rejected=False)
        result = pilot.summarize_replay(rows, preset, 901., split, official=True)
        self.assertFalse(result['pilot_gates']['support'])
        self.assertFalse(result['pilot_gates']['runtime'])
        self.assertEqual(result['recommendation'], 'NO_GO')

    def test_split_runs_only_for_actions_with_support_blockers(self):
        rows = rows_for_gate()
        for index in (1, 4, 5):
            rows[index]['joint']['ledger'].update(support_checks=6, support_rejected=3)
        selected = pilot.support_split_cases(rows)
        self.assertEqual([entry['id'] for entry in selected], [rows[1]['id'], rows[4]['id']])
        self.assertEqual(selected[0]['family'], 'chair_witness')
        self.assertEqual(selected[1]['family'], 'probe')

    def test_check_inputs_cannot_reserve_output_or_run_search(self):
        cases = [type('Case', (), {'id': key}) for key in stage2.CHAIRS]
        with patch.object(pilot, 'preflight', return_value=(cases, object(), {}, {})), \
             patch.object(pilot, 'configure_threads'), patch.object(pilot, 'replay') as replay, \
             patch('builtins.print'):
            status = pilot.main(['--check-inputs', '--case', stage2.CHAIRS[0]])
        self.assertEqual(status, 0)
        replay.assert_not_called()


if __name__ == '__main__':
    unittest.main()
