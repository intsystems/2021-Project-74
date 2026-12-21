import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from experiment import (BanditLoopExperiment, Model, get_epsilon_greedy_model,
                        get_random_model, get_ts_model, init_random_state)
from main import create_model


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        init_random_state(42)

    def test_seed_controls_both_generators(self):
        sample = random.random(), np.random.random()
        init_random_state(42)
        self.assertEqual(sample, (random.random(), np.random.random()))

    def test_all_requested_models_keep_their_own_config(self):
        configs = dict(ts_model=dict(M=5, l=2), optimal_model=dict(M=7, l=1),
                       random_model=dict(M=4, l=2),
                       epsilon_greedy_model=dict(M=8, l=4, epsilon=.1))
        models = {name: factory() for factory, name in create_model(configs)}
        self.assertEqual(list(configs), list(models))
        for name, model in models.items():
            self.assertEqual((model.M, model.l), (configs[name]['M'], configs[name]['l']))
        with self.assertRaises(ValueError):
            list(create_model({'typo': {}}))

    def test_greedy_learns_ctr_from_feedback(self):
        policy = get_epsilon_greedy_model(3, 1, 0)
        policy.update(np.arange(3), np.array([1, 0, 0]))
        self.assertEqual(policy.predict()[1].tolist(), [0])
        policy.update([0], np.array([0]))
        policy.update([0], np.array([0]))
        policy.update([1], np.array([1]))
        self.assertEqual(policy.predict()[1].tolist(), [1])

    def test_unseen_items_and_distinct_slates(self):
        greedy = get_epsilon_greedy_model(6, 3, 0)
        _, first = greedy.predict()
        greedy.update(first, np.ones(3, dtype=int))
        self.assertFalse(set(first) & set(greedy.predict()[1]))
        for eps in (0, .1, .5, 1):
            policy = get_epsilon_greedy_model(10, 4, eps)
            for _ in range(100):
                _, slate = policy.predict()
                self.assertEqual(len(set(slate)), 4)
                policy.update(slate, np.random.binomial(1, .5, size=4))

    def test_actual_initial_state_and_single_item(self):
        x0 = np.array([.25])
        exp = BanditLoopExperiment(lambda: get_ts_model(1, 1), 'ts')
        exp.prepare(0, 0, 1, .7, init_interest=lambda: x0)
        exp.run_experiment(8)
        out = exp.get_as_np()
        np.testing.assert_array_equal(x0, [.25])
        self.assertEqual(out.response.shape, (8, 1))
        self.assertGreater(exp.loop_amp[0], 0)
        np.testing.assert_allclose(exp.loop_amp, ((out.interest-x0)**2).sum(axis=1))
        self.assertEqual(out.TS_params[-1].sum(), 10)

    def test_reversal_depends_on_prior_repetitions(self):
        win = np.array([1, 3, 0, 0])
        loss = np.array([0, 0, 1, 3])
        click = np.array([0, 0, 1, 1])
        step = np.random.uniform(0, .01, 4)
        init_random_state(42)
        result = Model.get_interest_update(4, 4, np.arange(4), click, win, loss, .5)
        np.testing.assert_allclose(result, step * [-1, -2, 1, 2])

    def test_noise_and_initial_state_bounds(self):
        exp = BanditLoopExperiment(lambda: get_random_model(2, 1), 'random')
        for w, p, b in ((-1, 1, 0), (0, 1.1, 0), (0, 1, -1)):
            with self.assertRaises(ValueError):
                exp.prepare(w, 0, p, b)
        with self.assertRaises(ValueError):
            exp.prepare(0, 0, 1, 0, init_interest=lambda: [0])

    def test_cli_saves_all_trials_and_responses(self):
        params = dict(w=0, Q=0, p=1, b=.5, T=8)
        models = dict(ts_model=dict(M=4, l=2), epsilon_greedy_model=dict(M=4, l=2, epsilon=.1))
        with tempfile.TemporaryDirectory() as output:
            subprocess.run([sys.executable, 'src/main.py', 'bandit-loop', '--params',
                            json.dumps(params), '--model_params', json.dumps(models),
                            '--run_times', '2', '--folder', output], check=True)
            for name in models:
                path = Path(output) / (name + '-state.parquet')
                result = pd.read_parquet(path)
                self.assertEqual(len(result), 16)
                self.assertTrue(result['response'].map(len).eq(2).all())
                self.assertTrue(result['recommendations'].map(lambda a: len(set(a)) == 2).all())
                self.assertEqual(len(result.query('round == 0').loop_amp.unique()), 2)
                for trial in (0, 1):
                    init_random_state(42 + trial)
                    x0 = Model.interest_init(4)
                    frames = result[result.trial == trial]
                    np.testing.assert_allclose(frames.loop_amp, ((np.stack(frames.interest)-x0)**2).sum(axis=1))
