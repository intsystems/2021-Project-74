import argparse
import json
import os

from functools import partial

from experiment import (BanditLoopExperiment, get_epsilon_greedy_model,
                        get_optimal_model, get_random_model, get_ts_model,
                        init_random_state)
from results import MultipleResults

from joblib.parallel import Parallel, delayed

parser = None
folder = None
run_times = None
random_seed = None


def create_model(model_params):
    factories = {
        "ts_model": get_ts_model,
        "random_model": get_random_model,
        "optimal_model": get_optimal_model,
        "epsilon_greedy_model": get_epsilon_greedy_model,
    }
    if not model_params or not model_params.keys() <= factories.keys():
        raise ValueError(f"Expected one or more of {list(factories)}")
    for name, config in model_params.items():
        yield partial(factories[name], **config), name


def bandit_loop(model_params, params):
    print(f"Running bandit-loop experiment")
    for model, model_name in create_model(model_params):
        ble_results = MultipleResults(model_name, **BanditLoopExperiment.default_state)

        def process_trial(trial):
            init_random_state(random_seed + trial)
            ble_local = MultipleResults(model_name, **BanditLoopExperiment.default_state)
            ble = BanditLoopExperiment(model, model_name)

            prepare_params = {k: params[k] for k in params.keys() & {'w', 'Q', 'p', 'b'}}
            ble.prepare(**prepare_params)

            loop_params = {k: params[k] for k in params.keys() & {'T'}}
            ble.run_experiment(**loop_params)

            ble_local.add_state(trial=trial, **vars(ble))

            return ble_local

        results = Parallel(n_jobs=min(run_times, os.cpu_count() or 1), verbose=10)(
            delayed(process_trial)(trial) for trial in range(run_times)
        )
        for ble_result in results:
            ble_results.add_results(**ble_result.get_state)

        target_folder = f"{folder}"
        os.makedirs(target_folder, exist_ok=True)
        figures = BanditLoopExperiment.default_figures.copy()
        if model_name != "ts_model":
            figures.pop("Estimated success probas")
        ble_results.plot_multiple_results(target_folder, **figures)
        ble_results.save_state(f"{target_folder}")


def init_random(random_seed):
    return init_random_state(random_seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", type=str, help="Kind of experiment: bandit-loop")
    parser.add_argument("--params", required=True, type=str, help="A json string with experiment parameters")
    parser.add_argument("--model_params", required=True, type=str, help="A json string with model name and parameters")
    parser.add_argument("--folder", type=str, help="Save results to this folder", default="./results")
    parser.add_argument("--random_seed", type=int, help="Use the provided value to init the random state", default=42)
    parser.add_argument("--run_times", type=int, help="How many time to repeat the trial", default=1)
    args = parser.parse_args()
    model_str = args.model_params
    params_str = args.params
    kind = args.kind

    folder = args.folder
    random_seed = args.random_seed
    run_times = args.run_times
    os.makedirs(folder, exist_ok=True)

    model_dict = json.loads(model_str)
    params_dict = json.loads(params_str)

    if run_times < 1 or params_dict.get("T", 0) < 1:
        parser.error("run_times and T must be positive")

    if kind == "bandit-loop":
        bandit_loop(model_dict, params_dict)
    else:
        parser.error("Unknown experiment kind: " + kind)
