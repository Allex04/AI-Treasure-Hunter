
from training import Training
import random
import numpy as np
import csv


class Experiments:

    def __init__(self):
        self.results = []

    # 1. Run one experiment
    def run_experiment(
        self,
        config_name,
        map_id,
        n_episodes,
        learning_rate,
        discount_factor,
        exploration_rate,
        trap_penalty,
        seed
    ):

        random.seed(seed)
        np.random.seed(seed)

        training = Training(
            map_id=map_id,
            n_episodes=n_episodes,
            learning_rate=learning_rate,
            discount_factor=discount_factor,
            exploration_rate=exploration_rate,
            trap_penalty=trap_penalty
        )

        training.train()

        # Training statistics
        small_count = training.episode_treasures.count("small")
        big_count = training.episode_treasures.count("big")
        none_count = training.episode_treasures.count("none")

        last_100 = training.episode_treasures[-100:]

        last_100_small = last_100.count("small")
        last_100_big = last_100.count("big")
        last_100_none = last_100.count("none")

        # Evaluation
        path, total_reward, steps, treasure = training.evaluate()

        result = {
            "config_name": config_name,
            "map_id": map_id,
            "seed": seed,
            "n_episodes": n_episodes,
            "learning_rate": learning_rate,
            "discount_factor": discount_factor,
            "exploration_rate": exploration_rate,
            "trap_penalty": trap_penalty,

            "path": path,
            "total_reward": total_reward,
            "steps": steps,
            "treasure": treasure,

            "training_small": small_count,
            "training_big": big_count,
            "training_none": none_count,

            "last_100_small": last_100_small,
            "last_100_big": last_100_big,
            "last_100_none": last_100_none
        }

        self.results.append(result)

        return result

    # 2. Run multiple experiments
    def run_multiple_experiments(
        self,
        config_name,
        n_runs,
        map_id,
        n_episodes,
        learning_rate,
        discount_factor,
        exploration_rate,
        trap_penalty
    ):

        for i in range(n_runs):

            self.run_experiment(
                config_name=config_name,
                map_id=map_id,
                n_episodes=n_episodes,
                learning_rate=learning_rate,
                discount_factor=discount_factor,
                exploration_rate=exploration_rate,
                trap_penalty=trap_penalty,
                seed=i
            )

    # 3. Run different configurations
    def run_configurations(
        self,
        configurations,
        n_runs,
        map_id,
        n_episodes,
        learning_rate,
        trap_penalty
    ):

        for config in configurations:

            print("\nRunning configuration:", config["name"])

            self.run_multiple_experiments(
                config_name=config["name"],
                n_runs=n_runs,
                map_id=map_id,
                n_episodes=n_episodes,
                learning_rate=learning_rate,
                discount_factor=config["discount_factor"],
                exploration_rate=config["exploration_rate"],
                trap_penalty=trap_penalty
            )

    # 4. Calculate statistics
    def calculate_statistics(self):

        if not self.results:
            return []

        configurations = {}

        for result in self.results:

            name = result["config_name"]

            if name not in configurations:
                configurations[name] = []

            configurations[name].append(result)

        statistics = []

        for name, runs in configurations.items():

            rewards = [run["total_reward"] for run in runs]
            steps = [run["steps"] for run in runs]

            successful = sum(
                1 for run in runs
                if run["treasure"] in ["small", "big"]
            )

            big_treasures = sum(
                1 for run in runs
                if run["treasure"] == "big"
            )

            failures = sum(
                1 for run in runs
                if run["treasure"] in ["none", ""]
            )

            training_small = sum(
                run["training_small"] for run in runs
            )

            training_big = sum(
                run["training_big"] for run in runs
            )

            training_none = sum(
                run["training_none"] for run in runs
            )

            last_100_small = np.mean([
                run["last_100_small"] for run in runs
            ])

            last_100_big = np.mean([
                run["last_100_big"] for run in runs
            ])

            last_100_none = np.mean([
                run["last_100_none"] for run in runs
            ])

            stats = {
                "configuration": name,
                "runs": len(runs),

                # Evaluation
                "success_rate":
                    successful / len(runs) * 100,

                "big_treasure_rate":
                    big_treasures / len(runs) * 100,

                "failure_rate":
                    failures / len(runs) * 100,

                "mean_reward":
                    float(np.mean(rewards)),

                "reward_std":
                    float(np.std(rewards)),

                "mean_steps":
                    float(np.mean(steps)),

                "steps_std":
                    float(np.std(steps)),

                # Entire training
                "training_small": training_small,
                "training_big": training_big,
                "training_none": training_none,

                # Last 100 episodes (average per run)
                "last_100_small_avg":
                    float(last_100_small),

                "last_100_big_avg":
                    float(last_100_big),

                "last_100_none_avg":
                    float(last_100_none)
            }

            statistics.append(stats)

        return statistics

    # 5. Save results
    def save_results(self, filename="experiment_results.csv"):

        if not self.results:
            print("No results to save.")
            return

        with open(filename, "w", newline="", encoding="utf-8") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=self.results[0].keys()
            )

            writer.writeheader()
            writer.writerows(self.results)

        print("Results saved:", filename)

    # 6. Load results
    def load_results(self, filename):

        self.results = []

        with open(filename, "r", newline="", encoding="utf-8") as file:

            reader = csv.DictReader(file)

            for row in reader:

                row["map_id"] = int(row["map_id"])
                row["seed"] = int(row["seed"])
                row["n_episodes"] = int(row["n_episodes"])

                row["learning_rate"] = float(row["learning_rate"])
                row["discount_factor"] = float(row["discount_factor"])
                row["exploration_rate"] = float(row["exploration_rate"])
                row["trap_penalty"] = float(row["trap_penalty"])

                row["total_reward"] = float(row["total_reward"])
                row["steps"] = int(row["steps"])

                row["training_small"] = int(row["training_small"])
                row["training_big"] = int(row["training_big"])
                row["training_none"] = int(row["training_none"])

                row["last_100_small"] = int(row["last_100_small"])
                row["last_100_big"] = int(row["last_100_big"])
                row["last_100_none"] = int(row["last_100_none"])

                self.results.append(row)


# Default configurations
DEFAULT_CONFIGURATIONS = [
    {
        "name": "A",
        "exploration_rate": 0.1,
        "discount_factor": 0.9
    },
    {
        "name": "B",
        "exploration_rate": 0.3,
        "discount_factor": 0.9
    },
    {
        "name": "C",
        "exploration_rate": 0.5,
        "discount_factor": 0.9
    },
    {
        "name": "D",
        "exploration_rate": 0.3,
        "discount_factor": 0.99
    },
    {
        "name": "E",
        "exploration_rate": 0.5,
        "discount_factor": 0.99
    }
]


if __name__ == "__main__":

    experiments = Experiments()

    experiments.run_configurations(
        configurations=DEFAULT_CONFIGURATIONS,
        n_runs=30,
        map_id=1,
        n_episodes=2000,
        learning_rate=0.1,
        trap_penalty=-10
    )

    experiments.save_results("configuration_comparison.csv")

    statistics = experiments.calculate_statistics()

    print("\nConfiguration Statistics:")

    for config in statistics:
        print("\n", config)
