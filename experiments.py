from training import Training
import random
import numpy as np
import csv
class Experiments:
    def __init__(self):
        self.results = []
    def run_experiment(self, map_id, n_episodes, learning_rate, discount_factor, exploration_rate, trap_penalty, seed):
        random.seed(seed)
        np.random.seed(seed)
        training = Training(
            map_id = map_id, 
            n_episodes = n_episodes, 
            learning_rate = learning_rate, 
            discount_factor = discount_factor, 
            exploration_rate = exploration_rate, 
            trap_penalty = trap_penalty
        )
        training.train()
        path, total_reward, steps, treasure = training.evaluate()
        result = {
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
        "treasure": treasure
        }
        self.results.append(result)
        return result

    def run_multiple_experiments(self, n_runs, map_id, n_episodes,
                             learning_rate, discount_factor,
                             exploration_rate, trap_penalty):

        for i in range(n_runs):
            self.run_experiment(
                map_id=map_id,
                n_episodes=n_episodes,
                learning_rate=learning_rate,
                discount_factor=discount_factor,
                exploration_rate=exploration_rate,
                trap_penalty=trap_penalty,
                seed=i
            )

    def calculate_success_rate(self):
        successful_runs = 0

        for result in self.results:
            if result["treasure"] in ["big", "small"]:
                successful_runs += 1

        if len(self.results) == 0:
            return 0

        return successful_runs / len(self.results) * 100

    def calculate_big_treasure_rate(self):
        big_treasure_runs = 0

        for result in self.results:
            if result["treasure"] == "big":
                big_treasure_runs += 1

        if len(self.results) == 0:
            return 0

        big_treasure_rate = big_treasure_runs / len(self.results) * 100

        return big_treasure_rate

    def calculate_failure_rate(self):
        failed_runs = 0

        for result in self.results:
            if result["treasure"] == "":
                failed_runs += 1

        if len(self.results) == 0:
            return 0

        failed_runs_rate = failed_runs / len(self.results) * 100

        return failed_runs_rate

    def calculate_mean_reward(self):
        rewards = []

        for result in self.results:
            rewards.append(result["total_reward"])

        return np.mean(rewards)

    def calculate_mean_steps(self):
        mean_steps = []

        for result in self.results:
            mean_steps.append(result["steps"])

        return np.mean(mean_steps)

    def calculate_reward_std(self):
        rewards = []

        for result in self.results:
            rewards.append(result["total_reward"])

        return np.std(rewards)

    def calculate_steps_std(self):
        steps = []

        for result in self.results:
            steps.append(result["steps"])

        return np.std(steps)

    def save_results(self, filename="experiment_results.csv"):
        if len(self.results) == 0:
            return

        with open(filename, "w", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=self.results[0].keys()
            )

            writer.writeheader()
            writer.writerows(self.results)

    def run_configurations(self, configurations, n_runs,
                       map_id, n_episodes, learning_rate,
                       trap_penalty):

        for config in configurations:

            print("\nRunning configuration:", config["name"])

            self.run_multiple_experiments(
                n_runs=n_runs,
                map_id=map_id,
                n_episodes=n_episodes,
                learning_rate=learning_rate,
                discount_factor=config["discount_factor"],
                exploration_rate=config["exploration_rate"],
                trap_penalty=trap_penalty
            )

if __name__ == "__main__":

    experiments = Experiments()

    configurations = [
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

    experiments.run_configurations(
        configurations=configurations,
        n_runs=30,
        map_id=1,
        n_episodes=2000,
        learning_rate=0.1,
        trap_penalty=-10
    )

    print("\nTotal experiments:", len(experiments.results))

    print("\nResults saved to CSV.")

    experiments.save_results("configuration_comparison.csv")