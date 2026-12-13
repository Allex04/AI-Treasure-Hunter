from training import Training
from experiments import Experiments, DEFAULT_CONFIGURATIONS
from maps import MAPS


def show_menu():
    print("\n" + "=" * 50)
    print("              AI TREASURE HUNTER")
    print("             Q-Learning Simulation")
    print("=" * 50)

    print("1. Train and evaluate agent")
    print("2. Run experiments on one map")
    print("3. Run experiments on all maps")
    print("4. Load experiment results")
    print("5. Display available maps")
    print("0. Exit")


def select_map():
    print("\nAvailable maps:", list(MAPS.keys()))

    map_id = int(input("Select map: "))

    if map_id not in MAPS:
        raise ValueError("Invalid map ID.")

    return map_id


def train_agent():

    map_id = select_map()

    n_episodes = int(input("Training episodes: "))
    learning_rate = float(input("Learning rate: "))
    discount_factor = float(input("Discount factor: "))
    exploration_rate = float(input("Exploration rate: "))
    trap_penalty = float(input("Trap penalty: "))

    training = Training(
        map_id=map_id,
        n_episodes=n_episodes,
        learning_rate=learning_rate,
        discount_factor=discount_factor,
        exploration_rate=exploration_rate,
        trap_penalty=trap_penalty
    )

    training.train()

    path, reward, steps, treasure = training.evaluate()

    print("\nEvaluation Results:")
    print("Path:", path)
    print("Reward:", reward)
    print("Steps:", steps)
    print("Treasure:", treasure)

    print("\nTraining Results:")
    print("Small:", training.episode_treasures.count("small"))
    print("Big:", training.episode_treasures.count("big"))
    print("None:", training.episode_treasures.count("none"))

    training.plot_rewards()
    training.plot_learning_curve()


def print_statistics(experiments):

    statistics = experiments.calculate_statistics()

    print("\nConfiguration Statistics:")

    for config in statistics:
        print()

        for key, value in config.items():
            if isinstance(value, float):
                print(f"{key}: {value:.2f}")
            else:
                print(f"{key}: {value}")


def run_experiments(map_ids):

    n_runs = int(input("Runs per configuration: "))
    n_episodes = int(input("Episodes per run: "))
    trap_penalty = float(input("Trap penalty: "))

    for map_id in map_ids:

        print(f"\n========== MAP {map_id} ==========")

        experiments = Experiments()

        experiments.run_configurations(
            configurations=DEFAULT_CONFIGURATIONS,
            n_runs=n_runs,
            map_id=map_id,
            n_episodes=n_episodes,
            learning_rate=0.1,
            trap_penalty=trap_penalty
        )

        experiments.save_results(
            f"map_{map_id}_results.csv"
        )

        print_statistics(experiments)


def load_results():

    filename = input("CSV filename: ")

    experiments = Experiments()
    experiments.load_results(filename)

    print_statistics(experiments)


def display_maps():

    for map_id, grid in MAPS.items():

        print(f"\nMap {map_id}:")

        for row in grid:
            print(row)


def main():

    while True:

        show_menu()

        choice = input("\nSelect option: ")

        try:

            if choice == "1":
                train_agent()

            elif choice == "2":
                run_experiments([select_map()])

            elif choice == "3":
                run_experiments(list(MAPS.keys()))

            elif choice == "4":
                load_results()

            elif choice == "5":
                display_maps()

            elif choice == "0":
                print("Goodbye!")
                break

            else:
                print("Invalid option.")

        except (ValueError, FileNotFoundError) as error:
            print("Error:", error)


if __name__ == "__main__":
    main()