# Main entry point.
# Runs every step of the project in order.
# Usage: python run_all.py

from step1_load_data       import load_and_explore
from step2_classification  import run_classification
from step3_regression      import run_regression
from step4_clustering      import run_clustering
from step5_neural_network  import run_neural_network
from step6_evaluate        import collect_results
from step7_visualize       import run_visualization
from step8_report          import generate_report


def main():
    print("\nCI Project - running all steps\n")

    print("Step 1: loading datasets...")
    load_and_explore()

    print("Step 2: classification...")
    run_classification()

    print("Step 3: regression...")
    run_regression()

    print("Step 4: clustering...")
    run_clustering()

    print("Step 5: neural network...")
    run_neural_network()

    print("Step 6: evaluating all results...")
    collect_results()

    print("Step 7: creating charts...")
    run_visualization()

    print("Step 8: generating HTML report...")
    generate_report()

    print("\nDone. Open report/report.html in your browser.\n")


if __name__ == "__main__":
    main()
