def print_results(model_name, results):
    print(f"\n{model_name} Results")
    for metric, value in results.items():
        print(f"{metric.capitalize()}: {value:.4f}")
