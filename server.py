import flwr as fl
import mlflow
import os

# Set MLflow tracking URI from environment
mlflow_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
mlflow.set_tracking_uri(mlflow_uri)

class MLflowStrategy(fl.server.strategy.FedAvg):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        mlflow.set_experiment("Privacy_Preserving_FL")
        self.active_run = mlflow.start_run(run_name="federated_learning_run")

    def aggregate_evaluate(self, server_round, results, failures):
        aggregated_loss, aggregated_metrics = super().aggregate_evaluate(server_round, results, failures)
        
        if aggregated_loss is not None:
            # Log metrics to MLflow
            mlflow.log_metric("aggregated_loss", aggregated_loss, step=server_round)
            if aggregated_metrics:
                for key, value in aggregated_metrics.items():
                    mlflow.log_metric(f"aggregated_{key}", value, step=server_round)
            
            print(f"Round {server_round} aggregated loss: {aggregated_loss}")
            
        return aggregated_loss, aggregated_metrics

def weighted_average(metrics):
    # Multiply accuracy of each client by number of examples used
    accuracies = [num_examples * m["accuracy"] for num_examples, m in metrics]
    examples = [num_examples for num_examples, _ in metrics]
    return {"accuracy": sum(accuracies) / sum(examples)}

def main():
    strategy = MLflowStrategy(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=3,
        min_evaluate_clients=3,
        min_available_clients=3,
        evaluate_metrics_aggregation_fn=weighted_average,
    )

    try:
        fl.server.start_server(
            server_address="0.0.0.0:8080",
            config=fl.server.ServerConfig(num_rounds=15),
            strategy=strategy,
        )
    finally:
        # End mlflow run
        mlflow.end_run()

if __name__ == "__main__":
    main()
