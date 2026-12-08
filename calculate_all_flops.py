import torch
from model_factory import MultiTaskModelFactory, TASK_CONFIGURATIONS

def get_native_stats():
    models_to_test = [
        'repsegnet', 
        'convnextv2', 
        'edgenext', 
        'resnet50', 
        'densenet121', 
        'efficientnet-b4'
    ]

    print(f"\n{'Model Architecture':<20} | {'Total Parameters (M)':<22}")
    print("-" * 47)

    for model_name in models_to_test:
        try:
            # Initialize model using MultiTaskModelFactory with your actual task configs
            model = MultiTaskModelFactory(
                encoder_name=model_name,
                encoder_weights=None,  # Set to None for quick parameter counting (avoids download waits)
                task_configs=TASK_CONFIGURATIONS
            )
            model.eval()
            
            # Calculate parameters natively using PyTorch
            total_params = sum(p.numel() for p in model.parameters()) / 1e6

            print(f"{model_name:<20} | {total_params:>18.2f}M")

        except Exception as e:
            print(f"{model_name:<20} | Error: {e}")

if __name__ == '__main__':
    get_native_stats()