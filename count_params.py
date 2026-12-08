import torch
from model_factory import MultiTaskModelFactory, TASK_CONFIGURATIONS


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    return total / 1e6, trainable / 1e6, frozen / 1e6


def get_train_and_eval_params():
    models_to_test = [
        "repsegnet",
        "convnextv2",
        "edgenext",
        "resnet50",
        "densenet121",
        "efficientnet-b4",
    ]

    print(
        f"\n{'Model':<16} | {'Mode':<5} | {'Total (M)':<10} | {'Trainable (M)':<13} | {'Frozen (M)':<10}"
    )
    print("-" * 68)

    for model_name in models_to_test:
        try:
            model = MultiTaskModelFactory(
                encoder_name=model_name,
                encoder_weights=None,
                task_configs=TASK_CONFIGURATIONS,
            )

            model.train()
            tr_tot, tr_able, tr_frz = count_params(model)
            print(
                f"{model_name:<16} | {'train':<5} | {tr_tot:>8.2f}M | {tr_able:>11.2f}M | {tr_frz:>8.2f}M"
            )

            model.eval()
            ev_tot, ev_able, ev_frz = count_params(model)
            print(
                f"{model_name:<16} | {'eval':<5} | {ev_tot:>8.2f}M | {ev_able:>11.2f}M | {ev_frz:>8.2f}M"
            )

        except Exception as e:
            print(f"{model_name:<16} | Error: {e}")


if __name__ == "__main__":
    get_train_and_eval_params()