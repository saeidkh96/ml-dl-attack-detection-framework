"""Compare paired predictions from a single Splunk export."""

import pandas as pd
from config import OUT_PRED
from statsmodels.stats.contingency_tables import mcnemar

MODEL_A = "dl_cnn"
MODEL_B = "random_forest"


def paired_table(df: pd.DataFrame, model_a: str, model_b: str) -> list[list[int]]:
    if "sample_id" not in df:
        raise ValueError("Missing sample_id. Re-run score_all_models_for_splunk.py.")
    if model_a == model_b:
        raise ValueError("Choose two distinct models.")

    def predictions(name):
        rows = df.loc[df["model"] == name, ["sample_id", "true_label", "pred_label"]]
        if rows.empty or rows.isna().any().any():
            raise ValueError(f"Missing predictions or labels for {name}")
        if not rows["sample_id"].is_unique:
            raise ValueError(f"Duplicate sample IDs for {name}")
        return rows.set_index("sample_id").sort_index()

    a = predictions(model_a)
    b = predictions(model_b)
    if not a.index.equals(b.index):
        raise ValueError("The models were evaluated on different samples.")
    if not a["true_label"].equals(b["true_label"]):
        raise ValueError("Ground-truth labels disagree for the paired samples.")

    a_correct = a["pred_label"] == a["true_label"]
    b_correct = b["pred_label"] == b["true_label"]
    return [
        [int((a_correct & b_correct).sum()), int((a_correct & ~b_correct).sum())],
        [int((~a_correct & b_correct).sum()), int((~a_correct & ~b_correct).sum())],
    ]


def main():
    table = paired_table(pd.read_csv(OUT_PRED), MODEL_A, MODEL_B)
    print("Contingency Table:")
    print(table)
    # Avoid the chi-square division by zero when there are no discordant pairs.
    if table[0][1] + table[1][0] == 0:
        print("No discordant pairs. The exact two-sided p-value is 1.")
        return
    result = mcnemar(table, exact=False, correction=True)
    print("Statistic:", result.statistic)
    print("p-value:", result.pvalue)


if __name__ == "__main__":
    main()
