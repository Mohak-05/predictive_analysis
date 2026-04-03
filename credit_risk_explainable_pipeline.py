from pathlib import Path

from app.ml.service import CreditRiskService


def demo_run() -> None:
    project_dir = Path(__file__).resolve().parent
    data_path = project_dir / "data" / "accepted_2007_to_2018q4.csv" / "accepted_2007_to_2018Q4.csv"

    service = CreditRiskService(data_path=data_path, nrows=50000)
    metrics = service.train()
    print("Training metrics:", metrics)

    coef_table = service.model.coefficient_table()
    print("\nCoefficient table:")
    print(coef_table.to_string(index=False))

    sample = {
        "annual_inc": 65000,
        "dti": 31.0,
        "delinq_2yrs": 0,
        "inq_last_6mths": 1,
        "revol_util": 43.0,
        "fico_range_low": 675,
        "open_acc": 10,
        "emp_length": "5 years",
        "verification_status": "Source Verified",
    }

    result = service.score(sample)
    print("\nPrediction summary:")
    print(result.to_dict())


if __name__ == "__main__":
    demo_run()
