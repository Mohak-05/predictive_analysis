from typing import List, Set

FEATURE_COLUMNS: List[str] = [
    "annual_inc",
    "dti",
    "delinq_2yrs",
    "inq_last_6mths",
    "revol_util",
    "fico_range_low",
    "open_acc",
]

CONTEXT_COLUMNS: List[str] = ["emp_length", "verification_status"]

HIGH_RISK_STATUSES: Set[str] = {
    "Charged Off",
    "Default",
    "Late (31-120 days)",
    "Late (16-30 days)",
    "Does not meet the credit policy. Status:Charged Off",
}
