from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple


@dataclass
class PredictionResult:
    risk_probability: float
    risk_label: str
    threshold_used: float
    reliability_label: str
    reliability_details: Dict[str, float]
    local_explanation: str
    top_contributors: List[Tuple[str, float]]
    reason_codes: List[Dict[str, object]]
    counterfactual: Optional[Dict[str, object]]
    prescriptive_analysis: Dict[str, object]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)
