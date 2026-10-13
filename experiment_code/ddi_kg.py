from drugbank_data import get_record, get_drug_profile

CONF_HIGH      = "HIGH"
CONF_MEDIUM    = "MEDIUM"
CONF_LOW       = "LOW"
CONF_VERY_LOW  = "VERY_LOW"


class KGResult:

    def __init__(self,
                 found:        bool,
                 record:       dict | None = None,
                 scenario:     str  = "A",
                 drug_a_in_kg: bool = False,
                 drug_b_in_kg: bool = False,
                 profile_a:    dict | None = None,
                 profile_b:    dict | None = None):

        self.found        = found
        self.record       = record or {}
        self.scenario     = scenario
        self.drug_a_in_kg = drug_a_in_kg
        self.drug_b_in_kg = drug_b_in_kg
        self.profile_a    = profile_a
        self.profile_b    = profile_b


    @property
    def description(self) -> str | None:
        return self.record.get("description")

    @property
    def drug_a_pharmacology(self) -> str | None:
        return self.record.get("drug_a_pharmacology")

    @property
    def drug_b_pharmacology(self) -> str | None:
        return self.record.get("drug_b_pharmacology")


    @property
    def severity(self) -> None:
        return None

    @property
    def interaction_type(self) -> None:
        return None

    @property
    def mechanism_type(self) -> None:
        return None

    @property
    def mechanism_description(self) -> str | None:
        return self.record.get("description")

    @property
    def clinical_recommendation(self) -> None:
        return None

    def to_dict(self) -> dict:
        return {
            "kg_found":        self.found,
            "kg_scenario":     self.scenario,
            "confidence":      self._confidence_for_scenario(),
            "drug_a_in_kg":    self.drug_a_in_kg,
            "drug_b_in_kg":    self.drug_b_in_kg,
            "severity":        None,
            "interaction_type": None,
            "mechanism_type":  None,
        }

    def _confidence_for_scenario(self) -> str:
        mapping = {"D": CONF_HIGH, "C": CONF_MEDIUM,
                   "B": CONF_LOW,  "A": CONF_VERY_LOW}
        return mapping.get(self.scenario, CONF_VERY_LOW)

    def __repr__(self):
        return (f"KGResult(scenario={self.scenario}, found={self.found}, "
                f"drug_a_in_kg={self.drug_a_in_kg}, "
                f"drug_b_in_kg={self.drug_b_in_kg})")


def _drug_in_kg(drug_name: str) -> bool:
    return get_drug_profile(drug_name) is not None


def kg_lookup(drug_a: str, drug_b: str) -> KGResult:
    record = get_record(drug_a, drug_b)

    a_in_kg = _drug_in_kg(drug_a)
    b_in_kg = _drug_in_kg(drug_b)

    profile_a = get_drug_profile(drug_a) if a_in_kg else None
    profile_b = get_drug_profile(drug_b) if b_in_kg else None

    if record is not None:
        return KGResult(
            found=True,
            record=record,
            scenario="D",
            drug_a_in_kg=True,
            drug_b_in_kg=True,
            profile_a=profile_a,
            profile_b=profile_b,
        )

    if a_in_kg and b_in_kg:
        return KGResult(
            found=False,
            scenario="C",
            drug_a_in_kg=True,
            drug_b_in_kg=True,
            profile_a=profile_a,
            profile_b=profile_b,
        )

    if a_in_kg or b_in_kg:
        return KGResult(
            found=False,
            scenario="B",
            drug_a_in_kg=a_in_kg,
            drug_b_in_kg=b_in_kg,
            profile_a=profile_a,
            profile_b=profile_b,
        )

    return KGResult(
        found=False,
        scenario="A",
        drug_a_in_kg=False,
        drug_b_in_kg=False,
        profile_a=None,
        profile_b=None,
    )


def compute_kg_coverage(test_cases: list[dict]) -> dict:
    positives = [tc for tc in test_cases
                 if tc.get("ground_truth_interaction") == "YES"]

    scenario_counts = {"D": 0, "C": 0, "B": 0, "A": 0}
    kg_d_covered = []

    for tc in test_cases:
        result = kg_lookup(tc["drug_a"], tc["drug_b"])
        scenario_counts[result.scenario] += 1
        if result.scenario == "D" and tc.get("ground_truth_interaction") == "YES":
            kg_d_covered.append(tc)

    n_pos = len(positives)
    n_cov = len(kg_d_covered)
    rate  = n_cov / n_pos if n_pos > 0 else 0.0

    return {
        "total_test_cases":      len(test_cases),
        "total_positive_cases":  n_pos,
        "kg_d_covered":          n_cov,
        "kg_d_coverage_rate":    round(rate, 3),
        "kg_d_coverage_pct":     f"{rate * 100:.1f}%",
        "scenario_distribution": scenario_counts,
    }
