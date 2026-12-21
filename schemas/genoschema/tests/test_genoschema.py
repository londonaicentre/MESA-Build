"""Tests for genoschema package."""

import json
from enum import Enum
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

import genoschema
from genoschema.schema import (
    BiomarkerTestResult,
    CaseInsensitiveEnumModel,
    CategoricalResult,
    ClassificationType,
    ClinicalContext,
    ClinicalFinding,
    ClinicalFindingType,
    ClinicalOutcome,
    GeneIdentifier,
    QuantitativeResult,
    ResultEntityType,
    ResultStatus,
    TestType as GenomicTestType,
    VariantClassification,
)

from genoschema.prompt_builder import PromptBuilder
from genoschema.schema import GenomicTestReport


def test_validate_schema() -> None:
    """Test that we can instantiate and validate the schema."""
    GenomicTestReport.model_json_schema()


def test_build_datagen_prompt() -> None:
    """Test building data generation prompt."""
    builder = PromptBuilder()
    prompt = builder.build_datagen_prompt()

    # Placeholders replaced
    assert "{SCHEMA}" not in prompt, "Schema placeholder should be replaced"
    assert "{EXAMPLE}" not in prompt, "Example placeholder should be replaced"

    # Schema JSON fields present
    assert "is_genomic_report" in prompt, "Schema should contain key field"
    assert "biomarker_test_results" in prompt or "TestType" in prompt, (
        "Schema should contain test types"
    )

    # Example should be present
    assert '"content"' in prompt or "'content'" in prompt, (
        "Example should contain 'content' field"
    )
    assert '"output"' in prompt or "'output'" in prompt, (
        "Example should contain 'output' field"
    )


def test_build_main_prompt() -> None:
    """Test building main prompt."""
    builder = PromptBuilder()
    prompt = builder.build_main_prompt()

    # Placeholders replaced
    assert "{SCHEMA}" not in prompt, "Schema placeholder should be replaced"
    assert "{EXAMPLE}" not in prompt, "Main prompt should not have example placeholder"

    # Schema JSON fields present
    assert "is_genomic_report" in prompt, "Schema should contain key field"
    assert "biomarker_test_results" in prompt or "TestType" in prompt, (
        "Schema should contain test types"
    )


def _missing_fields(exc: ValidationError) -> set[str]:
    """Return the top-level field names reported as missing."""
    return {str(err["loc"][0]) for err in exc.errors() if err["type"] == "missing"}


def biomarker_kwargs(**overrides: Any) -> dict[str, Any]:
    """Minimal valid input for BiomarkerTestResult."""
    data: dict[str, Any] = {
        "test_subject": "patient",
        "test_type": "dna",
        "test_methodology": "Whole genome sequencing",
        "result_entity_type": "gene",
        "result_entity": "BRCA1",
        "result_status": "abnormal",
        "result_description": "Pathogenic variant detected in BRCA1",
    }
    data.update(overrides)
    return data


def report_kwargs(**overrides: Any) -> dict[str, Any]:
    """Fully populated valid input for GenomicTestReport."""
    data: dict[str, Any] = {
        "sufficient_data_quality": True,
        "is_genomic_report": True,
        "clinical_context": {
            "referral_reason": "Family history of breast cancer",
            "test_clinical_rationale": "Assess hereditary cancer risk",
            "clinical_findings": [
                {"type": "family_history", "value": "Mother had breast cancer at 45"}
            ],
        },
        "biomarker_test_results": [
            biomarker_kwargs(
                gene_nomenclature=[
                    {"nomenclature_system": "HGNC", "identifier": "HGNC:1100"}
                ],
                result_region="c.68_69del",
                quantitative_results=[
                    {
                        "result_name": "Allele Frequency",
                        "result_value": 0.48,
                        "result_units": "%",
                    }
                ],
                categorical_results=[
                    {"result_name": "Pathogenicity", "result_value": "Pathogenic"}
                ],
                clinical_implications="Increased risk of breast and ovarian cancer",
            )
        ],
        "clinical_outcome": {
            "overall_implications": "Carrier of a pathogenic BRCA1 variant",
            "overall_recommendations": "Refer to clinical genetics",
        },
    }
    data.update(overrides)
    return data


@pytest.mark.parametrize(
    ("enum_cls", "expected"),
    [
        (GenomicTestType, {"dna", "fish", "karyotype", "pcr", "mlpa", "other"}),
        (
            ResultStatus,
            {"abnormal", "normal", "uncertain_significance", "failed_or_inconclusive"},
        ),
        (ResultEntityType, {"chromosome", "gene", "exon", "variant", "protein"}),
        (ClinicalFindingType, {"morbidity", "patient_finding", "family_history"}),
        (
            ClassificationType,
            {
                "pvs1 - (very strong)",
                "ps1 - (strong)",
                "ps2 - (strong)",
                "ps3 - (strong)",
                "ps4 - (strong)",
                "pm1 - (moderate)",
                "pm2 - (moderate)",
                "pm3 - (moderate)",
                "pm4 - (moderate)",
                "pp1 - (supporting)",
                "pp2 - (supporting)",
                "pp3 - (supporting)",
                "pp4 - (supporting)",
                "pp5 - (supporting)",
                "bs1 - (strong)",
                "bp1 - (supporting)",
            },
        ),
    ],
)
def test_enum_values(enum_cls: type[Enum], expected: set[str]) -> None:
    """Each enum exposes exactly the expected values and is a str enum."""
    assert {member.value for member in enum_cls} == expected
    assert issubclass(enum_cls, str)


@pytest.mark.parametrize(
    "enum_cls",
    [
        GenomicTestType,
        ResultStatus,
        ResultEntityType,
        ClinicalFindingType,
        ClassificationType,
    ],
)
def test_lowercase_enum_values_are_lowercase(enum_cls: type[Enum]) -> None:
    """Enums validated case-insensitively must only hold lowercase values."""
    uppercase = [m.value for m in enum_cls if m.value != m.value.lower()]
    assert uppercase == [], f"{enum_cls.__name__} has non-lowercase values"


# ACMG/ACGS evidence strength implied by each criterion's code prefix.
_ACMG_STRENGTH_BY_PREFIX = {
    "pvs": "very strong",
    "ps": "strong",
    "pm": "moderate",
    "pp": "supporting",
    "bs": "strong",
    "bp": "supporting",
}


@pytest.mark.parametrize("criterion", list(ClassificationType), ids=lambda c: c.name)
def test_classification_type_value_format(criterion: ClassificationType) -> None:
    """Each value is '<code> - (<strength>)', the code matching the member name."""
    code, sep, strength = criterion.value.partition(" - ")
    assert sep, f"{criterion.value!r} lacks the ' - ' separator"
    assert code == criterion.name.lower()
    assert strength.startswith("(") and strength.endswith(")")
    prefix = code.rstrip("0123456789")
    assert strength[1:-1] == _ACMG_STRENGTH_BY_PREFIX[prefix]


def test_all_models_are_case_insensitive() -> None:
    """Every schema model inherits the case-insensitive enum handling."""
    for model in (
        ClinicalFinding,
        ClinicalContext,
        GeneIdentifier,
        QuantitativeResult,
        CategoricalResult,
        VariantClassification,
        BiomarkerTestResult,
        ClinicalOutcome,
        GenomicTestReport,
    ):
        assert issubclass(model, CaseInsensitiveEnumModel)
        assert issubclass(model, BaseModel)


@pytest.mark.parametrize("value", ["MORBIDITY", "Morbidity", "mOrBiDiTy", "morbidity"])
def test_enum_fields_accept_any_case(value: str) -> None:
    """String enum values are lowercased before validation."""
    finding = ClinicalFinding(type=value, value="Type 2 diabetes")  # type: ignore[arg-type]
    assert finding.type is ClinicalFindingType.MORBIDITY


def test_enum_fields_accept_enum_members() -> None:
    """Enum members pass through unchanged."""
    finding = ClinicalFinding(type=ClinicalFindingType.PATIENT_FINDING, value="Fever")
    assert finding.type is ClinicalFindingType.PATIENT_FINDING


def test_non_enum_string_fields_keep_their_case() -> None:
    """Only enum fields are lowercased; free text is preserved."""
    finding = ClinicalFinding(type="MORBIDITY", value="Type 2 Diabetes")  # type: ignore[arg-type]
    assert finding.value == "Type 2 Diabetes"

    gene = GeneIdentifier(nomenclature_system="HGNC", identifier="BRCA1")
    assert gene.nomenclature_system == "HGNC"
    assert gene.identifier == "BRCA1"


def test_invalid_enum_value_rejected() -> None:
    """Values outside the enum fail even after lowercasing."""
    with pytest.raises(ValidationError) as exc:
        ClinicalFinding(type="DIAGNOSIS", value="x")  # type: ignore[arg-type]
    assert exc.value.errors()[0]["loc"] == ("type",)
    assert exc.value.errors()[0]["type"] == "enum"


def test_non_string_enum_value_rejected() -> None:
    """Non-string values are left alone by the validator and then rejected."""
    with pytest.raises(ValidationError):
        ClinicalFinding(type=1, value="x")  # type: ignore[arg-type]


def test_nested_enum_fields_are_case_insensitive() -> None:
    """Lowercasing applies at every nesting level of the report."""
    data = report_kwargs()
    data["clinical_context"]["clinical_findings"][0]["type"] = "FAMILY_HISTORY"
    data["biomarker_test_results"][0].update(
        test_type="DNA", result_entity_type="Gene", result_status="ABNORMAL"
    )
    report = GenomicTestReport.model_validate(data)

    assert report.clinical_context is not None
    assert (
        report.clinical_context.clinical_findings[0].type
        is ClinicalFindingType.FAMILY_HISTORY
    )
    assert report.biomarker_test_results is not None
    result = report.biomarker_test_results[0]
    assert result.test_type is GenomicTestType.DNA
    assert result.result_entity_type is ResultEntityType.GENE
    assert result.result_status is ResultStatus.ABNORMAL


def test_validating_model_instance() -> None:
    """Re-validating an existing model instance succeeds."""
    report = GenomicTestReport.model_validate(report_kwargs())
    assert GenomicTestReport.model_validate(report) == report


# --- ClinicalFinding --------------------------------------------------------


@pytest.mark.parametrize("finding_type", list(ClinicalFindingType))
def test_clinical_finding_types(finding_type: ClinicalFindingType) -> None:
    """Every ClinicalFindingType value is accepted."""
    finding = ClinicalFinding(type=finding_type.value, value="text")  # type: ignore[arg-type]
    assert finding.type is finding_type


def test_clinical_finding_required_fields() -> None:
    """ClinicalFinding requires both type and value."""
    with pytest.raises(ValidationError) as exc:
        ClinicalFinding.model_validate({})
    assert _missing_fields(exc.value) == {"type", "value"}


# --- ClinicalContext --------------------------------------------------------


def test_clinical_context_defaults() -> None:
    """clinical_findings defaults to an empty list."""
    context = ClinicalContext(
        referral_reason="Suspected Lynch syndrome", test_clinical_rationale=None
    )
    assert context.clinical_findings == []
    assert context.test_clinical_rationale is None


def test_clinical_context_default_lists_not_shared() -> None:
    """Each instance gets its own default list."""
    a = ClinicalContext(referral_reason="a", test_clinical_rationale=None)
    b = ClinicalContext(referral_reason="b", test_clinical_rationale=None)
    a.clinical_findings.append(
        ClinicalFinding(type=ClinicalFindingType.MORBIDITY, value="x")
    )
    assert b.clinical_findings == []


def test_clinical_context_rationale_required_but_nullable() -> None:
    """test_clinical_rationale must be present, though it may be null."""
    with pytest.raises(ValidationError) as exc:
        ClinicalContext.model_validate({"referral_reason": "r"})
    assert _missing_fields(exc.value) == {"test_clinical_rationale"}

    with pytest.raises(ValidationError) as exc:
        ClinicalContext.model_validate({"test_clinical_rationale": None})
    assert _missing_fields(exc.value) == {"referral_reason"}


def test_clinical_context_with_findings() -> None:
    """Nested findings are parsed into ClinicalFinding models."""
    context = ClinicalContext.model_validate(
        {
            "referral_reason": "Developmental delay",
            "test_clinical_rationale": "Identify a genetic cause",
            "clinical_findings": [
                {"type": "patient_finding", "value": "Seizures"},
                {"type": "morbidity", "value": "Epilepsy"},
            ],
        }
    )
    assert [f.type for f in context.clinical_findings] == [
        ClinicalFindingType.PATIENT_FINDING,
        ClinicalFindingType.MORBIDITY,
    ]
    assert all(isinstance(f, ClinicalFinding) for f in context.clinical_findings)


def test_clinical_context_invalid_finding_rejected() -> None:
    """An invalid nested finding fails validation with its location."""
    with pytest.raises(ValidationError) as exc:
        ClinicalContext.model_validate(
            {
                "referral_reason": "r",
                "test_clinical_rationale": None,
                "clinical_findings": [{"type": "bogus", "value": "x"}],
            }
        )
    assert exc.value.errors()[0]["loc"] == ("clinical_findings", 0, "type")


# --- GeneIdentifier ---------------------------------------------------------


def test_gene_identifier_version_optional() -> None:
    """version defaults to None and accepts a string."""
    assert GeneIdentifier(nomenclature_system="HGNC", identifier="TP53").version is None
    gene = GeneIdentifier(
        nomenclature_system="Ensembl", identifier="ENSG00000141510", version="15"
    )
    assert gene.version == "15"


def test_gene_identifier_required_fields() -> None:
    """nomenclature_system and identifier are required."""
    with pytest.raises(ValidationError) as exc:
        GeneIdentifier.model_validate({})
    assert _missing_fields(exc.value) == {"nomenclature_system", "identifier"}


# --- QuantitativeResult -----------------------------------------------------


@pytest.mark.parametrize(("raw", "expected"), [(3, 3.0), (0.25, 0.25), ("1.5", 1.5)])
def test_quantitative_result_value_coerced_to_float(raw: Any, expected: float) -> None:
    """result_value is coerced to float."""
    result = QuantitativeResult(
        result_name="Copy Number", result_value=raw, result_units="copies"
    )
    assert result.result_value == expected
    assert isinstance(result.result_value, float)


def test_quantitative_result_non_numeric_rejected() -> None:
    """A non-numeric result_value is rejected."""
    with pytest.raises(ValidationError) as exc:
        QuantitativeResult(
            result_name="Copy Number",
            result_value="high",  # type: ignore[arg-type]
            result_units="copies",
        )
    assert exc.value.errors()[0]["loc"] == ("result_value",)


def test_quantitative_result_required_fields() -> None:
    """All QuantitativeResult fields are required."""
    with pytest.raises(ValidationError) as exc:
        QuantitativeResult.model_validate({})
    assert _missing_fields(exc.value) == {"result_name", "result_value", "result_units"}


# --- CategoricalResult ------------------------------------------------------


def test_categorical_result() -> None:
    """CategoricalResult stores both values as given."""
    result = CategoricalResult(
        result_name="Pathogenicity", result_value="Likely Pathogenic"
    )
    assert result.result_name == "Pathogenicity"
    assert result.result_value == "Likely Pathogenic"


def test_categorical_result_required_fields() -> None:
    """All CategoricalResult fields are required."""
    with pytest.raises(ValidationError) as exc:
        CategoricalResult.model_validate({})
    assert _missing_fields(exc.value) == {"result_name", "result_value"}


# --- VariantClassification --------------------------------------------------


@pytest.mark.parametrize("criterion", list(ClassificationType), ids=lambda c: c.name)
def test_variant_classification_accepts_each_criterion(
    criterion: ClassificationType,
) -> None:
    """Every ClassificationType value is accepted as a string."""
    vc = VariantClassification.model_validate(
        {"classification_criteria": criterion.value, "evidence": "PMID:12345678"}
    )
    assert vc.classification_criteria is criterion
    assert vc.evidence == "PMID:12345678"


@pytest.mark.parametrize(
    "value",
    ["PVS1 - (VERY STRONG)", "PVS1 - (Very Strong)", "Pvs1 - (very Strong)"],
)
def test_variant_classification_is_case_insensitive(value: str) -> None:
    """Criteria written in ACMG's usual capitalisation are accepted."""
    vc = VariantClassification.model_validate(
        {"classification_criteria": value, "evidence": "x"}
    )
    assert vc.classification_criteria is ClassificationType.PVS1


def test_variant_classification_accepts_enum_member() -> None:
    """An enum member can be passed directly."""
    vc = VariantClassification(
        classification_criteria=ClassificationType.PM2, evidence="gnomAD"
    )
    assert vc.classification_criteria is ClassificationType.PM2


@pytest.mark.parametrize(
    "value",
    [
        "px9 - (strong)",  # unknown code
        "pvs1",  # code without strength
        "pvs1 - (strong)",  # code with the wrong strength
        "pvs1-(very strong)",  # missing spaces around the separator
    ],
)
def test_variant_classification_invalid_criterion_rejected(value: str) -> None:
    """Values that are not exactly a known criterion are rejected."""
    with pytest.raises(ValidationError) as exc:
        VariantClassification.model_validate(
            {"classification_criteria": value, "evidence": "x"}
        )
    assert exc.value.errors()[0]["loc"] == ("classification_criteria",)


def test_biomarker_with_variant_classifications() -> None:
    """Variant classifications nest inside a biomarker result and a report."""
    criteria = [
        {"classification_criteria": "PVS1 - (Very Strong)", "evidence": "Frameshift"},
        {"classification_criteria": "pm2 - (moderate)", "evidence": "Absent in gnomAD"},
    ]
    result = BiomarkerTestResult.model_validate(
        biomarker_kwargs(variant_classification=criteria)
    )
    assert [v.classification_criteria for v in result.variant_classification] == [
        ClassificationType.PVS1,
        ClassificationType.PM2,
    ]

    data = report_kwargs()
    data["biomarker_test_results"][0]["variant_classification"] = criteria
    report = GenomicTestReport.model_validate(data)
    assert report.biomarker_test_results is not None
    assert len(report.biomarker_test_results[0].variant_classification) == 2
    assert GenomicTestReport.model_validate_json(report.model_dump_json()) == report


def test_variant_classification_required_fields() -> None:
    """classification_criteria and evidence are required."""
    with pytest.raises(ValidationError) as exc:
        VariantClassification.model_validate({})
    assert _missing_fields(exc.value) == {"classification_criteria", "evidence"}


# --- BiomarkerTestResult ----------------------------------------------------


def test_biomarker_minimal_defaults() -> None:
    """Optional fields default to None and list fields to empty lists."""
    result = BiomarkerTestResult.model_validate(biomarker_kwargs())
    assert result.other_test_type is None
    assert result.sample_origin is None
    assert result.result_region is None
    assert result.clinical_implications is None
    assert result.gene_nomenclature == []
    assert result.quantitative_results == []
    assert result.categorical_results == []
    assert result.variant_classification == []


def test_biomarker_required_fields() -> None:
    """All non-defaulted BiomarkerTestResult fields are required."""
    with pytest.raises(ValidationError) as exc:
        BiomarkerTestResult.model_validate({})
    assert _missing_fields(exc.value) == {
        "test_subject",
        "test_type",
        "test_methodology",
        "result_entity_type",
        "result_entity",
        "result_status",
        "result_description",
    }


@pytest.mark.parametrize("test_type", list(GenomicTestType))
def test_biomarker_test_types(test_type: GenomicTestType) -> None:
    """Every TestType value is accepted."""
    result = BiomarkerTestResult.model_validate(
        biomarker_kwargs(test_type=test_type.value)
    )
    assert result.test_type is test_type


@pytest.mark.parametrize("entity_type", list(ResultEntityType))
def test_biomarker_result_entity_types(entity_type: ResultEntityType) -> None:
    """Every ResultEntityType value is accepted."""
    result = BiomarkerTestResult.model_validate(
        biomarker_kwargs(result_entity_type=entity_type.value)
    )
    assert result.result_entity_type is entity_type


@pytest.mark.parametrize("status", list(ResultStatus))
def test_biomarker_result_statuses(status: ResultStatus) -> None:
    """Every ResultStatus value is accepted."""
    result = BiomarkerTestResult.model_validate(
        biomarker_kwargs(result_status=status.value)
    )
    assert result.result_status is status


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("test_type", "rna"),
        ("result_entity_type", "transcript"),
        ("result_status", "positive"),
    ],
)
def test_biomarker_invalid_enum_rejected(field: str, value: str) -> None:
    """Values outside each enum are rejected."""
    with pytest.raises(ValidationError) as exc:
        BiomarkerTestResult.model_validate(biomarker_kwargs(**{field: value}))
    assert exc.value.errors()[0]["loc"] == (field,)


def test_biomarker_other_test_type() -> None:
    """other_test_type carries the description when test_type is 'other'."""
    result = BiomarkerTestResult.model_validate(
        biomarker_kwargs(test_type="OTHER", other_test_type="Methylation array")
    )
    assert result.test_type is GenomicTestType.OTHER
    assert result.other_test_type == "Methylation array"


def test_biomarker_fully_populated() -> None:
    """All optional and nested list fields are parsed into their models."""
    result = BiomarkerTestResult.model_validate(
        biomarker_kwargs(
            test_subject="mother",
            sample_origin="Peripheral blood",
            gene_nomenclature=[
                {"nomenclature_system": "HGNC", "identifier": "HGNC:1100"},
                {
                    "nomenclature_system": "Ensembl",
                    "identifier": "ENSG00000012048",
                    "version": "23",
                },
            ],
            result_region="NM_007294.4:c.68_69del",
            quantitative_results=[
                {
                    "result_name": "Allele Frequency",
                    "result_value": 50,
                    "result_units": "%",
                }
            ],
            categorical_results=[
                {"result_name": "Pathogenicity", "result_value": "Pathogenic"}
            ],
            clinical_implications="Hereditary breast and ovarian cancer",
        )
    )
    assert result.test_subject == "mother"
    assert result.sample_origin == "Peripheral blood"
    assert [g.identifier for g in result.gene_nomenclature] == [
        "HGNC:1100",
        "ENSG00000012048",
    ]
    assert result.gene_nomenclature[1].version == "23"
    assert result.result_region == "NM_007294.4:c.68_69del"
    assert isinstance(result.quantitative_results[0], QuantitativeResult)
    assert result.quantitative_results[0].result_value == 50.0
    assert isinstance(result.categorical_results[0], CategoricalResult)
    assert result.clinical_implications == "Hereditary breast and ovarian cancer"


@pytest.mark.parametrize(
    ("field", "item", "loc"),
    [
        ("gene_nomenclature", {"identifier": "TP53"}, "nomenclature_system"),
        (
            "quantitative_results",
            {"result_name": "x", "result_value": "abc", "result_units": "%"},
            "result_value",
        ),
        ("categorical_results", {"result_name": "x"}, "result_value"),
        (
            "variant_classification",
            {"classification_criteria": "nope", "evidence": "x"},
            "classification_criteria",
        ),
    ],
)
def test_biomarker_invalid_nested_item_rejected(
    field: str, item: dict[str, Any], loc: str
) -> None:
    """Invalid items in nested lists are rejected with their location."""
    with pytest.raises(ValidationError) as exc:
        BiomarkerTestResult.model_validate(biomarker_kwargs(**{field: [item]}))
    assert exc.value.errors()[0]["loc"] == (field, 0, loc)


# --- ClinicalOutcome --------------------------------------------------------


def test_clinical_outcome() -> None:
    """ClinicalOutcome stores both text fields."""
    outcome = ClinicalOutcome(
        overall_implications="No pathogenic variants detected",
        overall_recommendations="No further testing required",
    )
    assert outcome.overall_implications == "No pathogenic variants detected"
    assert outcome.overall_recommendations == "No further testing required"


def test_clinical_outcome_required_fields() -> None:
    """Both ClinicalOutcome fields are required."""
    with pytest.raises(ValidationError) as exc:
        ClinicalOutcome.model_validate({})
    assert _missing_fields(exc.value) == {
        "overall_implications",
        "overall_recommendations",
    }


# --- GenomicTestReport ------------------------------------------------------


def test_report_fully_populated() -> None:
    """A complete report parses into the nested models."""
    report = GenomicTestReport.model_validate(report_kwargs())
    assert report.sufficient_data_quality is True
    assert report.is_genomic_report is True
    assert isinstance(report.clinical_context, ClinicalContext)
    assert isinstance(report.clinical_outcome, ClinicalOutcome)
    assert report.biomarker_test_results is not None
    assert len(report.biomarker_test_results) == 1
    assert isinstance(report.biomarker_test_results[0], BiomarkerTestResult)


def test_report_non_genomic_with_nulls() -> None:
    """Nested sections may be null, e.g. for a non-genomic document."""
    report = GenomicTestReport.model_validate(
        report_kwargs(
            is_genomic_report=False,
            clinical_context=None,
            biomarker_test_results=None,
            clinical_outcome=None,
        )
    )
    assert report.is_genomic_report is False
    assert report.clinical_context is None
    assert report.biomarker_test_results is None
    assert report.clinical_outcome is None


def test_report_poor_data_quality() -> None:
    """sufficient_data_quality may be False."""
    report = GenomicTestReport.model_validate(
        report_kwargs(sufficient_data_quality=False)
    )
    assert report.sufficient_data_quality is False


def test_report_empty_biomarker_list() -> None:
    """An empty list of biomarker results is distinct from null."""
    report = GenomicTestReport.model_validate(report_kwargs(biomarker_test_results=[]))
    assert report.biomarker_test_results == []


def test_report_all_fields_required() -> None:
    """Every top-level field must be present, even the nullable ones."""
    with pytest.raises(ValidationError) as exc:
        GenomicTestReport.model_validate({})
    assert _missing_fields(exc.value) == {
        "sufficient_data_quality",
        "is_genomic_report",
        "clinical_context",
        "biomarker_test_results",
        "clinical_outcome",
    }


@pytest.mark.parametrize("field", ["sufficient_data_quality", "is_genomic_report"])
def test_report_boolean_fields_reject_non_booleans(field: str) -> None:
    """Boolean flags reject values that are not boolean-like."""
    with pytest.raises(ValidationError) as exc:
        GenomicTestReport.model_validate(report_kwargs(**{field: "maybe"}))
    assert exc.value.errors()[0]["loc"] == (field,)


def test_report_json_round_trip() -> None:
    """A report serialised to JSON validates back to an equal model."""
    report = GenomicTestReport.model_validate(report_kwargs())
    dumped = report.model_dump_json()
    assert GenomicTestReport.model_validate_json(dumped) == report
    assert json.loads(dumped)["biomarker_test_results"][0]["test_type"] == "dna"


def test_report_json_schema_structure() -> None:
    """The JSON schema exposes every model, required list and description."""
    schema = GenomicTestReport.model_json_schema()

    assert set(schema["required"]) == {
        "sufficient_data_quality",
        "is_genomic_report",
        "clinical_context",
        "biomarker_test_results",
        "clinical_outcome",
    }
    defs = schema["$defs"]
    for name in (
        "ClinicalContext",
        "ClinicalFinding",
        "ClinicalFindingType",
        "BiomarkerTestResult",
        "TestType",
        "ResultEntityType",
        "ResultStatus",
        "GeneIdentifier",
        "QuantitativeResult",
        "CategoricalResult",
        "VariantClassification",
        "ClassificationType",
        "ClinicalOutcome",
    ):
        assert name in defs, f"{name} missing from schema $defs"

    assert set(defs["TestType"]["enum"]) == {t.value for t in GenomicTestType}
    assert set(defs["ClassificationType"]["enum"]) == {
        c.value for c in ClassificationType
    }

    # Every field of every object model carries a description for the LLM prompt.
    for name, definition in [("GenomicTestReport", schema), *defs.items()]:
        for field, prop in definition.get("properties", {}).items():
            assert prop.get("description"), f"{name}.{field} has no description"


def test_schema_alias_exported() -> None:
    """The package exports GenomicTestReport as Schema."""
    assert genoschema.Schema is GenomicTestReport
