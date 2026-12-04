"""Frozen baseline method identities in historical report order."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True)
class MethodSpec:
    method_id: str
    display_name: str
    level: str
    is_formal: bool
    is_control: bool
    prefix_consistent: bool
    family: str


def _formal(method_id: str, level: str, family: str) -> MethodSpec:
    return MethodSpec(method_id, method_id, level, True, False, True, family)


METHOD_REGISTRY = MappingProxyType({spec.method_id: spec for spec in (
    _formal("Pop", "L0", "frequency"),
    _formal("GP-TopFreq", "L0", "frequency"),
    _formal("TIFU-KNN", "L0", "frequency"),
    _formal("BCT", "L1", "independent"),
    _formal("SASRec", "L1", "independent"),
    _formal("MMR", "L2", "diversity"),
    _formal("DPP", "L2", "diversity"),
    _formal("Type-then-Item", "L3", "rerank"),
    _formal("Pairwise-Greedy", "L3", "rerank"),
    _formal("Coverage-Greedy", "L3", "rerank"),
    _formal("AR-Gen", "L4", "generative"),
    _formal("TIGER-Set", "L4", "generative"),
    _formal("DMSG-H", "L4", "generative"),
    _formal("DDBC-H", "L4", "generative"),
    _formal("LLM-Rerank", "L5", "llm"),
    _formal("LLM-Cat->Item", "L5", "llm"),
    _formal("LLM-SID-Gen", "L5", "llm"),
    _formal("LLM-SID-Gen+CovRL", "L5", "llm"),
    MethodSpec("AR-Static", "AR-Static", "L4", False, True, True, "generative"),
    MethodSpec("Pool-prefix@10", "Pool-prefix@10", "Control", False, True, True, "retrieval"),
)})


def formal_methods(*, registry: Mapping[str, MethodSpec] = METHOD_REGISTRY) -> tuple[str, ...]:
    return tuple(spec.method_id for spec in registry.values() if spec.is_formal)


def methods_by_levels(levels: str | Iterable[str], *, formal_only: bool = True,
                      registry: Mapping[str, MethodSpec] = METHOD_REGISTRY) -> tuple[str, ...]:
    """Filter by explicit level without depending on where a method was inserted."""
    wanted = {levels} if isinstance(levels, str) else set(levels)
    return tuple(spec.method_id for spec in registry.values()
                 if spec.level in wanted and (spec.is_formal or not formal_only))


def method_level_map(*, formal_only: bool = False, controls_only: bool = False,
                     registry: Mapping[str, MethodSpec] = METHOD_REGISTRY) -> dict[str, str]:
    if formal_only and controls_only:
        raise ValueError("Choose either formal methods or controls")
    return {spec.method_id: spec.level for spec in registry.values()
            if (not formal_only or spec.is_formal) and (not controls_only or spec.is_control)}


def register_method_spec(spec: MethodSpec, *, registry: Mapping[str, MethodSpec] = METHOD_REGISTRY
                         ) -> Mapping[str, MethodSpec]:
    """Return an extended registry without changing frozen baseline membership."""
    if spec.method_id in registry:
        raise ValueError(f"Method already registered: {spec.method_id}")
    return MappingProxyType({**registry, spec.method_id: spec})


STAGE_C_METHOD_REGISTRY = register_method_spec(
    _formal("tiger_next", "L4", "generative"), registry=MappingProxyType({})
)
STAGE_C_METHOD_REGISTRY = register_method_spec(
    _formal("letter_tiger_next", "L4", "generative"), registry=STAGE_C_METHOD_REGISTRY
)
STAGE_C_METHOD_REGISTRY = register_method_spec(
    _formal("sasrec_next", "L1", "independent"), registry=STAGE_C_METHOD_REGISTRY
)

STAGE_D_METHOD_REGISTRY = MappingProxyType({})
for _stage_d_spec in (
    _formal("hstu_atomic_next", "L1", "independent"),
    _formal("lc_rec_qwen15_lora_next", "L5", "llm"),
    _formal("etegrec_next", "L4", "generative"),
    _formal("diger_frqud_fixed_next", "L4", "generative"),
):
    STAGE_D_METHOD_REGISTRY = register_method_spec(_stage_d_spec, registry=STAGE_D_METHOD_REGISTRY)
