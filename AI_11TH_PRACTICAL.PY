from dataclasses import dataclass
from typing import Dict, List, Set, Tuple, Optional


@dataclass(frozen=True)
class Term:
    name: str
    is_variable: bool = False

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Atom:
    predicate: str
    args: Tuple[Term, ...]

    def __str__(self) -> str:
        if not self.args:
            return f"{self.predicate}()"
        return f"{self.predicate}({', '.join(str(a) for a in self.args)})"


@dataclass(frozen=True)
class Rule:
    """First-Order Horn Clause: premises[0] ^ premises[1] ^ ... => conclusion"""
    premises: Tuple[Atom, ...]
    conclusion: Atom

    def __str__(self) -> str:
        lhs = " ∧ ".join(str(p) for p in self.premises)
        return f"{lhs}  ==>  {self.conclusion}"


def Var(name: str) -> Term:
    return Term(name=name, is_variable=True)


def Const(name: str) -> Term:
    return Term(name=name, is_variable=False)


def A(predicate: str, *terms: Term) -> Atom:
    return Atom(predicate=predicate, args=terms)


Substitution = Dict[Term, Term]


def unify_atoms(pattern: Atom, fact: Atom, subst: Substitution) -> Optional[Substitution]:
    """Unifies a rule premise atom against a ground fact under an existing substitution."""
    if pattern.predicate != fact.predicate or len(pattern.args) != len(fact.args):
        return None

    new_subst = dict(subst)
    for p_term, f_term in zip(pattern.args, fact.args):
        if p_term.is_variable:
            if p_term in new_subst:
                if new_subst[p_term] != f_term:
                    return None
            else:
                new_subst[p_term] = f_term
        else:
            if p_term != f_term:
                return None
    return new_subst


def apply_substitution(atom: Atom, subst: Substitution) -> Atom:
    """Replaces variables in an atom with bound constants."""
    grounded_args = tuple(subst.get(arg, arg) for arg in atom.args)
    return Atom(predicate=atom.predicate, args=grounded_args)


class FOLForwardChainer:
    """Data-driven First-Order Logic inference engine using Forward Chaining."""

    def __init__(self, rules: List[Rule]):
        self.rules = rules

    def _match_premises(
        self, premises: Tuple[Atom, ...], kb: Set[Atom], subst: Substitution
    ) -> List[Substitution]:
        """Recursively finds all variable bindings that satisfy a rule's conjunction of premises."""
        if not premises:
            return [subst]

        first, rest = premises[0], premises[1:]
        valid_substs: List[Substitution] = []

        for fact in kb:
            unified = unify_atoms(first, fact, subst)
            if unified is not None:
                valid_substs.extend(self._match_premises(rest, kb, unified))

        return valid_substs

    def infer(self, initial_facts: Set[Atom]) -> Tuple[Set[Atom], List[str]]:
        kb = set(initial_facts)
        derivation_trace: List[str] = []

        while True:
            newly_derived: List[Tuple[Atom, Rule, Substitution]] = []

            for rule in self.rules:
                bindings = self._match_premises(rule.premises, kb, {})
                for subst in bindings:
                    inferred_fact = apply_substitution(rule.conclusion, subst)
                    if inferred_fact not in kb and all(
                        inferred_fact != item[0] for item in newly_derived
                    ):
                        newly_derived.append((inferred_fact, rule, subst))

            if not newly_derived:
                break

            for fact, rule, subst in newly_derived:
                kb.add(fact)
                binding_str = ", ".join(f"{k}={v}" for k, v in subst.items()) or "no vars"
                derivation_trace.append(
                    f"Derived {fact}  [via {rule} | {binding_str}]"
                )

        return kb, derivation_trace


def main():
    # Define universal variables
    r = Var("?room")
    p = Var("?person")

    # Define domain constants
    alice = Const("Alice")
    kitchen = Const("Kitchen")
    garage = Const("Garage")
    living_room = Const("LivingRoom")

    # 1. Knowledge Base Rules (First-Order Horn Clauses)
    rules = [
        Rule((A("ResidentIn", p, r),), A("OccupiedByResident", r)),
        Rule((A("Motion", r), A("NightTime")), A("SuspiciousActivity", r)),
        Rule((A("DoorOpen", r), A("Unoccupied", r)), A("SuspiciousActivity", r)),
        Rule((A("SuspiciousActivity", r), A("Unoccupied", r)), A("TriggerAlarm", r)),
        Rule((A("SuspiciousActivity", r), A("OccupiedByResident", r)), A("LogEvent", r)),
    ]

    # 2. Sensor Observations (Ground Facts)
    # Scenario: It is night. Alice is in the Kitchen (motion detected there).
    # Meanwhile, the Garage door opens while the Garage is unoccupied.
    facts = {
        A("NightTime"),
        A("ResidentIn", alice, kitchen),
        A("Motion", kitchen),
        A("DoorOpen", garage),
        A("Unoccupied", garage),
        A("Unoccupied", living_room),
    }

    print("=== First-Order Logic Forward-Chaining Inference ===\n")
    print("Initial Sensor Facts:")
    for f in sorted(str(x) for x in facts):
        print(f"  • {f}")

    engine = FOLForwardChainer(rules)
    final_kb, trace = engine.infer(facts)

    print("\nStep-by-Step Logical Derivations:")
    for step_idx, entry in enumerate(trace, start=1):
        print(f"  {step_idx}. {entry}")

    # 3. Query the Knowledge Base for Actionable Conclusions
    print("\nFinal Security Decisions:")
    alarms = [f for f in final_kb if f.predicate == "TriggerAlarm"]
    logs = [f for f in final_kb if f.predicate == "LogEvent"]

    for alarm in alarms:
        print(f"  [CRITICAL] {alarm} -> Dispatch security alert!")
    for log in logs:
        print(f"  [INFO]     {log} -> Suppress alarm (resident verified).")


if __name__ == "__main__":
    main()
