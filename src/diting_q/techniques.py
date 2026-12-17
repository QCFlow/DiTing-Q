# SPDX-License-Identifier: GPL-3.0-only
"""Explicit technique labels; labels describe membership, not execution order.

CORE/ALL names are accepted only to read old experiments. New output expands
their actual techniques. PEC-model is a noise-model approximation and retains
its qualifier; it must not silently become calibrated PEC.
"""
__all__ = ['TECHNIQUE_ORDER', 'technique_label', 'technique_contract']

TECHNIQUE_ORDER = ('REM', 'ZNE', 'PT', 'DD', 'PEC', 'PEC-model', 'CDR', 'ML', 'SV', 'VD', 'PEA', 'QSE', 'TEM')
_CORE = ('REM', 'ZNE', 'PT', 'DD')
_ALL = (*_CORE, 'PEC-model', 'CDR', 'ML')


def technique_contract(name):
    """Describe a technique's execution stages and output options.

    Roles are deliberately nonexclusive: VD/QSE/TEM need dedicated experiments
    even though their mitigation estimator runs after data acquisition.
    """
    name = technique_label(name)
    if name not in TECHNIQUE_ORDER:
        raise ValueError('Request exactly one technique contract.')
    pre = name in {'PT', 'DD'}
    return {
        'technique': name,
        'output_kinds': ('expectation', 'distribution'),
        'distribution_strategy': ('native' if name in {'REM', 'PT', 'DD', 'ML', 'SV'}
                                  else 'diagonal_moments'),
        'roles': (('circuit_preprocessing', 'ensemble_average') if name == 'PT'
                  else ('circuit_preprocessing', 'final_scheduling') if name == 'DD'
                  else ('experiment_design', 'postprocessing') if name in
                  {'ZNE', 'PEC', 'PEC-model', 'CDR', 'SV', 'VD', 'PEA', 'QSE', 'TEM'}
                  else ('postprocessing',)),
        'accuracy_boundary_required_for_application': False if pre else None,
        'dedicated_measurements': name in {'SV', 'VD', 'QSE', 'TEM'},
        'circuit_dependent_artifacts': name in {'PEC', 'PEC-model', 'CDR', 'ML', 'PEA', 'TEM'},
        'changes_noise_context': pre,
        'application_does_not_certify_accuracy': True,
    }


def technique_label(value):
    """Expand legacy experiment aliases into a stable, explicit label.

    ``raw`` is the unmitigated baseline. Nonempty iterable input is also
    accepted. Unknown names and mixed baselines are errors.
    """
    if isinstance(value, str):
        if value == 'raw':
            return 'raw'
        if value == 'ALL-7':
            value = _ALL
        elif value.startswith('ALL-minus-'):
            omitted = value.removeprefix('ALL-minus-')
            omitted = 'PEC-model' if omitted == 'PEC' else omitted
            if omitted not in _ALL:
                raise ValueError(f'Unknown ablation: {value}')
            value = tuple(m for m in _ALL if m != omitted)
        else:
            value = value.replace('_', '+').split('+')
    aliases = {m.casefold():m for m in (*TECHNIQUE_ORDER, 'CORE')}
    members = []
    for method in value:
        method = aliases.get(str(method).casefold(), method)
        members.extend(_CORE if method == 'CORE' else (method,))
    if not members or set(members) - set(TECHNIQUE_ORDER):
        raise ValueError(f'Unknown or empty mitigation label: {members}')
    if len(set(members)) != len(members) or {'PEC', 'PEC-model'} <= set(members):
        raise ValueError('Duplicate or conflicting technique labels.')
    return '+'.join(method for method in TECHNIQUE_ORDER if method in members)
