"""Durable train/evaluate sub-cycle used by the automatic continuation coordinator."""
from __future__ import annotations


def advance_cycle(state, *, status, prepare_evaluation, submit_evaluation, finish, save):
    """Caller serializes access; save must durably commit before returning.

    Training is adopted by its exact job ref after a persisted submission intent.
    A lost evaluation submission response never causes a second push.
    """
    state = dict(state)
    phase = state['phase']
    if phase in {'DECISION_READY', 'FAILED', 'NEEDS_ATTENTION'}:
        return state
    ref = state['training_ref'] if phase in {'TRAINING', 'TRAIN_SUBMITTING'} else state['evaluation_ref']
    observed = status(ref)
    state['last_remote_status'] = observed
    if observed in {'ERROR', 'CANCELLED'}:
        state.update(phase='FAILED', failed_ref=ref)
        save(state)
        return state
    if phase in {'EVAL_SUBMITTING', 'TRAIN_SUBMITTING'}:
        # The intent was committed before dispatch. Reconcile, never re-submit.
        if observed in {'RUNNING', 'QUEUED', 'COMPLETE'}:
            state['phase'] = 'TRAINING' if phase == 'TRAIN_SUBMITTING' else 'EVALUATING'
        else:
            state.update(phase='NEEDS_ATTENTION', reason=('TRAINING_SUBMISSION_UNCERTAIN' if phase == 'TRAIN_SUBMITTING'
                                                   else 'EVALUATION_SUBMISSION_UNCERTAIN'))
        save(state)
        return state
    if observed != 'COMPLETE':
        if observed not in {'RUNNING', 'QUEUED'}:
            state.update(phase='NEEDS_ATTENTION', reason='REMOTE_JOB_STATUS_UNAVAILABLE')
        save(state)
        return state
    if phase == 'TRAINING':
        state['evaluation_artifacts'] = prepare_evaluation(state)
        state['phase'] = 'EVAL_SUBMITTING'
        save(state)
        submit_evaluation(state)
        state['phase'] = 'EVALUATING'
        save(state)
        return state
    if phase == 'EVALUATING':
        state['decision'] = finish(state)
        state['phase'] = 'DECISION_READY'
        save(state)
        return state
    raise ValueError(f'Unsupported cycle phase: {phase}')
