from typing import Optional

from sqlalchemy import Boolean, CheckConstraint, Enum, ForeignKey, ForeignKeyConstraint, Integer, REAL, Text, UniqueConstraint, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

class Base(DeclarativeBase):
    pass


class Action(Base):
    __tablename__ = 'action'

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    row_offset: Mapped[int] = mapped_column(Integer, nullable=False)
    column_offset: Mapped[int] = mapped_column(Integer, nullable=False)

    transition: Mapped[list['Transition']] = relationship('Transition', back_populates='action')


class Policy(Base):
    __tablename__ = 'policy'

    name: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    id: Mapped[Optional[int]] = mapped_column(Integer, primary_key=True)

    snapshot: Mapped[list['Snapshot']] = relationship('Snapshot', foreign_keys='[Snapshot.greedy_policy_id]', back_populates='greedy_policy')
    snapshot_: Mapped[list['Snapshot']] = relationship('Snapshot', foreign_keys='[Snapshot.target_policy_id]', back_populates='target_policy')
    policy_probability: Mapped[list['PolicyProbability']] = relationship('PolicyProbability', back_populates='policy')


class Run(Base):
    __tablename__ = 'run'
    __table_args__ = (
        CheckConstraint('gamma >= 0 AND gamma < 1'),
    )

    algorithm: Mapped[str] = mapped_column(Text, nullable=False)
    gamma: Mapped[float] = mapped_column(REAL, nullable=False)
    status: Mapped[str] = mapped_column(Enum('running', 'converged', 'failed'), nullable=False, server_default=text("'running'"))
    id: Mapped[Optional[int]] = mapped_column(Integer, primary_key=True)

    snapshot: Mapped[list['Snapshot']] = relationship('Snapshot', back_populates='run')


class State(Base):
    __tablename__ = 'state'
    __table_args__ = (
        UniqueConstraint('row_index', 'column_index'),
    )

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    row_index: Mapped[int] = mapped_column(Integer, nullable=False)
    column_index: Mapped[int] = mapped_column(Integer, nullable=False)
    is_terminal: Mapped[bool] = mapped_column(Boolean, nullable=False)

    transition: Mapped[list['Transition']] = relationship('Transition', foreign_keys='[Transition.next_state_id]', back_populates='next_state')
    transition_: Mapped[list['Transition']] = relationship('Transition', foreign_keys='[Transition.state_id]', back_populates='state')
    state_value: Mapped[list['StateValue']] = relationship('StateValue', back_populates='state')


class Snapshot(Base):
    __tablename__ = 'snapshot'
    __table_args__ = (
        UniqueConstraint('run_id', 'iteration'),
    )

    run_id: Mapped[int] = mapped_column(ForeignKey('run.id'), nullable=False)
    iteration: Mapped[int] = mapped_column(Integer, nullable=False)
    target_policy_id: Mapped[int] = mapped_column(ForeignKey('policy.id'), nullable=False)
    evaluation_sweeps: Mapped[int] = mapped_column(Integer, nullable=False)
    max_delta: Mapped[float] = mapped_column(REAL, nullable=False)
    id: Mapped[Optional[int]] = mapped_column(Integer, primary_key=True)
    greedy_policy_id: Mapped[Optional[int]] = mapped_column(ForeignKey('policy.id'))

    greedy_policy: Mapped[Optional['Policy']] = relationship('Policy', foreign_keys=[greedy_policy_id], back_populates='snapshot')
    run: Mapped['Run'] = relationship('Run', back_populates='snapshot')
    target_policy: Mapped['Policy'] = relationship('Policy', foreign_keys=[target_policy_id], back_populates='snapshot_')
    action_value: Mapped[list['ActionValue']] = relationship('ActionValue', back_populates='snapshot')
    state_value: Mapped[list['StateValue']] = relationship('StateValue', back_populates='snapshot')


class Transition(Base):
    __tablename__ = 'transition'
    __table_args__ = (
        CheckConstraint('probability = 1.0'),
    )

    state_id: Mapped[str] = mapped_column(ForeignKey('state.id'), primary_key=True)
    action_id: Mapped[str] = mapped_column(ForeignKey('action.id'), primary_key=True)
    next_state_id: Mapped[str] = mapped_column(ForeignKey('state.id'), nullable=False)
    reward: Mapped[float] = mapped_column(REAL, nullable=False)
    probability: Mapped[float] = mapped_column(REAL, nullable=False)

    action: Mapped['Action'] = relationship('Action', back_populates='transition')
    next_state: Mapped['State'] = relationship('State', foreign_keys=[next_state_id], back_populates='transition')
    state: Mapped['State'] = relationship('State', foreign_keys=[state_id], back_populates='transition_')
    action_value: Mapped[list['ActionValue']] = relationship('ActionValue', back_populates='transition')
    policy_probability: Mapped[list['PolicyProbability']] = relationship('PolicyProbability', back_populates='transition')


class ActionValue(Base):
    __tablename__ = 'action_value'
    __table_args__ = (
        ForeignKeyConstraint(['state_id', 'action_id'], ['transition.state_id', 'transition.action_id']),
    )

    snapshot_id: Mapped[int] = mapped_column(ForeignKey('snapshot.id'), primary_key=True)
    state_id: Mapped[str] = mapped_column(Text, primary_key=True)
    action_id: Mapped[str] = mapped_column(Text, primary_key=True)
    value: Mapped[float] = mapped_column(REAL, nullable=False)

    snapshot: Mapped['Snapshot'] = relationship('Snapshot', back_populates='action_value')
    transition: Mapped['Transition'] = relationship('Transition', back_populates='action_value')


class PolicyProbability(Base):
    __tablename__ = 'policy_probability'
    __table_args__ = (
        CheckConstraint('probability >= 0 AND probability <= 1'),
        ForeignKeyConstraint(['state_id', 'action_id'], ['transition.state_id', 'transition.action_id'])
    )

    policy_id: Mapped[int] = mapped_column(ForeignKey('policy.id'), primary_key=True)
    state_id: Mapped[str] = mapped_column(Text, primary_key=True)
    action_id: Mapped[str] = mapped_column(Text, primary_key=True)
    probability: Mapped[float] = mapped_column(REAL, nullable=False)

    policy: Mapped['Policy'] = relationship('Policy', back_populates='policy_probability')
    transition: Mapped['Transition'] = relationship('Transition', back_populates='policy_probability')


class StateValue(Base):
    __tablename__ = 'state_value'

    snapshot_id: Mapped[int] = mapped_column(ForeignKey('snapshot.id'), primary_key=True)
    state_id: Mapped[str] = mapped_column(ForeignKey('state.id'), primary_key=True)
    value: Mapped[float] = mapped_column(REAL, nullable=False)

    snapshot: Mapped['Snapshot'] = relationship('Snapshot', back_populates='state_value')
    state: Mapped['State'] = relationship('State', back_populates='state_value')
